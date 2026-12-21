"""基于掩码 MSE、BF16/FP16 混合精度、Cosine Warmup 与 torchmetrics 的 ViT-GRU 训练器。"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score
from tqdm.auto import tqdm

from ..config import ProjectConfig
from ..utils.checkpoint import save_json


@dataclass
class TrainResult:
    best_model_path: Path
    best_val_loss: float
    best_epoch: int
    history: Dict[str, List[float]]


def _resolve_amp_dtype(amp_dtype: str) -> torch.dtype:
    name = amp_dtype.lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16"}:
        return torch.float16
    raise ValueError(f"不支持的 amp_dtype: {amp_dtype}，可选 'bfloat16' 或 'float16'。")


class Trainer:
    """封装混合精度训练循环、掩码验证指标计算、Cosine Warmup 调度、早停与检查点保存。"""

    def __init__(
        self,
        model: nn.Module,
        cfg: ProjectConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device

        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        self.use_amp = bool(cfg.train.use_amp and device.type == "cuda")
        self.amp_dtype = _resolve_amp_dtype(cfg.train.amp_dtype) if self.use_amp else torch.float32
        if self.use_amp and self.amp_dtype == torch.float16:
            if hasattr(torch.amp, "GradScaler"):
                self.grad_scaler = torch.amp.GradScaler("cuda")
            else:
                self.grad_scaler = torch.cuda.amp.GradScaler()
        else:
            self.grad_scaler = None

        self.criterion = nn.MSELoss(reduction="mean")
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=cfg.train.learning_rate,
            weight_decay=cfg.train.weight_decay,
        )
        self.scheduler = self._build_scheduler()

        self.val_mse_metric = MeanSquaredError().to(device)
        self.val_mae_metric = MeanAbsoluteError().to(device)
        self.val_r2_metric = R2Score().to(device)

        self.checkpoint_dir = Path(cfg.output.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _build_scheduler(self):
        tcfg = self.cfg.train
        if tcfg.scheduler.lower() == "none":
            return None
        if tcfg.scheduler.lower() != "cosine":
            raise ValueError(f"不支持的 scheduler: {tcfg.scheduler}，可选 'cosine' 或 'none'。")

        total_epochs = max(1, tcfg.epochs)
        warmup = max(0, min(tcfg.warmup_epochs, total_epochs - 1))
        min_ratio = tcfg.min_lr / max(tcfg.learning_rate, 1e-12)

        def lr_lambda(epoch_idx: int) -> float:
            if warmup > 0 and epoch_idx < warmup:
                return float(epoch_idx + 1) / float(warmup)
            progress = (epoch_idx - warmup) / max(1, total_epochs - warmup)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return min_ratio + (1.0 - min_ratio) * cosine

        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def _autocast_ctx(self):
        if self.use_amp:
            return torch.amp.autocast("cuda", dtype=self.amp_dtype)
        return nullcontext()

    def train_one_epoch(self, train_loader, epoch: int, total_epochs: int) -> float:
        self.model.train()
        train_loss_sum = 0.0
        train_elements = 0

        pbar = tqdm(train_loader, desc=f"轮次 {epoch}/{total_epochs} (训练)", leave=False)
        for inputs_seq, targets in pbar:
            if inputs_seq.device != self.device:
                inputs_seq = inputs_seq.to(self.device, non_blocking=True)
            if targets.device != self.device:
                targets = targets.to(self.device, non_blocking=True)

            valid_mask = torch.isfinite(targets)
            valid_count = int(valid_mask.sum().item())
            if valid_count == 0:
                continue

            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast_ctx():
                outputs = self.model(inputs_seq)
                loss = self.criterion(outputs[valid_mask], targets[valid_mask])

            if self.grad_scaler is not None:
                self.grad_scaler.scale(loss).backward()
                if self.cfg.train.grad_clip_norm > 0:
                    self.grad_scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip_norm)
                self.grad_scaler.step(self.optimizer)
                self.grad_scaler.update()
            else:
                loss.backward()
                if self.cfg.train.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip_norm)
                self.optimizer.step()

            loss_val = float(loss.item())
            train_loss_sum += loss_val * valid_count
            train_elements += valid_count
            pbar.set_postfix(loss=f"{loss_val:.5f}")

        return train_loss_sum / max(1, train_elements)

    @torch.no_grad()
    def validate(self, val_loader, epoch: int, total_epochs: int) -> Dict[str, float]:
        self.model.eval()
        self.val_mse_metric.reset()
        self.val_mae_metric.reset()
        self.val_r2_metric.reset()

        pbar = tqdm(val_loader, desc=f"轮次 {epoch}/{total_epochs} (验证)", leave=False)
        for inputs_seq, targets in pbar:
            if inputs_seq.device != self.device:
                inputs_seq = inputs_seq.to(self.device, non_blocking=True)
            if targets.device != self.device:
                targets = targets.to(self.device, non_blocking=True)

            valid_mask = torch.isfinite(targets)
            if valid_mask.any():
                with self._autocast_ctx():
                    outputs = self.model(inputs_seq)
                preds_masked = outputs[valid_mask].float()
                targets_masked = targets[valid_mask].float()
                self.val_mse_metric.update(preds_masked, targets_masked)
                self.val_mae_metric.update(preds_masked, targets_masked)
                self.val_r2_metric.update(preds_masked, targets_masked)

        try:
            val_loss = float(self.val_mse_metric.compute().item())
            val_mae = float(self.val_mae_metric.compute().item())
            val_r2 = float(self.val_r2_metric.compute().item())
        except RuntimeError as exc:
            print(f"警告: 计算验证指标失败（可能无有效像素）: {exc}")
            val_loss = float("inf")
            val_mae = float("nan")
            val_r2 = float("nan")

        self.val_mse_metric.reset()
        self.val_mae_metric.reset()
        self.val_r2_metric.reset()
        return {"val_loss": val_loss, "val_mae": val_mae, "val_r2": val_r2}

    def fit(self, train_loader, val_loader) -> TrainResult:
        if train_loader is None or val_loader is None:
            raise RuntimeError("训练或验证 DataLoader 为空，无法开始训练。")

        tcfg = self.cfg.train
        best_val_loss = float("inf")
        best_epoch = 0
        epochs_no_improve = 0
        best_model_path = self.checkpoint_dir / "best_model.pth"

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_mae": [],
            "val_r2": [],
            "lr": [],
        }

        print(
            f"\n开始训练 {self.cfg.model_display_name} 土壤湿度模型 | AMP: {self.use_amp} ({self.amp_dtype}) | "
            f"Batch: {tcfg.batch_size} | LR: {tcfg.learning_rate} | Scheduler: {tcfg.scheduler}"
        )
        for epoch in range(1, tcfg.epochs + 1):
            start_time = time.time()
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            avg_train_loss = self.train_one_epoch(train_loader, epoch, tcfg.epochs)
            val_metrics = self.validate(val_loader, epoch, tcfg.epochs)

            if self.scheduler is not None:
                self.scheduler.step()

            avg_val_loss = val_metrics["val_loss"]
            val_mae = val_metrics["val_mae"]
            val_r2 = val_metrics["val_r2"]

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_mae"].append(val_mae)
            history["val_r2"].append(val_r2)
            history["lr"].append(current_lr)

            duration = time.time() - start_time
            mem_info = ""
            if self.device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                mem_info = f" | PeakVRAM: {peak_gb:.2f}GB"

            print(
                f"轮次 {epoch:>3d}/{tcfg.epochs} | LR: {current_lr:.2e} | "
                f"Train Loss: {avg_train_loss:.6f} | "
                f"Val MSE: {avg_val_loss:.6f} | "
                f"Val MAE(S): {val_mae:.4f} | "
                f"Val R²(S): {val_r2:.4f} | "
                f"耗时: {duration:.2f}s{mem_info}"
            )

            if avg_val_loss < best_val_loss - tcfg.min_delta:
                print(f"  -> 验证损失改善 ({avg_val_loss:.6f} < {best_val_loss:.6f})，保存最佳权重...")
                best_val_loss = avg_val_loss
                best_epoch = epoch
                torch.save(self.model.state_dict(), best_model_path)
                if tcfg.save_epoch_checkpoints:
                    epoch_path = self.checkpoint_dir / f"best_{self.cfg.model.arch.lower()}_sm_epoch_{epoch}.pth"
                    torch.save(self.model.state_dict(), epoch_path)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                print(
                    f"  -> 验证损失未改善。早停计数: {epochs_no_improve}/{tcfg.early_stopping_patience}"
                )

            if epochs_no_improve >= tcfg.early_stopping_patience:
                print(f"\n早停触发: 连续 {tcfg.early_stopping_patience} 轮验证损失未改善。")
                break

        history_path = Path(self.cfg.output.evaluation_dir) / "training_history.json"
        save_json(history, history_path)
        print(f"\n训练结束。最佳轮次: {best_epoch} | 最佳验证 MSE: {best_val_loss:.6f}")
        print(f"最佳权重已保存至: {best_model_path}")
        print(f"训练历史已保存至: {history_path}")

        return TrainResult(
            best_model_path=best_model_path,
            best_val_loss=best_val_loss,
            best_epoch=best_epoch,
            history=history,
        )
