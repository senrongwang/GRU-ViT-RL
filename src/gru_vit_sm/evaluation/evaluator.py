"""整体数据集指标评估（缩放尺度 + 原始物理尺度）与逐日空间 R² 评估。"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score
from tqdm.auto import tqdm

from ..data.preprocessing import DataPreprocessor
from ..data.raster_io import unpad_data
from ..inference.predictor import predict_full_frame


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    preprocessor: Optional[DataPreprocessor] = None,
    split_name: str = "test",
) -> Dict[str, float]:
    """
    在给定滑窗裁剪 DataLoader 上计算完整评估指标：
    - 输入为 (B, S, C, crop_size, crop_size)，目标与输出为 (B, 1, crop_size, crop_size)；
    - 填充边缘在目标中保持为 NaN，因此 torch.isfinite / np.isfinite 会自动忽略全部填充与无效像元；
    - 同时报告缩放尺度与原始物理尺度的 MSE、RMSE、MAE、R²、Target Mean 与 NMSE (%)。
    """
    model.eval()
    mse_metric = MeanSquaredError().to(device)
    mae_metric = MeanAbsoluteError().to(device)
    r2_metric = R2Score().to(device)

    scaled_target_sum = 0.0
    scaled_target_count = 0

    orig_sse = 0.0
    orig_sae = 0.0
    orig_y_sum = 0.0
    orig_y_sq_sum = 0.0
    orig_count = 0

    pbar = tqdm(dataloader, desc=f"评估 ({split_name})", leave=False)
    use_bf16 = device.type == "cuda"
    for inputs_seq, targets in pbar:
        if inputs_seq.device != device:
            inputs_seq = inputs_seq.to(device, non_blocking=True)
        if targets.device != device:
            targets = targets.to(device, non_blocking=True)

        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(inputs_seq)
        else:
            outputs = model(inputs_seq)
        outputs = outputs.float()
        valid_mask = torch.isfinite(targets)
        if not valid_mask.any():
            continue

        preds_masked = outputs[valid_mask]
        targets_masked = targets[valid_mask]

        mse_metric.update(preds_masked, targets_masked)
        mae_metric.update(preds_masked, targets_masked)
        r2_metric.update(preds_masked, targets_masked)

        scaled_target_sum += float(targets_masked.double().sum().item())
        scaled_target_count += int(targets_masked.numel())

        if preprocessor is not None:
            preds_orig = preprocessor.inverse_transform_target(outputs.cpu().numpy())
            targets_orig = preprocessor.inverse_transform_target(targets.cpu().numpy())

            mask_np = np.isfinite(targets_orig) & np.isfinite(preds_orig)
            if mask_np.any():
                y_true = targets_orig[mask_np].astype(np.float64)
                y_pred = preds_orig[mask_np].astype(np.float64)
                diff = y_pred - y_true
                orig_sse += float(np.sum(diff * diff))
                orig_sae += float(np.sum(np.abs(diff)))
                orig_y_sum += float(np.sum(y_true))
                orig_y_sq_sum += float(np.sum(y_true * y_true))
                orig_count += int(y_true.size)

    if scaled_target_count == 0:
        raise RuntimeError(f"评估集 '{split_name}' 中不包含任何有效（非 NaN）目标像素。")

    mse_val = float(mse_metric.compute().item())
    rmse_val = mse_val ** 0.5
    mae_val = float(mae_metric.compute().item())
    r2_val = float(r2_metric.compute().item())
    mean_target = scaled_target_sum / scaled_target_count
    nmse_pct = (mse_val / (mean_target ** 2) * 100.0) if mean_target != 0.0 else float("inf")

    metrics: Dict[str, float] = {
        "split": split_name,
        "valid_pixels": float(scaled_target_count),
        "scaled_mse": mse_val,
        "scaled_rmse": rmse_val,
        "scaled_mae": mae_val,
        "scaled_r2": r2_val,
        "scaled_target_mean": mean_target,
        "scaled_nmse_pct": nmse_pct,
    }

    if preprocessor is not None and orig_count > 0:
        orig_mse = orig_sse / orig_count
        orig_rmse = orig_mse ** 0.5
        orig_mae = orig_sae / orig_count
        orig_mean = orig_y_sum / orig_count
        orig_sst = orig_y_sq_sum - (orig_y_sum * orig_y_sum) / orig_count
        orig_r2 = 1.0 - (orig_sse / orig_sst) if orig_sst > 1e-12 else float("nan")
        orig_nmse_pct = (orig_mse / (orig_mean ** 2) * 100.0) if orig_mean != 0.0 else float("inf")
        metrics.update(
            {
                "orig_mse": orig_mse,
                "orig_rmse": orig_rmse,
                "orig_mae": orig_mae,
                "orig_r2": orig_r2,
                "orig_target_mean": orig_mean,
                "orig_nmse_pct": orig_nmse_pct,
            }
        )

    print(f"\n=== {split_name.upper()} 集评估结果 ===")
    print(
        f"  [缩放尺度] MSE: {mse_val:.6f} | RMSE: {rmse_val:.4f} | MAE: {mae_val:.4f} | "
        f"R²: {r2_val:.4f} | Target Mean: {mean_target:.4f} | NMSE: {nmse_pct:.4f}%"
    )
    if "orig_rmse" in metrics:
        print(
            f"  [物理尺度] MSE: {metrics['orig_mse']:.6f} | RMSE: {metrics['orig_rmse']:.4f} | "
            f"MAE: {metrics['orig_mae']:.4f} | R²: {metrics['orig_r2']:.4f} | "
            f"Target Mean: {metrics['orig_target_mean']:.4f} | NMSE: {metrics['orig_nmse_pct']:.4f}%"
        )

    return metrics


@torch.no_grad()
def evaluate_daily_r2(
    model: nn.Module,
    all_inputs_scaled: np.ndarray,
    sm_target_raw: np.ndarray,
    split_indices: np.ndarray,
    sequence_length: int,
    prediction_horizon: int,
    crop_size: int,
    stride: int,
    batch_size: int,
    preprocessor: DataPreprocessor,
    device: torch.device,
    split_name: str = "test",
    save_csv_path: Optional[str | Path] = None,
    use_sliding_window: bool = True,
) -> pd.DataFrame:
    """
    通过第一级滑窗推理 + 重叠平均拼接，计算指定划分中每一天完整空间图 (ORIG_IMG_H, ORIG_IMG_W)
    在原始物理尺度下的 R²、RMSE 与 MAE。
    """
    model.eval()
    records = []
    best_r2 = -float("inf")
    index_col = f"{split_name}_index"

    print(f"\n开始评估 {split_name} 集中共 {len(split_indices)} 天的逐日空间 R²（原始尺度）...")
    pbar = tqdm(enumerate(split_indices), total=len(split_indices), desc=f"逐日 R² ({split_name})")

    for split_idx, target_orig_idx in pbar:
        target_orig_idx = int(target_orig_idx)
        input_end = target_orig_idx - prediction_horizon + 1
        input_start = input_end - sequence_length

        if input_start < 0 or input_end > len(all_inputs_scaled):
            continue

        input_seq = all_inputs_scaled[input_start:input_end]
        if input_seq.shape[0] != sequence_length:
            continue

        current_r2 = np.nan
        current_rmse = np.nan
        current_mae = np.nan
        valid_pixels = 0

        try:
            pred_padded_scaled = predict_full_frame(
                model=model,
                input_seq=input_seq,
                crop_size=crop_size,
                stride=stride,
                batch_size=batch_size,
                device=device,
                use_sliding_window=use_sliding_window,
            )
            pred_orig = preprocessor.inverse_transform_target(pred_padded_scaled)
            pred_unpadded = unpad_data(pred_orig, preprocessor.orig_img_h, preprocessor.orig_img_w)
            true_unpadded = sm_target_raw[target_orig_idx, 0, :, :].astype(np.float32)

            y_true = true_unpadded.ravel()
            y_pred = pred_unpadded.ravel()
            valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
            valid_pixels = int(valid_mask.sum())

            if valid_pixels >= 2 and np.std(y_true[valid_mask]) > 1e-6:
                yt = y_true[valid_mask]
                yp = y_pred[valid_mask]
                current_r2 = float(r2_score(yt, yp))
                current_rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
                current_mae = float(np.mean(np.abs(yp - yt)))

            if not np.isnan(current_r2) and current_r2 > best_r2:
                best_r2 = current_r2
        except RuntimeError as exc:
            print(f"警告: 评估全局索引 {target_orig_idx} 时出错: {exc}")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        records.append(
            {
                index_col: split_idx,
                "original_index": target_orig_idx,
                "r2_score": current_r2,
                "rmse": current_rmse,
                "mae": current_mae,
                "valid_pixels": valid_pixels,
            }
        )
        if best_r2 > -float("inf"):
            pbar.set_postfix_str(f"Best R²={best_r2:.4f}")

    df_r2 = pd.DataFrame(records)
    if not df_r2.empty:
        valid_r2s = df_r2["r2_score"].dropna()
        if not valid_r2s.empty:
            print(
                f"{split_name} 逐日评估完成: 有效天数={len(valid_r2s)}, "
                f"Mean R²={valid_r2s.mean():.4f}, Median R²={valid_r2s.median():.4f}, "
                f"Best R²={valid_r2s.max():.4f}"
            )

    if save_csv_path is not None:
        csv_path = Path(save_csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df_r2.to_csv(csv_path, index=False)
        print(f"逐日 R² 结果已保存至: {csv_path}")

    return df_r2
