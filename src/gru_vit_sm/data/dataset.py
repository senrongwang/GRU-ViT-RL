"""第一级滑窗裁剪时空序列 PyTorch Dataset 与高速 GPU/CPU DataLoader 构建模块。"""

from __future__ import annotations

import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..config import ProjectConfig
from .preprocessing import PreparedData
from .raster_io import compute_window_coords


class SpatioTemporalDataset(Dataset):
    """
    第一级（数据加载阶段 · 滑窗裁剪子窗口）时空数据集：

    对已填充至 (PADDED_H, PADDED_W) 的全幅时空栅格，按窗口尺寸 crop_size × crop_size、
    步长 stride 在空间维度滑动，并按序列长度 sequence_length 在时间维度滑动：
    - 输入块形状: (sequence_length, C, crop_size, crop_size)
      时间窗口: [t, t + sequence_length)
    - 目标块形状: (1, crop_size, crop_size)
      对应同空间位置的单日目标时刻: t + sequence_length - 1 + prediction_horizon
      （prediction_horizon=0 表示预测输入序列末日；k>=1 表示提前 k 天预测）
    """

    def __init__(
        self,
        all_inputs: np.ndarray | torch.Tensor,
        all_targets: np.ndarray | torch.Tensor,
        sequence_length: int,
        crop_size: int = 32,
        stride: int = 16,
        prediction_horizon: int = 0,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError(f"sequence_length 必须为正整数，收到: {sequence_length}")
        if prediction_horizon < 0:
            raise ValueError(f"prediction_horizon 不能为负数，收到: {prediction_horizon}")
        if crop_size <= 0 or stride <= 0:
            raise ValueError(f"crop_size ({crop_size}) 和 stride ({stride}) 必须为正整数。")

        if not isinstance(all_inputs, torch.Tensor):
            self.all_inputs = torch.from_numpy(np.asarray(all_inputs)).float()
        else:
            self.all_inputs = all_inputs.float()

        if not isinstance(all_targets, torch.Tensor):
            self.all_targets = torch.from_numpy(np.asarray(all_targets)).float()
        else:
            self.all_targets = all_targets.float()

        if self.all_inputs.ndim != 4 or self.all_targets.ndim != 4:
            raise ValueError(
                f"期望输入和目标均为 4D 张量 (T, C, H_pad, W_pad)，"
                f"实际为 inputs={tuple(self.all_inputs.shape)}, targets={tuple(self.all_targets.shape)}。"
            )
        if self.all_inputs.shape[0] != self.all_targets.shape[0]:
            raise ValueError(
                f"输入时间步数 ({self.all_inputs.shape[0]}) 与目标时间步数 ({self.all_targets.shape[0]}) 不一致。"
            )
        if self.all_inputs.shape[-2:] != self.all_targets.shape[-2:]:
            raise ValueError(
                f"输入空间尺寸 {tuple(self.all_inputs.shape[-2:])} 与目标空间尺寸 {tuple(self.all_targets.shape[-2:])} 不一致。"
            )

        self.sequence_length = sequence_length
        self.crop_size = crop_size
        self.stride = stride
        self.prediction_horizon = prediction_horizon
        self.total_timesteps = self.all_inputs.shape[0]
        self.padded_h, self.padded_w = int(self.all_inputs.shape[2]), int(self.all_inputs.shape[3])

        self.min_required_length = self.sequence_length + self.prediction_horizon
        if self.total_timesteps < self.min_required_length:
            raise ValueError(
                f"总时间步 ({self.total_timesteps}) 过短，无法满足 sequence_length ({sequence_length}) "
                f"+ prediction_horizon ({prediction_horizon}) = {self.min_required_length} 的最小长度要求。"
            )

        self.num_time_samples = self.total_timesteps - self.sequence_length - self.prediction_horizon + 1
        self.window_coords: List[Tuple[int, int]] = compute_window_coords(
            self.padded_h, self.padded_w, self.crop_size, self.stride
        )
        self.num_windows = len(self.window_coords)

    def __len__(self) -> int:
        return self.num_time_samples * self.num_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        total = len(self)
        if idx < 0:
            idx += total
        if idx < 0 or idx >= total:
            raise IndexError(f"样本索引 {idx} 超出范围 [0, {total})。")

        t_idx = idx // self.num_windows
        win_idx = idx % self.num_windows
        row, col = self.window_coords[win_idx]

        input_start = t_idx
        input_end = t_idx + self.sequence_length
        target_t = t_idx + self.sequence_length - 1 + self.prediction_horizon

        input_block = self.all_inputs[
            input_start:input_end, :, row : row + self.crop_size, col : col + self.crop_size
        ]
        target_block = self.all_targets[
            target_t, :, row : row + self.crop_size, col : col + self.crop_size
        ]
        return input_block, target_block


class FastSlidingWindowLoader:
    """
    面向大显存 GPU（如 48GB RTX 4090）的高速向量化滑窗批量加载器：
    将完整填充栅格一次性常驻显存，通过零拷贝 unfold 视图在 GPU 上直接批量索引
    (B, seq_len, C, crop_size, crop_size) 与 (B, 1, crop_size, crop_size)，
    消除 Python __getitem__ 逐样本循环与 CPU->GPU 带宽瓶颈。
    """

    def __init__(
        self,
        all_inputs: np.ndarray | torch.Tensor,
        all_targets: np.ndarray | torch.Tensor,
        sequence_length: int,
        crop_size: int,
        stride: int,
        prediction_horizon: int,
        batch_size: int,
        shuffle: bool,
        device: torch.device,
    ) -> None:
        self.sequence_length = sequence_length
        self.crop_size = crop_size
        self.stride = stride
        self.prediction_horizon = prediction_horizon
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = device

        x_tensor = (
            all_inputs.float().to(device)
            if isinstance(all_inputs, torch.Tensor)
            else torch.from_numpy(np.asarray(all_inputs, dtype=np.float32)).to(device)
        )
        y_tensor = (
            all_targets.float().to(device)
            if isinstance(all_targets, torch.Tensor)
            else torch.from_numpy(np.asarray(all_targets, dtype=np.float32)).to(device)
        )

        self.total_timesteps = int(x_tensor.shape[0])
        padded_h, padded_w = int(x_tensor.shape[2]), int(x_tensor.shape[3])
        if (padded_h - crop_size) % stride != 0 or (padded_w - crop_size) % stride != 0:
            raise ValueError(
                f"FastSlidingWindowLoader 要求 (padded - crop_size) 可被 stride 整除，"
                f"收到 ({padded_h}, {padded_w}), crop={crop_size}, stride={stride}。"
            )

        # 零拷贝 unfold 视图: (T, n_rows, n_cols, C, crop_size, crop_size)
        self.x_grid = (
            x_tensor.unfold(2, crop_size, stride)
            .unfold(3, crop_size, stride)
            .permute(0, 2, 3, 1, 4, 5)
        )
        self.y_grid = (
            y_tensor.unfold(2, crop_size, stride)
            .unfold(3, crop_size, stride)
            .permute(0, 2, 3, 1, 4, 5)
        )
        self.n_rows = int(self.x_grid.shape[1])
        self.n_cols = int(self.x_grid.shape[2])
        self.num_windows = self.n_rows * self.n_cols
        self.num_time_samples = self.total_timesteps - sequence_length - prediction_horizon + 1
        self.total_samples = self.num_time_samples * self.num_windows
        self.seq_offsets = torch.arange(sequence_length, device=device, dtype=torch.long)

    def __len__(self) -> int:
        return math.ceil(self.total_samples / self.batch_size)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        if self.shuffle:
            indices = torch.randperm(self.total_samples, device=self.device)
        else:
            indices = torch.arange(self.total_samples, device=self.device)

        for start in range(0, self.total_samples, self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            t_idx = torch.div(batch_idx, self.num_windows, rounding_mode="floor")
            win_idx = batch_idx % self.num_windows
            r_idx = torch.div(win_idx, self.n_cols, rounding_mode="floor")
            c_idx = win_idx % self.n_cols

            t_seq = t_idx.unsqueeze(1) + self.seq_offsets.unsqueeze(0)  # (B, S)
            x_batch = self.x_grid[t_seq, r_idx.unsqueeze(1), c_idx.unsqueeze(1)]  # (B, S, C, 32, 32)

            target_t = t_idx + self.sequence_length - 1 + self.prediction_horizon
            y_batch = self.y_grid[target_t, r_idx, c_idx]  # (B, 1, 32, 32)
            yield x_batch, y_batch


class FullFrameTemporalDataset(Dataset):
    """
    全幅时空序列数据集（面向 CNN 等全卷积模型，无需 32×32 滑窗裁切与额外填充）：
    - 输入块形状: (sequence_length, C, H, W)，时间窗口 [t, t + sequence_length)
    - 目标块形状: (1, H, W)，目标时刻 t + sequence_length - 1 + prediction_horizon
    """

    def __init__(
        self,
        all_inputs: np.ndarray | torch.Tensor,
        all_targets: np.ndarray | torch.Tensor,
        sequence_length: int = 1,
        prediction_horizon: int = 0,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError(f"sequence_length 必须为正整数，收到: {sequence_length}")
        if prediction_horizon < 0:
            raise ValueError(f"prediction_horizon 不能为负数，收到: {prediction_horizon}")

        if isinstance(all_inputs, torch.Tensor):
            self.all_inputs = all_inputs if all_inputs.dtype == torch.float32 else all_inputs.float()
        else:
            arr_in = np.asarray(all_inputs, dtype=np.float32)
            self.all_inputs = torch.from_numpy(arr_in)

        if isinstance(all_targets, torch.Tensor):
            self.all_targets = all_targets if all_targets.dtype == torch.float32 else all_targets.float()
        else:
            arr_tgt = np.asarray(all_targets, dtype=np.float32)
            self.all_targets = torch.from_numpy(arr_tgt)

        if self.all_inputs.ndim != 4 or self.all_targets.ndim != 4:
            raise ValueError(
                f"期望输入和目标均为 4D 张量 (T, C, H, W)，"
                f"实际为 inputs={tuple(self.all_inputs.shape)}, targets={tuple(self.all_targets.shape)}。"
            )
        if self.all_inputs.shape[0] != self.all_targets.shape[0]:
            raise ValueError(
                f"输入时间步数 ({self.all_inputs.shape[0]}) 与目标时间步数 ({self.all_targets.shape[0]}) 不一致。"
            )
        if self.all_inputs.shape[-2:] != self.all_targets.shape[-2:]:
            raise ValueError(
                f"输入空间尺寸 {tuple(self.all_inputs.shape[-2:])} 与目标空间尺寸 {tuple(self.all_targets.shape[-2:])} 不一致。"
            )

        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.total_timesteps = int(self.all_inputs.shape[0])
        self.min_required_length = self.sequence_length + self.prediction_horizon
        if self.total_timesteps < self.min_required_length:
            raise ValueError(
                f"总时间步 ({self.total_timesteps}) 过短，无法满足 sequence_length ({sequence_length}) "
                f"+ prediction_horizon ({prediction_horizon}) = {self.min_required_length} 的最小长度要求。"
            )
        self.num_time_samples = self.total_timesteps - self.sequence_length - self.prediction_horizon + 1

    def __len__(self) -> int:
        return self.num_time_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        total = len(self)
        if idx < 0:
            idx += total
        if idx < 0 or idx >= total:
            raise IndexError(f"样本索引 {idx} 超出范围 [0, {total})。")

        input_start = idx
        input_end = idx + self.sequence_length
        target_t = idx + self.sequence_length - 1 + self.prediction_horizon
        return self.all_inputs[input_start:input_end], self.all_targets[target_t]


class FastFullFrameLoader:
    """面向显存充裕 GPU 的全幅时空批量加载器，直接按时间索引在显存上切片 (B, S, C, H, W)。"""

    def __init__(
        self,
        all_inputs: np.ndarray | torch.Tensor,
        all_targets: np.ndarray | torch.Tensor,
        sequence_length: int,
        prediction_horizon: int,
        batch_size: int,
        shuffle: bool,
        device: torch.device,
    ) -> None:
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = device

        self.x_tensor = (
            all_inputs.float().to(device)
            if isinstance(all_inputs, torch.Tensor)
            else torch.from_numpy(np.asarray(all_inputs, dtype=np.float32)).to(device)
        )
        self.y_tensor = (
            all_targets.float().to(device)
            if isinstance(all_targets, torch.Tensor)
            else torch.from_numpy(np.asarray(all_targets, dtype=np.float32)).to(device)
        )
        self.total_timesteps = int(self.x_tensor.shape[0])
        self.num_time_samples = self.total_timesteps - sequence_length - prediction_horizon + 1
        self.total_samples = self.num_time_samples
        self.seq_offsets = torch.arange(sequence_length, device=device, dtype=torch.long)

    def __len__(self) -> int:
        return math.ceil(self.total_samples / self.batch_size)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        if self.shuffle:
            indices = torch.randperm(self.total_samples, device=self.device)
        else:
            indices = torch.arange(self.total_samples, device=self.device)

        for start in range(0, self.total_samples, self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            if self.sequence_length == 1:
                x_batch = self.x_tensor[batch_idx].unsqueeze(1)
            else:
                t_seq = batch_idx.unsqueeze(1) + self.seq_offsets.unsqueeze(0)
                x_batch = self.x_tensor[t_seq]
            target_t = batch_idx + self.sequence_length - 1 + self.prediction_horizon
            y_batch = self.y_tensor[target_t]
            yield x_batch, y_batch


LoaderType = Union[DataLoader, FastSlidingWindowLoader, FastFullFrameLoader]


def build_dataloaders(
    prepared: PreparedData,
    cfg: ProjectConfig,
    device: Optional[torch.device] = None,
    splits: Optional[Sequence[str]] = None,
) -> Dict[str, Optional[LoaderType]]:
    """根据配置的空间模式（滑窗或全幅）构建 train/val/test Loader。"""
    seq_len = cfg.model.sequence_length
    horizon = cfg.model.prediction_horizon
    crop_size = cfg.model.crop_size
    stride = cfg.model.stride
    min_len = seq_len + horizon
    use_sliding = cfg.use_sliding_window

    use_gpu_loader = (
        cfg.train.preload_to_gpu
        and device is not None
        and device.type == "cuda"
        and (
            (not use_sliding)
            or (
                (cfg.padded_h - crop_size) % stride == 0
                and (cfg.padded_w - crop_size) % stride == 0
            )
        )
    )

    all_splits = {
        "train": (prepared.X_train, prepared.y_train, True),
        "val": (prepared.X_val, prepared.y_val, False),
        "test": (prepared.X_test, prepared.y_test, False),
    }
    target_splits = list(splits) if splits is not None else ["train", "val", "test"]

    loaders: Dict[str, Optional[LoaderType]] = {k: None for k in all_splits}
    for name in target_splits:
        if name not in all_splits:
            raise ValueError(f"未知的数据集划分名: {name}，可选 'train'、'val'、'test'。")
        x_arr, y_arr, shuffle = all_splits[name]
        if len(x_arr) >= min_len:
            if not use_sliding:
                if use_gpu_loader:
                    assert device is not None
                    loader: LoaderType = FastFullFrameLoader(
                        x_arr,
                        y_arr,
                        sequence_length=seq_len,
                        prediction_horizon=horizon,
                        batch_size=cfg.train.batch_size,
                        shuffle=shuffle,
                        device=device,
                    )
                    print(
                        f"{name} 全幅 GPU-Loader 已创建: {loader.total_samples} 天 "
                        f"({x_arr.shape[-2]}×{x_arr.shape[-1]}, seq_len={seq_len}, "
                        f"{len(loader)} batches/epoch, 常驻显存)。"
                    )
                else:
                    ds_full = FullFrameTemporalDataset(
                        x_arr,
                        y_arr,
                        sequence_length=seq_len,
                        prediction_horizon=horizon,
                    )
                    loader = DataLoader(
                        ds_full,
                        batch_size=cfg.train.batch_size,
                        shuffle=shuffle,
                        num_workers=cfg.train.num_workers,
                        pin_memory=bool(cfg.train.pin_memory and device is not None and device.type == "cuda"),
                    )
                    print(
                        f"{name} 全幅 DataLoader 已创建: {len(ds_full)} 天 "
                        f"({x_arr.shape[-2]}×{x_arr.shape[-1]}, seq_len={seq_len}, "
                        f"{len(loader)} batches/epoch, 按批传输至设备)。"
                    )
            elif use_gpu_loader:
                assert device is not None
                loader = FastSlidingWindowLoader(
                    x_arr,
                    y_arr,
                    sequence_length=seq_len,
                    crop_size=crop_size,
                    stride=stride,
                    prediction_horizon=horizon,
                    batch_size=cfg.train.batch_size,
                    shuffle=shuffle,
                    device=device,
                )
                print(
                    f"{name} GPU-Loader 已创建: {loader.num_time_samples} 时间窗 × {loader.num_windows} 空间子窗 "
                    f"({crop_size}×{crop_size}, stride={stride}) = {loader.total_samples} 样本 "
                    f"({len(loader)} batches/epoch, 常驻显存)。"
                )
            else:
                ds = SpatioTemporalDataset(
                    x_arr,
                    y_arr,
                    sequence_length=seq_len,
                    crop_size=crop_size,
                    stride=stride,
                    prediction_horizon=horizon,
                )
                loader = DataLoader(
                    ds,
                    batch_size=cfg.train.batch_size,
                    shuffle=shuffle,
                    num_workers=cfg.train.num_workers,
                    pin_memory=bool(cfg.train.pin_memory and device is not None and device.type == "cuda"),
                )
                print(
                    f"{name} DataLoader 已创建: {ds.num_time_samples} 时间窗 × {ds.num_windows} 空间子窗 "
                    f"({crop_size}×{crop_size}, stride={stride}) = {len(ds)} 样本。"
                )
            loaders[name] = loader
        else:
            loaders[name] = None
            print(
                f"警告: {name} 划分时间步数 ({len(x_arr)}) 小于最小所需长度 ({min_len})，跳过创建。"
            )

    return loaders
