"""滑窗全图拼接推理、整段 GeoTIFF 导出与指定日期土壤湿度预测模块。"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from tqdm.auto import tqdm

from ..config import ProjectConfig
from ..data.preprocessing import DataPreprocessor, PreparedData
from ..data.raster_io import (
    compute_window_coords,
    save_geotiff,
    stitch_windows,
    unpad_data,
)


@dataclass
class SpecificDatesResult:
    dates: List[str]
    predicted_maps: List[np.ndarray]
    ground_truth_maps: List[np.ndarray]
    metrics: List[Dict[str, float]]
    output_tif_path: Optional[Path] = None


@torch.no_grad()
def predict_full_frame_sliding_window(
    model: nn.Module,
    input_seq: np.ndarray,
    crop_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """
    对单个时间窗口的填充后全图序列 input_seq (S, C, PADDED_H, PADDED_W) 执行第一级滑窗推理：
    1) 以 crop_size×crop_size、步长 stride 裁出所有子窗口 (N_win, S, C, crop_size, crop_size)；
    2) 分批送入 ViT-GRU 模型得到各子窗口单日预测 (N_win, 1, crop_size, crop_size)；
    3) 拼接回 (PADDED_H, PADDED_W)，重叠区域自动取均值。

    Returns:
        缩放尺度下的填充全图预测数组，形状 (PADDED_H, PADDED_W)。
    """
    if input_seq.ndim != 4:
        raise ValueError(f"input_seq 期望 4D (S, C, H_pad, W_pad)，实际形状: {input_seq.shape}")

    _, _, padded_h, padded_w = input_seq.shape
    coords = compute_window_coords(padded_h, padded_w, crop_size, stride)

    window_inputs = np.stack(
        [input_seq[:, :, r : r + crop_size, c : c + crop_size] for r, c in coords],
        axis=0,
    ).astype(np.float32, copy=False)

    model.eval()
    pred_chunks: List[np.ndarray] = []
    num_windows = window_inputs.shape[0]
    step = max(1, batch_size)
    use_bf16 = device.type == "cuda"
    for start in range(0, num_windows, step):
        batch_np = window_inputs[start : start + step]
        batch_tensor = torch.from_numpy(batch_np).to(device)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                batch_out = model(batch_tensor)
        else:
            batch_out = model(batch_tensor)  # (b, 1, crop_size, crop_size)
        pred_chunks.append(batch_out[:, 0, :, :].float().cpu().numpy())

    pred_patches = np.concatenate(pred_chunks, axis=0)  # (N_win, crop_size, crop_size)
    return stitch_windows(pred_patches, coords, padded_h, padded_w)


@torch.no_grad()
def predict_full_frame_direct(
    model: nn.Module,
    input_seq: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """
    对全卷积模型执行单次整幅前向推理（无需滑窗裁切与拼接）：
    - 输入: input_seq，形状 (S, C, H, W)
    - 返回: 缩放尺度下的整幅预测数组，形状 (H, W)
    """
    if input_seq.ndim != 4:
        raise ValueError(f"input_seq 期望 4D (S, C, H, W)，实际形状: {input_seq.shape}")

    model.eval()
    batch_tensor = torch.from_numpy(
        np.ascontiguousarray(input_seq[np.newaxis, ...], dtype=np.float32)
    ).to(device)
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch_tensor)
    else:
        out = model(batch_tensor)
    return out[0, 0].float().cpu().numpy()


@torch.no_grad()
def predict_full_frame(
    model: nn.Module,
    input_seq: np.ndarray,
    crop_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
    use_sliding_window: bool = True,
) -> np.ndarray:
    """统一整幅推理入口：ViT-GRU 走滑窗重叠拼接，全幅 CNN 直接单次前向推理。"""
    if use_sliding_window:
        return predict_full_frame_sliding_window(
            model=model,
            input_seq=input_seq,
            crop_size=crop_size,
            stride=stride,
            batch_size=batch_size,
            device=device,
        )
    return predict_full_frame_direct(model=model, input_seq=input_seq, device=device)


@torch.no_grad()
def generate_prediction_tif(
    model: nn.Module,
    all_inputs_scaled: np.ndarray,
    target_indices: np.ndarray,
    output_path: str | Path,
    ref_tif_path: str | Path,
    preprocessor: DataPreprocessor,
    sequence_length: int,
    prediction_horizon: int,
    crop_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
    nodata_value: float = -9999.0,
    use_sliding_window: bool = True,
) -> Optional[Path]:
    """
    对 target_indices 指定的每一天进行第一级滑窗裁剪 + 模型推理 + 重叠平均拼接，
    反归一化并裁切填充区域后导出为 LZW 压缩 GeoTIFF。
    """
    if target_indices is None or len(target_indices) == 0:
        print(f"警告: 目标索引为空，跳过生成 {output_path}")
        return None

    valid_targets: List[int] = []
    for raw_idx in target_indices:
        t = int(raw_idx)
        input_end = t - prediction_horizon + 1
        input_start = input_end - sequence_length
        if input_start >= 0 and input_end <= len(all_inputs_scaled):
            valid_targets.append(t)

    if not valid_targets:
        print(f"警告: 没有满足序列长度 ({sequence_length}) 要求的时间步，跳过生成 {output_path}")
        return None

    mode_desc = f"滑窗: {crop_size}×{crop_size}, stride={stride}" if use_sliding_window else "全幅直接推理"
    print(f"\n正在生成预测 GeoTIFF: {Path(output_path).name}")
    print(f"有效预测天数: {len(valid_targets)}/{len(target_indices)} | {mode_desc}")

    predicted_frames = np.zeros(
        (len(valid_targets), preprocessor.orig_img_h, preprocessor.orig_img_w),
        dtype=np.float32,
    )
    band_descriptions: List[str] = []

    pbar = tqdm(enumerate(valid_targets), total=len(valid_targets), desc="Inference", leave=False)
    for out_i, target_idx in pbar:
        input_end = target_idx - prediction_horizon + 1
        input_start = input_end - sequence_length
        input_seq = all_inputs_scaled[input_start:input_end]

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
        predicted_frames[out_i] = unpad_data(
            pred_orig, preprocessor.orig_img_h, preprocessor.orig_img_w
        )
        band_descriptions.append(f"day_{target_idx}")

    return save_geotiff(
        data=predicted_frames,
        output_path=output_path,
        reference_tif_path=ref_tif_path,
        nodata=nodata_value,
        compress="lzw",
        band_descriptions=band_descriptions,
    )


@torch.no_grad()
def predict_single_day(
    model: nn.Module,
    all_inputs_scaled: np.ndarray,
    sm_target_raw: np.ndarray,
    overall_day_index: int,
    sequence_length: int,
    prediction_horizon: int,
    crop_size: int,
    stride: int,
    batch_size: int,
    preprocessor: DataPreprocessor,
    device: torch.device,
    use_sliding_window: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    预测全局时间索引 overall_day_index 对应单日的土壤湿度空间分布（支持滑窗拼接与全幅推理），
    返回 (predicted_map, ground_truth_map, metrics_dict)。
    """
    input_end = overall_day_index - prediction_horizon + 1
    input_start = input_end - sequence_length
    if input_start < 0 or input_end > len(all_inputs_scaled):
        raise ValueError(
            f"全局日期索引 {overall_day_index} 无法构成有效输入窗口 [{input_start}, {input_end})。"
        )
    if overall_day_index < 0 or overall_day_index >= len(sm_target_raw):
        raise IndexError(
            f"全局日期索引 {overall_day_index} 超出目标数据范围 [0, {len(sm_target_raw)})。"
        )

    input_seq = all_inputs_scaled[input_start:input_end]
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
    true_unpadded = sm_target_raw[overall_day_index, 0, :, :].astype(np.float32)

    valid_mask = np.isfinite(pred_unpadded) & np.isfinite(true_unpadded)
    valid_pixels = int(valid_mask.sum())
    rmse, mae, r2 = float("nan"), float("nan"), float("nan")
    if valid_pixels > 1 and np.std(true_unpadded[valid_mask]) > 1e-6:
        yt = true_unpadded[valid_mask]
        yp = pred_unpadded[valid_mask]
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        mae = float(np.mean(np.abs(yp - yt)))
        r2 = float(r2_score(yt, yp))

    metrics = {
        "overall_day_index": float(overall_day_index),
        "valid_pixels": float(valid_pixels),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }
    return pred_unpadded, true_unpadded, metrics


def predict_specific_dates(
    model: nn.Module,
    prepared: PreparedData,
    cfg: ProjectConfig,
    device: torch.device,
    dates: Optional[Sequence[str]] = None,
    output_tif_path: Optional[str | Path] = None,
) -> SpecificDatesResult:
    """
    预测若干指定日历日期（YYYY-MM-DD）的土壤湿度空间分布，计算逐日 RMSE/R²，
    并可选导出多波段 GeoTIFF（附带日期波段描述与元数据标签）。
    """
    target_dates = list(dates) if dates is not None else list(cfg.predict.specific_dates)
    start_date = datetime.date.fromisoformat(cfg.data.start_date)

    processed_dates: List[str] = []
    pred_maps: List[np.ndarray] = []
    true_maps: List[np.ndarray] = []
    metrics_list: List[Dict[str, float]] = []

    print(f"\n开始预测指定日期（基准起始日期: {cfg.data.start_date}）...")
    for date_str in target_dates:
        current_date = datetime.date.fromisoformat(date_str)
        overall_day_index = (current_date - start_date).days
        try:
            pred_map, true_map, day_metrics = predict_single_day(
                model=model,
                all_inputs_scaled=prepared.all_inputs_scaled,
                sm_target_raw=prepared.sm_target_raw,
                overall_day_index=overall_day_index,
                sequence_length=cfg.model.sequence_length,
                prediction_horizon=cfg.model.prediction_horizon,
                crop_size=cfg.model.crop_size,
                stride=cfg.model.stride,
                batch_size=cfg.train.batch_size,
                preprocessor=prepared.preprocessor,
                device=device,
                use_sliding_window=cfg.use_sliding_window,
            )
            processed_dates.append(date_str)
            pred_maps.append(pred_map)
            true_maps.append(true_map)
            metrics_list.append(day_metrics)
            print(
                f"  日期 {date_str} (索引 {overall_day_index}): "
                f"有效像素={int(day_metrics['valid_pixels'])}, "
                f"RMSE={day_metrics['rmse']:.4f}, R²={day_metrics['r2']:.4f}"
            )
        except (ValueError, IndexError) as exc:
            print(f"  警告: 跳过日期 {date_str} (索引 {overall_day_index}): {exc}")

    saved_path: Optional[Path] = None
    if output_tif_path is not None and pred_maps:
        stacked_preds = np.stack(pred_maps, axis=0)
        crs_epsg = str(prepared.crs).replace("EPSG:", "") if prepared.crs is not None else "unknown"
        saved_path = save_geotiff(
            data=stacked_preds,
            output_path=output_tif_path,
            reference_tif_path=prepared.ref_tif_path,
            crs=prepared.crs,
            transform=prepared.transform,
            nodata=np.nan,
            compress="lzw",
            band_descriptions=processed_dates,
            tags={
                "description": "Predicted Soil Moisture for specific dates",
                "dates": ", ".join(processed_dates),
                "model": cfg.model_display_name,
                "crs_epsg": crs_epsg,
            },
        )

    return SpecificDatesResult(
        dates=processed_dates,
        predicted_maps=pred_maps,
        ground_truth_maps=true_maps,
        metrics=metrics_list,
        output_tif_path=saved_path,
    )
