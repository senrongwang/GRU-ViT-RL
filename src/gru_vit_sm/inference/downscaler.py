"""1km 空间降尺度推理模块（基于 32×32 滑窗推理与重叠拼接，支持单切片或批量目录）。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from ..config import ProjectConfig
from ..data.preprocessing import DataPreprocessor, stack_covariate_features
from ..data.raster_io import (
    generate_lon_lat_grids,
    load_raster,
    save_geotiff,
    unpad_data,
)
from .predictor import predict_full_frame


@torch.no_grad()
def downscale_tile(
    model: nn.Module,
    preprocessor: DataPreprocessor,
    cfg: ProjectConfig,
    device: torch.device,
    tile_name: Optional[str] = None,
    tile_dir: Optional[str | Path] = None,
    output_path: Optional[str | Path] = None,
) -> Path:
    """
    对单个 1km 协变量切片执行两级滑窗降尺度推理并导出 GeoTIFF：
    1) 先基于当前 1km 切片自身的 CRS/Transform 生成经纬度网格，再组装 10 通道特征（不含 SM）；
    2) 填充至 (PADDED_H, PADDED_W) 并应用训练集 StandardScaler；
    3) 对每个时间窗在空间上按 crop_size×crop_size、stride 滑窗推理，重叠区域平均拼接；
    4) 反归一化并裁切回原始尺寸后写入带地理参考的 GeoTIFF。
    """
    dcfg = cfg.downscale
    root_dir = Path(tile_dir) if tile_dir is not None else Path(dcfg.tile_dir)
    name = tile_name or dcfg.tile_name
    num_steps = dcfg.num_timesteps
    orig_h, orig_w = cfg.data.orig_img_h, cfg.data.orig_img_w

    pet_path = root_dir / dcfg.pet_subdir / name
    ndvi_path = root_dir / dcfg.ndvi_subdir / name
    landcover_path = root_dir / dcfg.landcover_subdir / name
    dsa_path = root_dir / dcfg.dsa_subdir / name
    precip_path = root_dir / dcfg.precip_subdir / name

    print(f"\n开始加载 1km 降尺度切片: {name} (目录: {root_dir})")
    pet_tile, raster_transform, raster_crs = load_raster(pet_path, num_steps)
    ndvi_tile, _, _ = load_raster(ndvi_path, num_steps)
    precip_tile, _, _ = load_raster(precip_path, num_steps)
    landcover_tile, _, _ = load_raster(landcover_path, 1)
    dsa_tile, _, _ = load_raster(dsa_path, 3)

    actual_steps = pet_tile.shape[0]
    if pet_tile.shape[-2:] != (orig_h, orig_w):
        raise ValueError(
            f"切片空间尺寸 {pet_tile.shape[-2:]} 与配置原始尺寸 ({orig_h}, {orig_w}) 不一致。"
        )

    seq_len = cfg.model.sequence_length
    horizon = cfg.model.prediction_horizon
    num_out_days = actual_steps - seq_len - horizon + 1
    if num_out_days <= 0:
        raise ValueError(
            f"切片时间步数 ({actual_steps}) 不足以满足 sequence_length ({seq_len}) + horizon ({horizon})。"
        )

    # 先基于当前 1km 切片自身的地理参考生成经纬度特征
    lon_tile, lat_tile = generate_lon_lat_grids(orig_h, orig_w, raster_transform, raster_crs)

    prediction_input = stack_covariate_features(
        pet=pet_tile,
        ndvi=ndvi_tile,
        landcover=landcover_tile,
        dsa=dsa_tile,
        precip=precip_tile,
        lon=lon_tile,
        lat=lat_tile,
        num_timesteps=actual_steps,
        start_date=dcfg.start_date,
        time_encoding_mode=cfg.data.time_encoding_mode,
    )
    print(f"堆叠后的 1km 预测输入形状: {prediction_input.shape}")

    # 使用局部切片均值填充切片缺失值，填充至 (PADDED_H, PADDED_W) 并应用训练集 StandardScaler
    prediction_input_scaled = preprocessor.transform_inputs(
        prediction_input, use_local_mean_fallback=True
    )

    mode_desc = (
        f"窗口: {cfg.model.crop_size}×{cfg.model.crop_size}, stride={cfg.model.stride}"
        if cfg.use_sliding_window
        else "全幅直接推理"
    )
    print(f"降尺度推理将生成 {num_out_days} 天结果 ({mode_desc})...")

    final_sm_maps = np.zeros((num_out_days, orig_h, orig_w), dtype=np.float32)
    for t_idx in tqdm(range(num_out_days), desc=f"Downscaling {name}", leave=False):
        input_seq = prediction_input_scaled[t_idx : t_idx + seq_len]
        pred_padded_scaled = predict_full_frame(
            model=model,
            input_seq=input_seq,
            crop_size=cfg.model.crop_size,
            stride=cfg.model.stride,
            batch_size=cfg.train.batch_size,
            device=device,
            use_sliding_window=cfg.use_sliding_window,
        )
        pred_orig = preprocessor.inverse_transform_target(pred_padded_scaled)
        final_sm_maps[t_idx] = unpad_data(pred_orig, orig_h, orig_w)

    center_val = final_sm_maps[-1, orig_h // 2, orig_w // 2]
    print(f"切片 {name} 降尺度完成 -> 形状: {final_sm_maps.shape}, 末日中心像元值: {center_val:.4f}")

    if output_path is None:
        stem = Path(name).stem
        out_dir = Path(dcfg.output_dir)
        output_path = out_dir / f"predicted_sm_{final_sm_maps.shape[0]}days_{stem}.tif"

    return save_geotiff(
        data=final_sm_maps,
        output_path=output_path,
        reference_tif_path=dsa_path,
        nodata=cfg.predict.nodata_value,
        compress="lzw",
    )


def downscale_directory(
    model: nn.Module,
    preprocessor: DataPreprocessor,
    cfg: ProjectConfig,
    device: torch.device,
    tile_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
) -> List[Path]:
    """批量扫描 PET 子目录下的全部 .tif 切片并执行降尺度。"""
    root_dir = Path(tile_dir) if tile_dir is not None else Path(cfg.downscale.tile_dir)
    pet_dir = root_dir / cfg.downscale.pet_subdir
    if not pet_dir.exists():
        raise FileNotFoundError(f"1km 切片 PET 目录不存在: {pet_dir}")

    tile_files = sorted(pet_dir.glob("*.tif"))
    if not tile_files:
        raise FileNotFoundError(f"目录 {pet_dir} 中未找到任何 .tif 切片文件。")

    out_root = Path(output_dir) if output_dir is not None else Path(cfg.downscale.output_dir)
    saved_paths: List[Path] = []
    print(f"\n发现 {len(tile_files)} 个待降尺度切片，开始批量推理...")
    for tile_file in tile_files:
        out_path = out_root / f"predicted_sm_{tile_file.stem}.tif"
        saved = downscale_tile(
            model=model,
            preprocessor=preprocessor,
            cfg=cfg,
            device=device,
            tile_name=tile_file.name,
            tile_dir=root_dir,
            output_path=out_path,
        )
        saved_paths.append(saved)
    return saved_paths
