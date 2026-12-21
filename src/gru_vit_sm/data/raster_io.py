"""GeoTIFF 读写、经纬度坐标网格生成与空间填充/裁切工具。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def load_raster(
    path: str | Path,
    num_expected_bands: Optional[int] = None,
) -> Tuple[np.ndarray, object, object]:
    """将 GeoTIFF 栅格文件加载为 float32 NumPy 数组 (C, H, W)，并返回 (data, transform, crs)。"""
    import rasterio

    raster_path = Path(path)
    if not raster_path.exists():
        raise FileNotFoundError(f"栅格文件不存在: {raster_path}")

    with rasterio.open(raster_path) as src:
        data = src.read().astype(np.float32)
        nodata = src.nodata
        if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
            data[data == nodata] = np.nan

        if data.ndim == 2:
            data = data[np.newaxis, ...]

        print(f"已加载 {raster_path.name} -> 形状: {data.shape}")
        if num_expected_bands is not None and data.shape[0] != num_expected_bands:
            print(
                f"警告: 在 {raster_path.name} 中期望 {num_expected_bands} 个波段，"
                f"实际找到 {data.shape[0]} 个，请检查数据。"
            )
        return data, src.transform, src.crs


def generate_lon_lat_grids(
    height: int,
    width: int,
    raster_transform: object,
    raster_crs: object,
) -> Tuple[np.ndarray, np.ndarray]:
    """根据栅格仿射变换与 CRS 生成 WGS84 (EPSG:4326) 经纬度网格，返回形状均为 (1, H, W)。"""
    from pyproj import Transformer

    if raster_transform is None or raster_crs is None:
        raise ValueError("无法从栅格文件中获取有效的 transform 或 crs，无法生成经纬度坐标。")

    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    x_coords = raster_transform.a * cols + raster_transform.b * rows + raster_transform.c
    y_coords = raster_transform.d * cols + raster_transform.e * rows + raster_transform.f

    transformer = Transformer.from_crs(raster_crs, "EPSG:4326", always_xy=True)
    lon_grid, lat_grid = transformer.transform(x_coords, y_coords)

    lon_grid = np.asarray(lon_grid, dtype=np.float32)
    lat_grid = np.asarray(lat_grid, dtype=np.float32)
    if lon_grid.shape != (height, width) or lat_grid.shape != (height, width):
        raise RuntimeError(
            f"生成的经纬度网格形状异常: lon={lon_grid.shape}, lat={lat_grid.shape}，期望 ({height}, {width})。"
        )

    return lon_grid[np.newaxis, ...], lat_grid[np.newaxis, ...]


def pad_data(
    data: np.ndarray,
    padded_h: int,
    padded_w: int,
    pad_value: float = 0.0,
) -> np.ndarray:
    """对空间维度 (H, W) 进行右下角填充，支持 (H, W)、(C, H, W) 和 (T, C, H, W)。"""
    if data.ndim == 2:
        data = data[np.newaxis, ...]

    if data.ndim not in (3, 4):
        raise ValueError(f"pad_data 仅支持 2D/3D/4D 数组，收到维度: {data.ndim}")

    orig_h, orig_w = data.shape[-2], data.shape[-1]
    pad_h = padded_h - orig_h
    pad_w = padded_w - orig_w

    if pad_h < 0 or pad_w < 0:
        raise ValueError(f"填充尺寸 ({padded_h}, {padded_w}) 小于原始尺寸 ({orig_h}, {orig_w})。")

    if data.ndim == 3:
        pad_width = ((0, 0), (0, pad_h), (0, pad_w))
    else:
        pad_width = ((0, 0), (0, 0), (0, pad_h), (0, pad_w))

    return np.pad(data, pad_width, mode="constant", constant_values=pad_value)


def unpad_data(padded_data: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """从最后两个空间维度裁切移除填充。"""
    return padded_data[..., :orig_h, :orig_w]


def compute_window_coords(
    padded_h: int,
    padded_w: int,
    crop_size: int,
    stride: int,
) -> List[Tuple[int, int]]:
    """
    计算在 (padded_h, padded_w) 图像上以窗口 crop_size×crop_size、步长 stride 滑动的全部左上角坐标 (row, col)。
    保证覆盖整幅填充图像直至最右与最下边缘。
    """
    if crop_size <= 0 or stride <= 0:
        raise ValueError(f"crop_size ({crop_size}) 与 stride ({stride}) 必须为正整数。")
    if padded_h < crop_size or padded_w < crop_size:
        raise ValueError(
            f"填充尺寸 ({padded_h}, {padded_w}) 不能小于滑窗尺寸 ({crop_size}, {crop_size})。"
        )

    rows = list(range(0, padded_h - crop_size + 1, stride))
    if rows[-1] != padded_h - crop_size:
        rows.append(padded_h - crop_size)

    cols = list(range(0, padded_w - crop_size + 1, stride))
    if cols[-1] != padded_w - crop_size:
        cols.append(padded_w - crop_size)

    return [(r, c) for r in rows for c in cols]


def stitch_windows(
    patches: np.ndarray,
    coords: Sequence[Tuple[int, int]],
    padded_h: int,
    padded_w: int,
) -> np.ndarray:
    """
    将多个滑窗预测子块 (N, crop_size, crop_size) 或 (N, 1, crop_size, crop_size)
    按坐标 coords 拼接回 (padded_h, padded_w)，重叠区域自动取算术平均。
    """
    arr = np.asarray(patches, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    if arr.ndim != 3:
        raise ValueError(f"stitch_windows 期望 (N, H, W) 或 (N, 1, H, W)，收到形状: {arr.shape}")
    if len(arr) != len(coords):
        raise ValueError(f"预测子块数量 ({len(arr)}) 与窗口坐标数量 ({len(coords)}) 不一致。")

    crop_h, crop_w = arr.shape[1], arr.shape[2]
    pred_sum = np.zeros((padded_h, padded_w), dtype=np.float64)
    weight_sum = np.zeros((padded_h, padded_w), dtype=np.float64)

    for (r, c), patch in zip(coords, arr):
        valid = np.isfinite(patch)
        pred_sum[r : r + crop_h, c : c + crop_w] += np.where(valid, patch, 0.0)
        weight_sum[r : r + crop_h, c : c + crop_w] += valid.astype(np.float64)

    stitched = np.full((padded_h, padded_w), np.nan, dtype=np.float32)
    covered = weight_sum > 0
    stitched[covered] = (pred_sum[covered] / weight_sum[covered]).astype(np.float32)
    return stitched


def save_geotiff(
    data: np.ndarray,
    output_path: str | Path,
    reference_tif_path: Optional[str | Path] = None,
    crs: Optional[object] = None,
    transform: Optional[object] = None,
    nodata: Optional[float] = -9999.0,
    compress: Optional[str] = "lzw",
    band_descriptions: Optional[Sequence[str]] = None,
    tags: Optional[Dict[str, str]] = None,
) -> Path:
    """将 2D (H, W) 或 3D (T, H, W) 数组写入带地理参考的 GeoTIFF 文件。"""
    import rasterio

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 3:
        raise ValueError(f"save_geotiff 期望 2D 或 3D 数组，实际形状: {arr.shape}")

    bands, height, width = arr.shape
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    profile: Dict[str, object] = {}
    if reference_tif_path is not None:
        with rasterio.open(reference_tif_path) as ref_src:
            profile = ref_src.profile.copy()
            if crs is None:
                crs = ref_src.crs
            if transform is None:
                transform = ref_src.transform

    if crs is None or transform is None:
        raise ValueError("保存 GeoTIFF 需要提供 reference_tif_path 或同时提供 crs 与 transform。")

    write_arr = arr.copy()
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        write_arr[~np.isfinite(write_arr)] = nodata

    profile.update(
        {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": bands,
            "dtype": rasterio.float32,
            "crs": crs,
            "transform": transform,
            "nodata": nodata,
        }
    )
    if compress:
        profile["compress"] = compress

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(write_arr)
        if band_descriptions is not None:
            for idx, desc in enumerate(band_descriptions, start=1):
                if idx <= bands:
                    dst.set_band_description(idx, str(desc))
        if tags:
            dst.update_tags(**{str(k): str(v) for k, v in tags.items()})

    print(f"GeoTIFF 已保存至: {os.fspath(out_path)} (形状: {write_arr.shape})")
    return out_path
