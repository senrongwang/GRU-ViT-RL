"""数据加载、预处理与 PyTorch Dataset 模块（dataset 相关导出采用延迟加载以避免强依赖 torch）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .preprocessing import (
    DataPreprocessor,
    PreparedData,
    StackedRasterData,
    build_time_encoding_channels,
    load_and_stack_features,
    prepare_data,
    split_time_indices,
    stack_covariate_features,
)
from .raster_io import (
    compute_window_coords,
    generate_lon_lat_grids,
    load_raster,
    pad_data,
    save_geotiff,
    stitch_windows,
    unpad_data,
)

if TYPE_CHECKING:
    from .dataset import (
        FastFullFrameLoader,
        FastSlidingWindowLoader,
        FullFrameTemporalDataset,
        SpatioTemporalDataset,
        build_dataloaders,
    )

_DATASET_EXPORTS = {
    "FastFullFrameLoader",
    "FastSlidingWindowLoader",
    "FullFrameTemporalDataset",
    "SpatioTemporalDataset",
    "build_dataloaders",
}


def __getattr__(name: str):
    if name in _DATASET_EXPORTS:
        from . import dataset

        return getattr(dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DataPreprocessor",
    "FastFullFrameLoader",
    "FastSlidingWindowLoader",
    "FullFrameTemporalDataset",
    "PreparedData",
    "SpatioTemporalDataset",
    "StackedRasterData",
    "build_dataloaders",
    "build_time_encoding_channels",
    "compute_window_coords",
    "generate_lon_lat_grids",
    "load_and_stack_features",
    "load_raster",
    "pad_data",
    "prepare_data",
    "save_geotiff",
    "split_time_indices",
    "stack_covariate_features",
    "stitch_windows",
    "unpad_data",
]
