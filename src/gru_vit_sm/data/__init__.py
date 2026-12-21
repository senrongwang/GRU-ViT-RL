"""数据加载、预处理与 PyTorch Dataset 模块。"""

from .dataset import (
    FastFullFrameLoader,
    FastSlidingWindowLoader,
    FullFrameTemporalDataset,
    SpatioTemporalDataset,
    build_dataloaders,
)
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
