"""推理与降尺度模块（支持第一级 32×32 滑窗推理拼接与 1km 降尺度）。"""

from .downscaler import downscale_directory, downscale_tile
from .predictor import (
    SpecificDatesResult,
    generate_prediction_tif,
    predict_full_frame,
    predict_full_frame_direct,
    predict_full_frame_sliding_window,
    predict_single_day,
    predict_specific_dates,
)

__all__ = [
    "SpecificDatesResult",
    "downscale_directory",
    "downscale_tile",
    "generate_prediction_tif",
    "predict_full_frame",
    "predict_full_frame_direct",
    "predict_full_frame_sliding_window",
    "predict_single_day",
    "predict_specific_dates",
]
