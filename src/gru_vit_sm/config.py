"""项目集中配置定义与 YAML/JSON 加载工具。"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar

T = TypeVar("T")

BASE_FEATURE_NAMES: List[str] = [
    "PET",
    "NDVI",
    "Landcover",
    "DEM",
    "Slope",
    "Aspect",
    "Precip",
    "Longitude",
    "Latitude",
]

INPUT_FEATURE_NAMES: List[str] = BASE_FEATURE_NAMES + ["DOY_Sin", "DOY_Cos"]


def compute_padded_size(orig_size: int, crop_size: int, stride: int) -> int:
    """
    计算满足滑窗完全覆盖的最小填充尺寸：
    - padded >= max(orig_size, crop_size)
    - (padded - crop_size) 可被 stride 整除，保证滑窗恰好覆盖至最右/最下边界。
    """
    if orig_size <= crop_size:
        return crop_size
    steps = math.ceil((orig_size - crop_size) / stride)
    return crop_size + steps * stride


@dataclass
class DataConfig:
    data_dir: str = "data"
    pet_file: str = "PET_1723_9km.tif"
    ndvi_file: str = "NDVI_1723_9km.tif"
    precip_file: str = "CHIRPS_Precip_1723_9km.tif"
    sm_file: str = "SMAP_SM_1723_9km.tif"
    landcover_file: str = "Landcover_2019_9km.tif"
    dsa_file: str = "DEM_Slope_Aspect_9km.tif"
    lon_file: Optional[str] = "lon.tif"
    lat_file: Optional[str] = "lat.tif"
    orig_img_h: int = 130
    orig_img_w: int = 170
    num_timesteps: int = 2556
    start_date: str = "2017-01-01"
    time_encoding_mode: str = "doy_sincos"  # "doy_sincos" | "linear"
    clip_ndvi: bool = True
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    target_scaler_type: str = "minmax"

    def resolve_path(self, filename: str, base_dir: Optional[Path] = None) -> Path:
        file_path = Path(filename)
        if file_path.is_absolute():
            return file_path
        data_root = Path(self.data_dir)
        if not data_root.is_absolute() and base_dir is not None:
            data_root = base_dir / data_root
        return data_root / file_path


SUPPORTED_MODEL_ARCHS = {"vit_gru", "cnn", "gru", "vit"}
SUPPORTED_SPATIAL_MODES = {"auto", "sliding_window", "full_frame"}
SUPPORTED_CNN_PADDING_MODES = {"zeros", "replicate", "reflect"}
FORBIDDEN_SM_FEATURE_NAMES = {"sm", "sm_input", "prev_sm", "soil_moisture", "smap_sm"}


@dataclass
class ModelConfig:
    arch: str = "vit_gru"  # 可选: "vit_gru" | "cnn" | "gru" | "vit"
    spatial_mode: str = "auto"  # 可选: "auto" | "sliding_window" | "full_frame"
    crop_size: int = 32
    stride: int = 16
    patch_size: int = 4
    vit_dim: int = 384
    vit_depth: int = 12
    vit_heads: int = 6
    vit_mlp_dim: int = 512
    sequence_length: int = 5
    prediction_horizon: int = 0
    gru_hidden_dim: int = 256
    gru_num_layers: int = 2
    output_channels: int = 1
    dropout_rate: float = 0.2
    # CNN 专属参数（继承 Benchmark_models/cnn_model.py 四阶段通道，默认严格 5×5 感受野）
    cnn_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    cnn_receptive_field: int = 5
    cnn_padding_mode: str = "replicate"


@dataclass
class TrainConfig:
    batch_size: int = 512
    epochs: int = 50
    learning_rate: float = 3e-4
    min_lr: float = 1e-6
    warmup_epochs: int = 3
    scheduler: str = "cosine"
    weight_decay: float = 5e-2
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    preload_to_gpu: bool = True
    early_stopping_patience: int = 10
    min_delta: float = 5e-6
    num_workers: int = 0
    pin_memory: bool = True
    seed: int = 42
    device: str = "auto"
    save_epoch_checkpoints: bool = False


@dataclass
class OutputConfig:
    output_dir: str = "outputs"
    checkpoint_dir: str = "outputs/checkpoints"
    evaluation_dir: str = "outputs/evaluation"
    prediction_dir: str = "outputs/predictions"
    figure_dir: str = "outputs/figures"


@dataclass
class PredictConfig:
    specific_dates: List[str] = field(
        default_factory=lambda: ["2023-05-15", "2023-07-15", "2023-09-15", "2023-11-15"]
    )
    vmin: float = 0.0
    vmax: float = 0.5
    nodata_value: float = -9999.0


@dataclass
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    predict: PredictConfig = field(default_factory=PredictConfig)

    @property
    def use_sliding_window(self) -> bool:
        mode = self.model.spatial_mode.lower()
        if mode == "sliding_window":
            return True
        if mode == "full_frame":
            return False
        if mode == "auto":
            return self.model.arch.lower() == "vit_gru"
        raise ValueError(
            f"不支持的 spatial_mode: {self.model.spatial_mode}，"
            f"可选 {sorted(SUPPORTED_SPATIAL_MODES)}。"
        )

    @property
    def model_display_name(self) -> str:
        arch = self.model.arch.lower()
        if arch == "vit_gru":
            return "ViT-GRU"
        if arch == "cnn":
            rf = self.model.cnn_receptive_field
            return f"CNN-{rf}x{rf}"
        if arch == "gru":
            return "GRU"
        if arch == "vit":
            return "ViT"
        return self.model.arch

    @property
    def padded_h(self) -> int:
        if not self.use_sliding_window:
            if self.model.arch.lower() == "vit":
                return math.ceil(self.data.orig_img_h / self.model.patch_size) * self.model.patch_size
            return self.data.orig_img_h
        return compute_padded_size(self.data.orig_img_h, self.model.crop_size, self.model.stride)

    @property
    def padded_w(self) -> int:
        if not self.use_sliding_window:
            if self.model.arch.lower() == "vit":
                return math.ceil(self.data.orig_img_w / self.model.patch_size) * self.model.patch_size
            return self.data.orig_img_w
        return compute_padded_size(self.data.orig_img_w, self.model.crop_size, self.model.stride)

    @property
    def feature_names(self) -> List[str]:
        mode = self.data.time_encoding_mode.lower()
        if mode == "doy_sincos":
            return BASE_FEATURE_NAMES + ["DOY_Sin", "DOY_Cos"]
        if mode == "linear":
            return BASE_FEATURE_NAMES + ["TimeEncoding"]
        raise ValueError(
            f"不支持的 time_encoding_mode: {self.data.time_encoding_mode}，可选 'doy_sincos' 或 'linear'。"
        )

    @property
    def num_channels(self) -> int:
        return len(self.feature_names)

    def validate(self) -> None:
        arch = self.model.arch.lower()
        if arch not in SUPPORTED_MODEL_ARCHS:
            raise ValueError(
                f"不支持的模型架构 model.arch: {self.model.arch}，可选 {sorted(SUPPORTED_MODEL_ARCHS)}。"
            )
        if self.model.spatial_mode.lower() not in SUPPORTED_SPATIAL_MODES:
            raise ValueError(
                f"不支持的 spatial_mode: {self.model.spatial_mode}，可选 {sorted(SUPPORTED_SPATIAL_MODES)}。"
            )
        if self.data.time_encoding_mode.lower() not in {"doy_sincos", "linear"}:
            raise ValueError(
                f"不支持的 time_encoding_mode: {self.data.time_encoding_mode}，可选 'doy_sincos' 或 'linear'。"
            )
        # 硬性防泄漏校验：输入协变量中严禁出现土壤湿度 SM
        if any(name.lower() in FORBIDDEN_SM_FEATURE_NAMES for name in self.feature_names):
            raise ValueError(f"输入特征中严禁将目标变量 SM 作为自变量: {self.feature_names}")
        if self.data.orig_img_h <= 0 or self.data.orig_img_w <= 0:
            raise ValueError("orig_img_h 和 orig_img_w 必须为正整数。")
        if self.use_sliding_window:
            if self.model.crop_size <= 0:
                raise ValueError("crop_size 必须为正整数。")
            if self.model.stride <= 0 or self.model.stride > self.model.crop_size:
                raise ValueError(
                    f"stride ({self.model.stride}) 必须满足 1 <= stride <= crop_size ({self.model.crop_size})，"
                    "否则滑窗会产生漏覆盖区域。"
                )
        if arch == "vit_gru":
            if self.model.patch_size <= 0:
                raise ValueError("patch_size 必须为正整数。")
            if self.use_sliding_window:
                if self.model.crop_size % self.model.patch_size != 0:
                    raise ValueError(
                        f"crop_size ({self.model.crop_size}) 必须能被 ViT patch_size ({self.model.patch_size}) 整除。"
                    )
            else:
                if (
                    self.data.orig_img_h % self.model.patch_size != 0
                    or self.data.orig_img_w % self.model.patch_size != 0
                ):
                    raise ValueError(
                        f"full_frame 模式下原图尺寸 ({self.data.orig_img_h}, {self.data.orig_img_w}) "
                        f"必须能被 ViT patch_size ({self.model.patch_size}) 整除。"
                    )
        elif arch == "cnn":
            rf = self.model.cnn_receptive_field
            if rf <= 0 or rf % 2 == 0:
                raise ValueError(f"cnn_receptive_field 必须为正奇数（如 3、5、7），收到: {rf}")
            if not self.model.cnn_channels or any(c <= 0 for c in self.model.cnn_channels):
                raise ValueError(f"cnn_channels 必须为非空正整数列表，收到: {self.model.cnn_channels}")
            required_3x3 = (rf - 1) // 2
            if len(self.model.cnn_channels) < required_3x3:
                raise ValueError(
                    f"cnn_receptive_field={rf} 至少需要 {required_3x3} 层卷积，当前 cnn_channels 长度仅为 "
                    f"{len(self.model.cnn_channels)}。"
                )
            if self.model.cnn_padding_mode.lower() not in SUPPORTED_CNN_PADDING_MODES:
                raise ValueError(
                    f"不支持的 cnn_padding_mode: {self.model.cnn_padding_mode}，"
                    f"可选 {sorted(SUPPORTED_CNN_PADDING_MODES)}。"
                )
        elif arch == "gru":
            if self.model.gru_hidden_dim <= 0 or self.model.gru_num_layers <= 0:
                raise ValueError(
                    f"gru_hidden_dim ({self.model.gru_hidden_dim}) 和 "
                    f"gru_num_layers ({self.model.gru_num_layers}) 必须为正整数。"
                )
        elif arch == "vit":
            p = self.model.patch_size
            if p <= 0 or (p & (p - 1)) != 0:
                raise ValueError(
                    f"独立 ViT 的 patch_size 必须为正的 2 的幂（如 4、8、16、32），收到: {p}"
                )
            if self.model.vit_dim <= 0 or self.model.vit_heads <= 0:
                raise ValueError(
                    f"vit_dim ({self.model.vit_dim}) 和 vit_heads ({self.model.vit_heads}) 必须为正整数。"
                )
            if self.model.vit_dim % self.model.vit_heads != 0:
                raise ValueError(
                    f"vit_dim ({self.model.vit_dim}) 必须能被 vit_heads ({self.model.vit_heads}) 整除。"
                )
            if self.model.vit_depth <= 0 or self.model.vit_mlp_dim <= 0:
                raise ValueError(
                    f"vit_depth ({self.model.vit_depth}) 和 vit_mlp_dim ({self.model.vit_mlp_dim}) 必须为正整数。"
                )
            if self.use_sliding_window and self.model.crop_size % p != 0:
                raise ValueError(
                    f"crop_size ({self.model.crop_size}) 必须能被 ViT patch_size ({p}) 整除。"
                )
        if self.model.sequence_length <= 0:
            raise ValueError("sequence_length 必须为正整数。")
        if self.model.prediction_horizon < 0:
            raise ValueError("prediction_horizon 不能为负数。")
        if self.model.output_channels <= 0:
            raise ValueError("output_channels 必须为正整数。")
        if not (0.0 <= self.model.dropout_rate < 1.0):
            raise ValueError("dropout_rate 必须在 [0, 1) 之间。")
        if not (0 < self.data.train_ratio < 1):
            raise ValueError("train_ratio 必须在 (0, 1) 之间。")
        if not (0 <= self.data.val_ratio < 1):
            raise ValueError("val_ratio 必须在 [0, 1) 之间。")
        if self.data.train_ratio + self.data.val_ratio >= 1.0:
            raise ValueError("train_ratio + val_ratio 必须小于 1.0，以为测试集保留样本。")
        if self.data.target_scaler_type.lower() not in {"minmax", "standard"}:
            raise ValueError(
                f"不支持的 target_scaler_type: {self.data.target_scaler_type}，可选 'minmax' 或 'standard'。"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return out_path


def _build_dataclass(cls: Type[T], raw: Optional[Dict[str, Any]]) -> T:
    if not raw:
        return cls()
    valid_keys = {f.name for f in fields(cls)}
    unknown_keys = set(raw.keys()) - valid_keys
    if unknown_keys:
        raise ValueError(f"{cls.__name__} 存在未识别的配置项: {sorted(unknown_keys)}")
    return cls(**raw)


def load_config(config_path: Optional[str | Path] = None) -> ProjectConfig:
    """从 YAML 或 JSON 文件加载 ProjectConfig；若未提供路径则返回默认配置。"""
    if config_path is None:
        cfg = ProjectConfig()
        cfg.validate()
        return cfg

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")

    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw_cfg = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "读取 YAML 配置需要安装 PyYAML（pip install PyYAML），或改用 JSON 配置文件。"
            ) from exc
        raw_cfg = yaml.safe_load(text) or {}
    else:
        raise ValueError(f"不支持的配置文件格式: {path.suffix}（仅支持 .yaml/.yml/.json）")

    if not isinstance(raw_cfg, dict):
        raise ValueError("配置文件顶层必须是键值映射结构。")

    valid_sections = {"data", "model", "train", "output", "predict"}
    # 兼容历史 resolved_config.json 快照中已废弃的 downscale 节，直接忽略
    unknown_sections = set(raw_cfg.keys()) - valid_sections - {"downscale"}
    if unknown_sections:
        raise ValueError(f"配置文件包含未识别的顶层节: {sorted(unknown_sections)}")

    cfg = ProjectConfig(
        data=_build_dataclass(DataConfig, raw_cfg.get("data")),
        model=_build_dataclass(ModelConfig, raw_cfg.get("model")),
        train=_build_dataclass(TrainConfig, raw_cfg.get("train")),
        output=_build_dataclass(OutputConfig, raw_cfg.get("output")),
        predict=_build_dataclass(PredictConfig, raw_cfg.get("predict")),
    )
    cfg.validate()
    return cfg
