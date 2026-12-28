"""多源遥感特征组装、缺失值统计与填充、时间序列划分及归一化管理。"""

from __future__ import annotations

import datetime
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..config import ProjectConfig
from .raster_io import generate_lon_lat_grids, load_raster, pad_data


@dataclass
class StackedRasterData:
    inputs: np.ndarray  # (T, C, H, W)
    target: np.ndarray  # (T, 1, H, W)
    transform: object
    crs: object
    feature_names: List[str]
    ref_tif_path: Path


@dataclass
class PreparedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    all_inputs_scaled: np.ndarray
    sm_target_raw: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    preprocessor: "DataPreprocessor"
    transform: object
    crs: object
    ref_tif_path: Path
    feature_names: List[str]


def build_time_encoding_channels(
    num_timesteps: int,
    start_date: str = "2017-01-01",
    mode: str = "doy_sincos",
) -> np.ndarray:
    """
    构建时间编码通道，返回形状 (T, C_time, 1, 1) 的 float32 数组：
    - mode="doy_sincos": 周期性年日编码 [sin(2π·DOY/365.25), cos(2π·DOY/365.25)] (2 通道)，
      消除跨年份外推时的单调分布偏移；
    - mode="linear": 单调线性编码 linspace(0, 1, T) (1 通道，兼容早期基线实验)。
    """
    m = mode.lower()
    if m == "doy_sincos":
        base = datetime.date.fromisoformat(start_date)
        doys = np.array(
            [(base + datetime.timedelta(days=t)).timetuple().tm_yday for t in range(num_timesteps)],
            dtype=np.float64,
        )
        angles = 2.0 * np.pi * doys / 365.25
        sin_ch = np.sin(angles).astype(np.float32)
        cos_ch = np.cos(angles).astype(np.float32)
        return np.stack([sin_ch, cos_ch], axis=1)[:, :, np.newaxis, np.newaxis]
    if m == "linear":
        lin = np.linspace(0.0, 1.0, num_timesteps, dtype=np.float32)
        return lin[:, np.newaxis, np.newaxis, np.newaxis]
    raise ValueError(f"不支持的 time_encoding_mode: {mode}，可选 'doy_sincos' 或 'linear'。")


def stack_covariate_features(
    pet: np.ndarray,
    ndvi: np.ndarray,
    landcover: np.ndarray,
    dsa: np.ndarray,
    precip: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    num_timesteps: int,
    start_date: str = "2017-01-01",
    time_encoding_mode: str = "doy_sincos",
) -> np.ndarray:
    """
    按统一通道顺序组装协变量特征张量 (T, C, H, W)（不包含目标 SM）。
    - time_encoding_mode="doy_sincos"（11 通道，默认）：
      [PET, NDVI, Landcover, DEM, Slope, Aspect, Precip, Longitude, Latitude, DOY_Sin, DOY_Cos]
    - time_encoding_mode="linear"（10 通道）：
      [PET, NDVI, Landcover, DEM, Slope, Aspect, Precip, Longitude, Latitude, TimeEncoding]
    """
    orig_h, orig_w = pet.shape[-2], pet.shape[-1]

    landcover_exp = np.broadcast_to(landcover[np.newaxis, ...], (num_timesteps, 1, orig_h, orig_w))
    dsa_exp = np.broadcast_to(dsa[np.newaxis, ...], (num_timesteps, 3, orig_h, orig_w))
    lon_exp = np.broadcast_to(lon[np.newaxis, ...], (num_timesteps, 1, orig_h, orig_w))
    lat_exp = np.broadcast_to(lat[np.newaxis, ...], (num_timesteps, 1, orig_h, orig_w))

    time_channels = build_time_encoding_channels(
        num_timesteps=num_timesteps,
        start_date=start_date,
        mode=time_encoding_mode,
    )
    c_time = time_channels.shape[1]
    time_exp = np.broadcast_to(time_channels, (num_timesteps, c_time, orig_h, orig_w))

    feature_list = [
        pet[:, np.newaxis, ...],
        ndvi[:, np.newaxis, ...],
        landcover_exp,
        dsa_exp[:, 0:1, ...],  # DEM
        dsa_exp[:, 1:2, ...],  # Slope
        dsa_exp[:, 2:3, ...],  # Aspect
        precip[:, np.newaxis, ...],
        lon_exp,
        lat_exp,
        time_exp,
    ]

    return np.concatenate(feature_list, axis=1).astype(np.float32, copy=False)


def split_time_indices(
    num_timesteps: int,
    train_ratio: float,
    val_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按时间先后顺序划分训练、验证与测试索引，避免时间序列泄漏。"""
    num_train = int(num_timesteps * train_ratio)
    num_val = int(num_timesteps * val_ratio)
    indices = np.arange(num_timesteps, dtype=np.int64)
    train_indices = indices[:num_train]
    val_indices = indices[num_train : num_train + num_val]
    test_indices = indices[num_train + num_val :]
    return train_indices, val_indices, test_indices


def load_and_stack_features(cfg: ProjectConfig) -> StackedRasterData:
    """加载配置指定的全部输入与目标 GeoTIFF，校验维度并堆叠为 (T, C, H, W)。"""
    dcfg = cfg.data
    t_steps = dcfg.num_timesteps
    orig_h, orig_w = dcfg.orig_img_h, dcfg.orig_img_w

    pet_path = dcfg.resolve_path(dcfg.pet_file)
    ndvi_path = dcfg.resolve_path(dcfg.ndvi_file)
    sm_path = dcfg.resolve_path(dcfg.sm_file)
    precip_path = dcfg.resolve_path(dcfg.precip_file)
    landcover_path = dcfg.resolve_path(dcfg.landcover_file)
    dsa_path = dcfg.resolve_path(dcfg.dsa_file)

    print("\n开始加载栅格数据...")
    pet_data, raster_transform, raster_crs = load_raster(pet_path, t_steps)
    ndvi_data, _, _ = load_raster(ndvi_path, t_steps)
    if dcfg.clip_ndvi:
        finite_ndvi = np.isfinite(ndvi_data)
        overflow_cnt = int(((ndvi_data > 1.0) | (ndvi_data < -1.0))[finite_ndvi].sum())
        if overflow_cnt > 0:
            print(f"  NDVI 异常值截断: 将 {overflow_cnt} 个超出 [-1, 1] 的像元截断至 [-1, 1]。")
            ndvi_data = np.where(finite_ndvi, np.clip(ndvi_data, -1.0, 1.0), np.nan).astype(np.float32)
    sm_target, _, _ = load_raster(sm_path, t_steps)
    precip_data, _, _ = load_raster(precip_path, t_steps)
    landcover_data, _, _ = load_raster(landcover_path, 1)
    dsa_data, _, _ = load_raster(dsa_path, 3)

    expected_dyn = (t_steps, orig_h, orig_w)
    for name, arr, expected in [
        ("PET", pet_data, expected_dyn),
        ("NDVI", ndvi_data, expected_dyn),
        ("Precip", precip_data, expected_dyn),
        ("SM Target", sm_target, expected_dyn),
        ("Landcover", landcover_data, (1, orig_h, orig_w)),
        ("DSA", dsa_data, (3, orig_h, orig_w)),
    ]:
        if arr.shape != expected:
            raise ValueError(f"{name} 数据形状不匹配: 实际 {arr.shape} vs 期望 {expected}")

    if dcfg.lon_file and dcfg.lat_file:
        print("\n从指定 GeoTIFF 加载经纬度坐标网格...")
        lon_data, _, _ = load_raster(dcfg.resolve_path(dcfg.lon_file), 1)
        lat_data, _, _ = load_raster(dcfg.resolve_path(dcfg.lat_file), 1)
        if lon_data.shape != (1, orig_h, orig_w) or lat_data.shape != (1, orig_h, orig_w):
            raise ValueError(
                f"经纬度文件形状不匹配: lon={lon_data.shape}, lat={lat_data.shape} vs (1, {orig_h}, {orig_w})"
            )
    else:
        print("\n基于栅格 CRS/Transform 生成经纬度坐标网格...")
        lon_data, lat_data = generate_lon_lat_grids(orig_h, orig_w, raster_transform, raster_crs)
        print(f"已生成经纬度数据 -> 形状: lon={lon_data.shape}, lat={lat_data.shape}")

    all_inputs = stack_covariate_features(
        pet=pet_data,
        ndvi=ndvi_data,
        landcover=landcover_data,
        dsa=dsa_data,
        precip=precip_data,
        lon=lon_data,
        lat=lat_data,
        num_timesteps=t_steps,
        start_date=dcfg.start_date,
        time_encoding_mode=dcfg.time_encoding_mode,
    )
    target_4d = sm_target[:, np.newaxis, ...].astype(np.float32, copy=False)

    feature_names = cfg.feature_names
    print(f"堆叠后的输入特征形状: {all_inputs.shape} ({feature_names})")
    print(f"目标 SM 形状: {target_4d.shape}")

    return StackedRasterData(
        inputs=all_inputs,
        target=target_4d,
        transform=raster_transform,
        crs=raster_crs,
        feature_names=feature_names,
        ref_tif_path=landcover_path,
    )


class DataPreprocessor:
    """
    管理输入与目标变量的缺失值填充、标准化/归一化与空间填充，并支持持久化保存。

    职责说明：
    - 缺失值填充：对协变量栅格中残余的 NaN/Inf 使用训练集各通道全局均值填充
      （若上游在生成 GeoTIFF 前已执行离线时序插补，如前 10 天均值填充，本步骤仅处理
      残余缺失值，且严格不引入验证/测试集泄漏）；目标变量 SM 的 NaN 永不填充，仅在
      损失与评估时通过掩码忽略。
    - 空间填充与标准化顺序：仅在原始未填充像元 (orig_img_h, orig_img_w) 上拟合及应用
      各通道 StandardScaler；标准化完成后再补零填充至 (padded_h, padded_w)，避免边缘
      填充区 0 混入均值/方差统计或被映射为异常负 z-score。
    """

    def __init__(
        self,
        feature_names: List[str],
        orig_img_h: int,
        orig_img_w: int,
        padded_h: int,
        padded_w: int,
        target_scaler_type: str = "minmax",
    ) -> None:
        self.feature_names = list(feature_names)
        self.num_channels = len(self.feature_names)
        self.orig_img_h = orig_img_h
        self.orig_img_w = orig_img_w
        self.padded_h = padded_h
        self.padded_w = padded_w
        self.target_scaler_type = target_scaler_type.lower()

        self.channel_fill_values: List[float] = [0.0] * self.num_channels
        self.input_scalers: List[object] = []
        self.target_scaler: Optional[object] = None
        self.is_fitted: bool = False

    def _create_scalers(self) -> None:
        from sklearn.preprocessing import MinMaxScaler, StandardScaler

        self.input_scalers = [StandardScaler() for _ in range(self.num_channels)]
        if self.target_scaler_type == "minmax":
            self.target_scaler = MinMaxScaler()
        elif self.target_scaler_type == "standard":
            self.target_scaler = StandardScaler()
        else:
            raise ValueError(f"不支持的 target_scaler_type: {self.target_scaler_type}")

    def fit(self, X_train_raw: np.ndarray, y_train_raw: np.ndarray) -> "DataPreprocessor":
        """仅在训练集上拟合通道均值、输入 StandardScaler 和目标 Scaler。"""
        if X_train_raw.shape[1] != self.num_channels:
            raise ValueError(
                f"输入通道数 ({X_train_raw.shape[1]}) 与 feature_names ({self.num_channels}) 不一致。"
            )

        self._create_scalers()
        print("\n在训练集上统计缺失值并拟合归一化器...")

        X_filled = X_train_raw.astype(np.float32, copy=True)
        for c in range(self.num_channels):
            channel_data = X_filled[:, c, :, :]
            invalid_mask = ~np.isfinite(channel_data)
            finite_mask = ~invalid_mask
            fill_val = float(np.mean(channel_data[finite_mask])) if finite_mask.any() else 0.0
            self.channel_fill_values[c] = fill_val
            if invalid_mask.any():
                ratio = invalid_mask.sum() / channel_data.size * 100.0
                print(
                    f"  输入通道 {c} ({self.feature_names[c]}): 训练集 NaN/Inf 占比 {ratio:.4f}%，"
                    f"使用训练集均值 {fill_val:.4f} 填充。"
                )
                channel_data[invalid_mask] = fill_val
            else:
                print(f"  输入通道 {c} ({self.feature_names[c]}): 未检测到 NaN/Inf。")

        for c in range(self.num_channels):
            flat = X_filled[:, c, :, :].reshape(-1, 1)
            flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
            if flat.size > 0:
                self.input_scalers[c].fit(flat)

        y_flat = y_train_raw.reshape(-1, 1)
        finite_y = np.isfinite(y_flat).ravel()
        invalid_count = int((~finite_y).sum())
        if invalid_count > 0:
            print(
                f"  目标变量 (SM): 训练集包含 {invalid_count} 个 NaN/Inf "
                f"({invalid_count / y_flat.size * 100.0:.4f}%)，将在损失计算时掩码忽略。"
            )
        if finite_y.any():
            assert self.target_scaler is not None
            self.target_scaler.fit(y_flat[finite_y])
        else:
            print("警告: 训练集目标变量全为非有限值，无法拟合目标 Scaler。")

        self.is_fitted = True
        return self

    def transform_inputs(
        self,
        X_raw: np.ndarray,
        use_local_mean_fallback: bool = False,
    ) -> np.ndarray:
        """
        对输入特征 (T, C, H, W) 执行：
        1) 原始 NaN/Inf 填充（默认使用训练集通道均值，可选局部通道均值）；
        2) 在未填充的原始像元上应用各通道 StandardScaler；
        3) 标准化后再空间填充至 (padded_h, padded_w)，填充值固定为 0.0（标准化中性均值）。
        """
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor 尚未拟合，请先调用 fit() 或 load()。")
        if X_raw.shape[1] != self.num_channels:
            raise ValueError(
                f"输入通道数 ({X_raw.shape[1]}) 与已拟合通道数 ({self.num_channels}) 不匹配。"
            )

        X_filled = X_raw.astype(np.float32, copy=True)
        for c in range(self.num_channels):
            channel_data = X_filled[:, c, :, :]
            invalid_mask = ~np.isfinite(channel_data)
            if invalid_mask.any():
                if use_local_mean_fallback and np.isfinite(channel_data).any():
                    fill_val = float(np.nanmean(channel_data))
                else:
                    fill_val = self.channel_fill_values[c]
                channel_data[invalid_mask] = fill_val

        X_scaled_orig = np.empty_like(X_filled, dtype=np.float32)
        for c in range(self.num_channels):
            orig_shape = X_filled[:, c, :, :].shape
            flat = X_filled[:, c, :, :].reshape(-1, 1)
            flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
            scaler = self.input_scalers[c]
            if flat.size > 0 and hasattr(scaler, "mean_"):
                X_scaled_orig[:, c, :, :] = scaler.transform(flat).reshape(orig_shape)
            else:
                X_scaled_orig[:, c, :, :] = flat.reshape(orig_shape)

        X_scaled = pad_data(
            X_scaled_orig, self.padded_h, self.padded_w, pad_value=0.0
        ).astype(np.float32, copy=False)
        return X_scaled

    def _target_scaler_is_fitted(self) -> bool:
        return self.target_scaler is not None and (
            hasattr(self.target_scaler, "data_min_") or hasattr(self.target_scaler, "mean_")
        )

    def transform_target(self, y_raw: np.ndarray) -> np.ndarray:
        """对目标 SM (T, 1, H, W) 执行 NaN 空间填充并归一化，同时完整保留所有 NaN 位置。"""
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor 尚未拟合，请先调用 fit() 或 load()。")

        y_padded = pad_data(y_raw.astype(np.float32, copy=False), self.padded_h, self.padded_w, pad_value=np.nan)
        if not self._target_scaler_is_fitted():
            return y_padded

        out = np.full_like(y_padded, np.nan, dtype=np.float32)
        flat = y_padded.reshape(-1, 1)
        finite_mask = np.isfinite(flat).ravel()
        if finite_mask.any():
            assert self.target_scaler is not None
            transformed = self.target_scaler.transform(flat[finite_mask]).astype(np.float32)
            out_flat = out.reshape(-1, 1)
            out_flat[finite_mask] = transformed
        return out

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """将模型预测结果反归一化回物理土壤湿度尺度，安全保留 NaN。"""
        arr = np.asarray(y_scaled, dtype=np.float32)
        if not self._target_scaler_is_fitted():
            return arr.copy()

        out = np.full_like(arr, np.nan, dtype=np.float32)
        flat = arr.reshape(-1, 1)
        finite_mask = np.isfinite(flat).ravel()
        if finite_mask.any():
            assert self.target_scaler is not None
            restored = self.target_scaler.inverse_transform(flat[finite_mask]).astype(np.float32)
            out_flat = out.reshape(-1, 1)
            out_flat[finite_mask] = restored
        return out

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            pickle.dump(self, f)
        print(f"预处理器已保存至: {out_path}")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "DataPreprocessor":
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"预处理器文件不存在: {in_path}")
        with in_path.open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"文件 {in_path} 不是有效的 DataPreprocessor 对象。")
        return obj


def prepare_data(
    cfg: ProjectConfig,
    preprocessor: Optional[DataPreprocessor] = None,
) -> PreparedData:
    """端到端加载、划分并归一化训练/验证/测试集。"""
    stacked = load_and_stack_features(cfg)
    train_indices, val_indices, test_indices = split_time_indices(
        cfg.data.num_timesteps,
        cfg.data.train_ratio,
        cfg.data.val_ratio,
    )
    print(
        f"\n按时间划分数据集: 训练集={len(train_indices)}, "
        f"验证集={len(val_indices)}, 测试集={len(test_indices)}"
    )

    X_train_raw = stacked.inputs[train_indices]
    y_train_raw = stacked.target[train_indices]
    X_val_raw = stacked.inputs[val_indices]
    y_val_raw = stacked.target[val_indices]
    X_test_raw = stacked.inputs[test_indices]
    y_test_raw = stacked.target[test_indices]

    if preprocessor is None:
        preprocessor = DataPreprocessor(
            feature_names=stacked.feature_names,
            orig_img_h=cfg.data.orig_img_h,
            orig_img_w=cfg.data.orig_img_w,
            padded_h=cfg.padded_h,
            padded_w=cfg.padded_w,
            target_scaler_type=cfg.data.target_scaler_type,
        )
        preprocessor.fit(X_train_raw, y_train_raw)
    else:
        if preprocessor.feature_names != stacked.feature_names:
            raise ValueError(
                f"已加载预处理器的特征顺序 {preprocessor.feature_names} "
                f"与当前配置 {stacked.feature_names} 不一致。"
            )

    X_train = preprocessor.transform_inputs(X_train_raw)
    X_val = preprocessor.transform_inputs(X_val_raw)
    X_test = preprocessor.transform_inputs(X_test_raw)

    y_train = preprocessor.transform_target(y_train_raw)
    y_val = preprocessor.transform_target(y_val_raw)
    y_test = preprocessor.transform_target(y_test_raw)

    all_inputs_scaled = np.concatenate([X_train, X_val, X_test], axis=0)
    print(
        f"数据预处理完成 -> 填充后形状: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}"
    )

    return PreparedData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        all_inputs_scaled=all_inputs_scaled,
        sm_target_raw=stacked.target,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        preprocessor=preprocessor,
        transform=stacked.transform,
        crs=stacked.crs,
        ref_tif_path=stacked.ref_tif_path,
        feature_names=stacked.feature_names,
    )
