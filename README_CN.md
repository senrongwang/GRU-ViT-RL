# GRU-ViT-RL：土壤湿度时空模拟与残差学习框架

[English](README.md) | [中文](README_CN.md)

模块化两阶段 Python 工程，用于黄土高原 2017–2023 年逐日 9 km 土壤湿度无泄漏时空模拟、残差校正与空间适用性诊断：

- **第一阶段（时空协变量建模与注意力诊断）**：两级滑窗 **GRU-ViT**（`ViT-GRU`）及同口径纯协变量基准模型（**CNN-5×5**、独立 **GRU**、独立 **ViT**），支持全幅重叠拼接 GeoTIFF 导出、逐日空间精度评估以及 Patch10 全季节 Attention Rollout 分析（**Fig. 3**）。
- **第二阶段（无经纬度残差学习 `GRU-ViT-RL` / `SMAP-RL` 与适用性诊断）**：基于嵌套贝叶斯超参数优化（RF + GB + XGBoost 等权集成）的 7 折留一站点（LOSO）、3 折留一年（LOYO）、前向时间验证（`2021–2022 → 2023`）、外部 10 cm 跨观测网评估（`MAQU` 与 `SONTE-China`）、误差能量分解（$\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{ubRMSE}^2$）及全黄土高原特征包络越界（MESS）与加权不相似度/适用域（`DI/AOA`）诊断。

---

## 核心设计原则

1. **纯协变量输入（默认 `doy_sincos` 11 通道，严禁目标 SM 泄漏）**：
   `[PET, NDVI, Landcover, DEM, Slope, Aspect, Precip, Longitude, Latitude, DOY_Sin, DOY_Cos]`
   （若设 `time_encoding_mode: "linear"`，则切换为 10 通道单调 `TimeEncoding` 基线；`SMAP_SM_1723_9km.tif` 仅作为目标标签，由 `src/gru_vit_sm/config.py` 硬校验防止泄漏。）
2. **统一时间划分（无泄漏）**：
   所有第一阶段 YAML 配置与 `DataConfig` 默认统一采用 **`Train 70% / Val 15% / Test 15%`**（`2,556` 天对应 **1,789 / 383 / 384 天**）。
   *提示*：历史已训练权重会在其 `checkpoints/resolved_config.json` 中记录当时实际使用的划分比例；`scripts/run_attention_experiment.py` 会动态读取并如实输出该划分，若与当前 `0.70 / 0.15 / 0.15` 默认配置不同将打印明确警告。
3. **缺失值填充与无污染标准化顺序**：
   - 上游在导出 GeoTIFF 前可先执行离线时序插补（如前 10 天均值填充）；
   - 流水线内 `DataPreprocessor` 仅使用**训练集各通道全局均值**填充协变量残余 `NaN`/`Inf`（零验证/测试泄漏），目标 SM 的 `NaN` 永不填充，仅在损失与评估时掩码忽略；
   - `StandardScaler` **仅在原始未填充像元 `(orig_img_h, orig_img_w)` 上拟合与应用**，标准化完成后再以 `0.0`（标准化中性均值）补零填充至 `(padded_h, padded_w)`，避免边缘填充 0 混入均值/方差统计或被映射为极端负值。
4. **两级空间滑窗架构（`ViT-GRU` 与独立 `ViT`）**：
   - 原始栅格 `(130, 170)` 填充至 `(144, 176)`，按 `32 × 32`、`stride=16`（50% 重叠）切片；全图推理自动**重叠平均拼接**并裁切回 `(130, 170)`。
   - `ViT-GRU` 在子窗口内按 `4 × 4` patch 切分（`8 × 8 = 64` patches），以 CLS token 聚合空间特征，经 12 层 ViT + 2 层 GRU 与 MLP 解码器输出 `(1, 32, 32)`。

---

## 第一阶段模型与训练超参一览

四个第一阶段模型共享相同的 11 通道纯协变量输入、`70% / 15% / 15%` 划分、目标 `MinMaxScaler`、余弦预热学习率调度（`warmup_epochs=3`, `min_lr=1e-6`）与梯度裁剪（`1.0`）。

| 模型 | 配置文件 | 空间模式与尺寸 | 时间映射（`sl` / `horizon`） | 结构超参 | 参数量 | 优化与训练超参 | 输出目录 |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| **ViT-GRU**（默认 / Exp2） | `configs/default.yaml`、`configs/exp2_doy_reg.yaml` | `sliding_window` `32×32` (`stride=16`)，填充 `(144, 176)` | `[t-4..t] → t`（`5` / `0`） | `patch=4` (`8×8=64`), `dim=384, depth=12, heads=6, mlp=512, gru=256×2, dropout=0.2` | `13,470,176` | `lr=3e-4, bs=512, wd=0.05, epochs=50, patience=10, AMP=bf16` | `outputs/`、`outputs/exp2_doy_reg/` |
| **CNN-5×5** | `configs/cnn_5x5.yaml` | `full_frame` `(130, 170)` | `t → t`（`1` / `0`） | 严格 `5×5` 感受野，通道 `[64, 128, 256, 512]`，`replicate` 填充，`dropout=0.1` | `246,337` | `lr=1e-3, bs=32, wd=0.01, epochs=100, patience=15, AMP=bf16` | `outputs/cnn_5x5/` |
| **GRU**（像元级） | `configs/gru.yaml` | `full_frame` `(130, 170)`（逐像元独立） | `[t-9..t] → t`（`10` / `0`） | `hidden=64, layers=2, dropout=0.2` | `39,809` | `lr=1e-3, bs=2` (`44,200` 像元序列/批), `wd=0.0, epochs=50, patience=10, AMP=off` | `outputs/gru/` |
| **ViT**（独立空间） | `configs/vit.yaml` | `sliding_window` `32×32` (`stride=16`)，填充 `(144, 176)` | `t → t`（`1` / `0`） | `patch=8` (`4×4=16`), `dim=32, heads=4, depth=2, mlp=256, dropout=0.1`, 3 级 `PixelShuffle(2)` | `78,081` | `lr=1e-4, bs=32, wd=0.0, epochs=50, patience=10, AMP=bf16` | `outputs/vit/` |

> 将对应 YAML 中 `model.prediction_horizon` 设为 `1` 即可切换为次日超前预测任务。

---

## 项目结构

```text
GRU-ViT-RL/
├── README.md                                  # 英文说明文档
├── README_CN.md                               # 中文说明文档（本文件）
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── default.yaml                           # ViT-GRU 默认配置（11 通道，doy_sincos，70/15/15）
│   ├── exp2_doy_reg.yaml                      # ViT-GRU Exp2 实验配置 -> outputs/exp2_doy_reg/
│   ├── cnn_5x5.yaml                           # 严格 5×5 感受野 CNN 基准 -> outputs/cnn_5x5/
│   ├── gru.yaml                               # 独立像元级 GRU 基准 -> outputs/gru/
│   ├── vit.yaml                               # 独立 ViT 基准（sliding_window 32×32, patch=8）
│   └── demo_synthetic.yaml                    # 合成样例冒烟测试配置
├── data/                                      # 本地数据集目录（已被 .gitignore 忽略）
├── scripts/
│   ├── train.py                               # 第一阶段训练入口
│   ├── evaluate.py                            # 第一阶段整体指标与逐日空间 R² 评估
│   ├── predict.py                             # 第一阶段整段与指定日期 GeoTIFF 导出
│   ├── generate_synthetic_demo.py             # 生成轻量合成 EPSG:3857 GeoTIFF 样例数据
│   ├── run_attention_experiment.py            # Patch10 全季节 Attention Rollout 实验（Fig. 3）
│   ├── run_attention_experiment_3x3.py        # Fig. 3 的 3×3 对齐排版重绘（只读缓存）
│   └── stage2_rl/
│       ├── run_rl_benchmark.py                # 第二阶段嵌套贝叶斯 RL 基准（LOSO/LOYO/前向/跨网）
│       ├── analyze_error_decomposition.py     # MSE = Bias² + ubRMSE² 误差分解与亚像元变异性
│       ├── analyze_plateau_extrapolation_aoa.py  # 全黄土高原 MESS 外推与 DI/AOA 空间诊断
│       └── plot_loso_and_plateau_aoa_2x2.py   # LOSO 与 AOA 2×2 组合图绘制
├── src/gru_vit_sm/
│   ├── config.py                              # 配置定义、最小填充计算与防泄漏校验
│   ├── data/
│   │   ├── __init__.py                        # PEP 562 延迟导入 torch（预处理与 IO 可无 torch 运行）
│   │   ├── raster_io.py                       # GeoTIFF 读写、经纬度网格、填充与滑窗拼接
│   │   ├── preprocessing.py                   # 特征组装、缺失值填充、划分与无填充污染标准化
│   │   └── dataset.py                         # 滑窗与全幅时空 PyTorch Dataset / Loader
│   ├── models/
│   │   ├── factory.py                         # 统一模型工厂 build_model 与权重加载
│   │   ├── vit_gru.py                         # ViT_GRU_Regressor（32×32 子窗 + 4×4 patch）
│   │   ├── cnn.py                             # 严格 5×5 感受野 CNN_SM_Regressor
│   │   ├── gru.py                             # 独立像元级 GRU_SM_Regressor
│   │   └── vit.py                             # 独立 ViT_SM_Regressor（2 的幂 patch + PixelShuffle）
│   ├── training/trainer.py                    # 掩码 MSE 训练、AMP、Cosine Warmup 与早停
│   ├── evaluation/evaluator.py                # 整体评估与逐日空间 R² 评估
│   ├── inference/predictor.py                 # 重叠滑窗拼接与 GeoTIFF 导出
│   ├── visualization/plots.py                 # 训练曲线、逐日 R² 直方图与空间对比图
│   └── utils/                                 # 随机种子、设备选择与检查点查找
└── tests/
    └── test_core_modules.py                   # 单元测试（配置、无污染标准化、无 torch 导入、四类模型）
```

---

## 数据准备说明

原始栅格与站点表格受 `.gitignore` 忽略，请按以下格式放置于 `data/`（若无原始数据，可直接使用合成样例生成器验证流程）。

### 第一阶段逐日 9 km GeoTIFF（`data/`）

- **投影与网格**：`EPSG:3857`（WGS 84 / Pseudo-Mercator），像元 `9000 m × 9000 m`，尺寸 `130 × 170`（`100.82°E–114.48°E`, `33.62°N–41.85°N`）
- **时段**：`2017-01-01` 至 `2023-12-31`（共 `2,556` 个逐日波段，无缺日）

| 文件名 | 用途 | 波段数 | 类型 | 数据来源说明 |
| :--- | :--- | ---: | :--- | :--- |
| `SMAP_SM_1723_9km.tif` | 目标变量 SM（`m³/m³`） | 2,556 | `float32` | SMAP 9 km 表层土壤湿度 |
| `PET_1723_9km.tif` | 输入协变量（`mm/d`） | 2,556 | `float32/64` | 潜在蒸散发 PET |
| `NDVI_1723_9km.tif` | 输入协变量（截断至 `[-1, 1]`） | 2,556 | `float32` | MODIS / NOAA NDVI |
| `CHIRPS_Precip_1723_9km.tif` | 输入协变量（`mm/d`） | 2,556 | `float32` | CHIRPS 逐日降水 |
| `DEM_Slope_Aspect_9km.tif` | 静态地形（`DEM`, `Slope`, `Aspect`） | 3 | `float32` | DEM 及其派生坡度、坡向 |
| `Landcover_2019_9km.tif` | 静态地表覆盖 | 1 | `uint8` | CGLS-LC100（2019 分类） |
| `lon.tif`, `lat.tif` | 可选静态经纬度网格 | 各 1 | `float32` | WGS84 像元中心（缺失时可自动计算） |

- **可选 Patch10 交叉校验文件**：`data/sm280patch10.tif`（`32 × 32`，对应切片 `[32:64, 96:128]`）；缺失时 `run_attention_experiment.py` 会自动基于 `SMAP_SM_1723_9km.tif` 仿射变换推导空间范围。

### 第二阶段残差学习输入（`data/stage2_rl/` 或通过 CLI 参数指定）

- `--local-data`（默认 `data/stage2_rl/local_station_pairs.xlsx`）：本地 7 站逐月匹配表，含 `日期`、`站点`、`土地覆盖类型`、`经度`、`纬度`、`stationSM`、`SMAP`、`CNN`、`GRU`、`VIT`、`GRU-VIT`、`ndvi`、`pet`、`precip`。
- `--external-data`（默认 `data/stage2_rl/matched_10cm_all_models.csv`）：外部 10 cm 跨网匹配表（`MAQU` 与 `SONTE-China`），含 `network`、`station`、`pixel_id`、`year_month`、`date_time`、`soil_moisture`、`SMAP`、`CNN`、`GRU`、`ViT`、`GRU-ViT`、`ndvi`、`pet`、`precip`。
- `--monthly-dir`（默认 `data/stage2_rl/monthly/`）：84 波段月均栅格（`2017-01` 至 `2023-12`）：`GRU_VIT_monthly_mean.tif`、`NDVI_1723_monthly.tif`、`PET_1723_monthly.tif`、`CHIRPS_Precip_1723_monthly.tif`。
- `--mask-tif`（默认 `data/stage2_rl/loess_plateau_mask_monthly.tif`）：裁剪后的黄土高原 9 km 掩膜栅格。

---

## 环境安装

```bash
pip install -r requirements.txt
# 可选：可编辑安装（脚本也支持直接运行）
pip install -e .
```

> `gru_vit_sm.data.raster_io` 与 `gru_vit_sm.data.preprocessing` 已采用延迟导入，未安装 PyTorch 时也可独立导入使用。

---

## 快速开始

### 0. 合成样例冒烟测试（无需原始栅格）

```bash
python scripts/generate_synthetic_demo.py
python scripts/train.py --config configs/demo_synthetic.yaml
python scripts/evaluate.py --config configs/demo_synthetic.yaml --splits val test --daily-r2
python scripts/predict.py --config configs/demo_synthetic.yaml --splits val test
```

### 1. 第一阶段训练、评估与预测

```bash
# 训练各模型
python scripts/train.py --config configs/default.yaml       # 或 configs/exp2_doy_reg.yaml
python scripts/train.py --config configs/cnn_5x5.yaml
python scripts/train.py --config configs/gru.yaml
python scripts/train.py --config configs/vit.yaml

# 整体评估与逐日空间 R²
python scripts/evaluate.py --config configs/exp2_doy_reg.yaml --splits val test --daily-r2
python scripts/evaluate.py --config configs/cnn_5x5.yaml --splits val test --daily-r2
python scripts/evaluate.py --config configs/gru.yaml --splits val test --daily-r2
python scripts/evaluate.py --config configs/vit.yaml --splits val test --daily-r2

# 导出预测 GeoTIFF
python scripts/predict.py --config configs/exp2_doy_reg.yaml --splits train val test --sample-val-day 50
python scripts/predict.py --config configs/cnn_5x5.yaml --splits val test --skip-specific-dates
python scripts/predict.py --config configs/gru.yaml --splits val test
python scripts/predict.py --config configs/vit.yaml --splits val test
```

### 2. Patch10 全季节注意力 Rollout 实验（**Fig. 3**）

**前置依赖**：`scripts/run_attention_experiment.py` 依赖上述生成的 `outputs/exp2_doy_reg/checkpoints/{resolved_config.json, preprocessor.pkl, best_model.pth}`、`outputs/exp2_doy_reg/predictions/Prediction_{Validation,Test}_SM.tif` 以及 `outputs/cnn_5x5/predictions/Prediction_{Validation,Test}_SM.tif`（可通过 `--exp-dir`、`--cnn-dir`、`--patch10-tif` 指定路径；`sm280patch10.tif` 为可选校验文件）。

```bash
# 完整计算（输出 Fig3_attention_seasonal.{png,pdf}、attention_diagnostic_panels.{png,pdf}、
# ATTENTION_QUANTITATIVE_TABLES.md、CSV/JSON 及 _plot_cache.npz）
python scripts/run_attention_experiment.py

# 使用缓存快速重绘
python scripts/run_attention_experiment.py --use-cache

# 3×3 对齐布局版本（仅读缓存，输出至 outputs/attention_experiment_3x3/）
python scripts/run_attention_experiment_3x3.py
```

### 3. 第二阶段残差学习、误差分解与 AOA/DI 诊断

所有第二阶段脚本均支持显式命令行路径参数（可用 `--help` 查看）：

```bash
# 嵌套贝叶斯交叉验证（7 折 LOSO、3 折 LOYO、2021-2022 -> 2023 前向验证及外部 10 cm 跨网迁移）
python scripts/stage2_rl/run_rl_benchmark.py --output-dir outputs/stage2_rl/benchmark

# MSE = Bias² + ubRMSE² 误差分解与 SONTE-China 亚像元变异性
python scripts/stage2_rl/analyze_error_decomposition.py \
  --rl-dir outputs/stage2_rl/benchmark \
  --output-dir outputs/stage2_rl/representativeness

# 全黄土高原 MESS 包络外推与加权 DI/AOA 空间诊断
python scripts/stage2_rl/analyze_plateau_extrapolation_aoa.py \
  --rl-dir outputs/stage2_rl/benchmark \
  --output-dir outputs/stage2_rl/representativeness

# 生成 2×2 组合出版图（Fig_loso_and_plateau_aoa_2x2.{png,svg,pdf}）
python scripts/stage2_rl/plot_loso_and_plateau_aoa_2x2.py \
  --rep-dir outputs/stage2_rl/representativeness
```

---

## 单元测试

```bash
python -m unittest -v tests/test_core_modules.py
```
