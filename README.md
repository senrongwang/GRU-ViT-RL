# GRU-ViT 土壤湿度时空模拟项目

本项目由原始 Notebook `GRU_VIT_SM_SMAP（1209）.ipynb` 重构升级为模块化 Python 工程，采用 **两级空间滑窗 + Vision Transformer (ViT) + GRU + MLP Spatial Decoder** 架构对 SMAP 9km 土壤湿度进行无泄漏时空模拟，并支持整段 GeoTIFF 导出、逐日空间精度分析与指定日期预测可视化。

## 核心架构与数据流

1. **纯协变量输入（默认 `doy_sincos` 11 通道，不包含目标 SM）**：
   `[PET, NDVI, Landcover, DEM, Slope, Aspect, Precip, Longitude, Latitude, DOY_Sin, DOY_Cos]`
   （若设 `time_encoding_mode: "linear"`，则使用早期基线的 10 通道单调 `TimeEncoding`；`SMAP_SM_1723_9km.tif` 仅作为目标标签，框架内含防泄漏硬校验。）
2. **统一时间划分（无泄漏）**：
   所有配置与默认 `DataConfig` 统一采用 **`Train 0.7 / Val 0.15 / Test 0.15`**（`2556` 天对应 **Train 1789 / Val 383 / Test 384 天**），缺失值均值与归一化器仅在训练集上拟合。
3. **主模型两级空间架构（ViT-GRU）**：
   - **第一级（滑窗裁剪子窗口）**：将原始栅格 `(130, 170)` 填充至 `(PADDED_H, PADDED_W)`（默认 `crop_size=32, stride=16` 时为 `(144, 176)`；若 `stride=32` 无重叠时为 `(160, 192)`），按 `32 × 32` 滑窗与 `seq_len` 裁出 `(seq_len, C, 32, 32)` 输入与同位置单日目标 `(1, 32, 32)`；
   - **第二级（ViT Patch 编码 + GRU 时序建模）**：ViT 在子窗口内按 `4 × 4` patch 切分（`8 × 8 = 64` patches），以 CLS token 聚合空间特征，经 GRU 时序建模与 MLP 解码输出 `(1, 32, 32)`；全图推理自动**重叠平均拼接**并裁切回 `(130, 170)`。

### 模型与配置一览

| 模型 | 配置文件 | 空间模式与尺寸 | 时间映射（`sl` / `horizon`） | 核心结构超参 | 参数量 | 输出目录 |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| **ViT-GRU**（默认 / Exp2） | `configs/default.yaml`、`configs/exp2_doy_reg.yaml` | 滑窗 `32×32` (`stride=16`)，填充 `(144, 176)` | `[t-4..t] → t`（`5` / `0`） | `patch=4, dim=384, depth=12, heads=6, mlp=512, gru=256×2, dropout=0.2` | `13,470,176` | `outputs/`、`outputs/exp2_doy_reg/` |
| **CNN-5×5** | `configs/cnn_5x5.yaml` | 全幅 `(130, 170)` | `t → t`（`1` / `0`） | 严格 `5×5` 感受野，通道 `[64, 128, 256, 512]`，`replicate` 填充 | `246,337` | `outputs/cnn_5x5/` |
| **GRU**（独立像元级） | `configs/gru.yaml` | 全幅 `(130, 170)`（逐像元独立建模） | `[t-9..t] → t`（`10` / `0`） | `hidden=64, layers=2, dropout=0.2, lr=1e-3, bs=2 (44,200 像元序列/批), AMP=off` | `39,809` | `outputs/gru/` |
| **ViT**（独立空间） | `configs/vit.yaml` | 全幅按 `patch=8` 填充至 `(136, 176)` | `t → t`（`1` / `0`） | `patch=8 (17×22=374 patches), dim=32, heads=4, depth=2, mlp=256, dropout=0.1` + 3 级 `PixelShuffle(2)` | `89,537` | `outputs/vit/` |

> 注：以上模型均严格不含目标 SM 输入，统一使用 `0.7 / 0.15 / 0.15` 时间划分。独立 GRU 与 ViT 抽离自 `Untitled0.ipynb`，如欲复现原 Notebook 的次日预测任务，将对应 YAML 中 `model.prediction_horizon` 设为 `1` 即可。

## 项目结构

```text
SM/
├── configs/
│   ├── default.yaml                 # ViT-GRU 默认配置（两级滑窗 + 周期性 DOY 编码）
│   ├── exp2_doy_reg.yaml            # ViT-GRU Exp2 实验配置
│   ├── cnn_5x5.yaml                 # 严格 5×5 感受野 CNN 基准模型配置（sl=1，不含 SM）
│   ├── gru.yaml                     # 独立像元级 GRU 基准模型配置（sl=10, horizon=0，不含 SM）
│   └── vit.yaml                     # 独立 ViT 空间基准模型配置（sl=1, horizon=0, t→t, patch=8，不含 SM）
├── data/                            # 遥感栅格数据目录（保持原始数据不变）
├── scripts/                         # 可直接运行的命令行入口
│   ├── train.py                     # 模型训练、预处理器保存与训练曲线绘制
│   ├── evaluate.py                  # 整体评估（缩放 + 物理尺度）与全图逐日 R² 统计/直方图
│   └── predict.py                   # Train/Val/Test 滑窗拼接 GeoTIFF、单日与指定日期导出
├── src/gru_vit_sm/                  # 核心模块包
│   ├── config.py                    # Dataclass 配置、最小覆盖填充计算与校验
│   ├── data/
│   │   ├── raster_io.py             # GeoTIFF 读写、经纬度网格、padding/unpadding、滑窗坐标与重叠拼接
│   │   ├── preprocessing.py         # 纯协变量特征组装（不含 SM）、缺失值处理、时间划分与 Scaler 持久化
│   │   └── dataset.py               # 滑窗 Dataset/GPU-Loader 与全幅时空 Dataset/Loader
│   ├── models/
│   │   ├── factory.py               # 多模型统一工厂 build_model 与权重加载
│   │   ├── vit_gru.py               # 32×32 子窗口 + 4×4 Patch 的 ViT_GRU_Regressor（Many-to-One）
│   │   ├── cnn.py                   # 严格 5×5 空间感受野的全卷积 CNN_SM_Regressor（不含 SM）
│   │   ├── gru.py                   # 独立像元级 GRU_SM_Regressor（抽离自原始 Notebook，不含 SM）
│   │   └── vit.py                   # 独立 ViT_SM_Regressor（16×16 Patch + PixelShuffle，不含 SM）
│   ├── training/
│   │   └── trainer.py               # 掩码 MSE 训练循环、torchmetrics 验证与早停
│   ├── evaluation/
│   │   └── evaluator.py             # 整体指标评估与全图逐日空间 R² 评估（滑窗拼接 / 全幅直接推理）
│   ├── inference/
│   │   └── predictor.py             # 滑窗拼接 / 全幅直接推理、整段与指定日期 GeoTIFF 导出
│   ├── visualization/
│   │   └── plots.py                 # 训练曲线、逐日 R² 直方图与空间分布对比图
│   └── utils/
│       ├── seed.py                  # 随机种子固定与设备选择
│       └── checkpoint.py            # 最佳权重定位与 JSON 读写
├── tests/
│   └── test_core_modules.py         # 配置、填充、滑窗裁剪/拼接、Dataset 与四类模型单元测试
├── pyproject.toml
└── requirements.txt
```

## 环境安装

```bash
pip install -r requirements.txt
# 可选：可编辑模式安装（scripts/ 也已支持无需安装直接运行）
pip install -e .
```

## 快速开始

### 1. 模型训练

```bash
# 训练 GRU-ViT 模型
python scripts/train.py --config configs/default.yaml
# 如需调整滑窗步长（例如设为 32 无重叠滑窗）
python scripts/train.py --config configs/default.yaml --stride 32

# 训练严格 5×5 感受野 CNN 基准模型（sequence_length=1，纯协变量不含 SM，输出至 outputs/cnn_5x5/）
python scripts/train.py --config configs/cnn_5x5.yaml

# 训练独立像元级 GRU 基准模型（sequence_length=10，hidden_dim=64，纯协变量不含 SM，输出至 outputs/gru/）
python scripts/train.py --config configs/gru.yaml

# 训练独立 ViT 空间基准模型（t→t，patch_size=8，embed_dim=32，mlp_dim=256，纯协变量不含 SM，输出至 outputs/vit/）
python scripts/train.py --config configs/vit.yaml
```

训练完成后会自动产出至对应配置 `output.*` 目录（默认 `outputs/`，各基准模型分别独立存放在 `outputs/cnn_5x5/`、`outputs/gru/`、`outputs/vit/`）：
- `checkpoints/best_model.pth`：验证集最优权重
- `checkpoints/preprocessor.pkl`：训练集拟合的缺失值均值与输入/目标归一化器
- `checkpoints/resolved_config.json`：本次实验完整配置快照
- `evaluation/training_history.json` 与 `figures/training_history.png`

### 2. 模型评估（整体指标 + 逐日空间 R²）

```bash
python scripts/evaluate.py --config configs/default.yaml --splits val test --daily-r2
python scripts/evaluate.py --config configs/gru.yaml --splits val test --daily-r2
python scripts/evaluate.py --config configs/vit.yaml --splits val test --daily-r2
```

### 3. 预测与 GeoTIFF 导出

```bash
python scripts/predict.py --config configs/default.yaml --splits train val test --sample-val-day 50
python scripts/predict.py --config configs/gru.yaml --splits val test
python scripts/predict.py --config configs/vit.yaml --splits val test
python scripts/predict.py --dates 2023-05-15 2023-07-15 2023-09-15 2023-11-15
```

### 4. 全季节 ViT 注意力与 CNN vs. GRU-ViT 对比实验（Fig. 5 / Fig. S5）

#### 4.1 原始脚本：`scripts/run_attention_experiment.py`

基于 Patch10（32×32，9 km）对预留的最后 15% 时段（2022-12-14 至 2023-12-31，共 383 天，DJF 108 d / MAM 92 d / JJA 92 d / SON 91 d）做全季节聚合，不挑选单日，同时与严格 5×5 感受野的 CNN 基准对比。脚本会提取 12 层注意力 Rollout，计算季节精度，并缓存绘图数据（`_plot_cache.npz`）。

```bash
python scripts/run_attention_experiment.py              # 完整计算（需模型与数据）
python scripts/run_attention_experiment.py --use-cache  # 仅用缓存快速重绘
```

输出目录：`outputs/attention_experiment/`

| 图名 | 布局 | 子图内容 |
| :--- | :--- | :--- |
| `Fig5_attention_seasonal.png/.pdf` | 上排 1×4 + 下排 1×3 | (a) DJF Attention (108 d)；(b) JJA Attention (92 d)；(c) DJF Precipitation (108 d)；(d) JJA Precipitation (92 d)；(e) All-Year ΔMAE (383 d)；(f) Attention vs. Distance (383 d)；(g) Patch10 R & RMSE（双纵轴合并，383 d） |
| `FigS5_attention_supplementary.png/.pdf` | 上排 1×4 + 下排 1×2 | (a) MAM Attention (92 d)；(b) SON Attention (91 d)；(c) DJF ΔMAE (108 d)；(d) JJA ΔMAE (92 d)；(e) Layer-Wise Attention Distance (383 d)；(f) Daily Beyond-RF (≥72 km) Share（箱线图，383 d） |

同时输出以下表格文件：`SUPPLEMENTARY_TABLES.md`、`seasonal_metrics_last15.csv`、`seasonal_metrics_strict_test.csv`、`attention_distance_stats.csv`、`attention_distance_profile_by_bin.csv`、`per_layer_attention_distance.csv`、`attention_experiment_summary.json`。

#### 4.2 3×3 布局版本：`scripts/run_attention_experiment_3x3.py`

与原脚本使用同一套数据。它只读取 4.1 生成的缓存，重新排版绘图，不覆盖原图和原文件。三行的列位置和宽度严格对齐，所有色标都放在对应地图下方；原来的 R/RMSE 双纵轴图拆成两张独立图。

```bash
python scripts/run_attention_experiment_3x3.py   # 需先运行过 4.1（生成 _plot_cache.npz 与 summary json）
```

输出目录：`outputs/attention_experiment_3x3/`

| 图名 | 布局 | 子图内容 |
| :--- | :--- | :--- |
| `Fig5_attention_seasonal_3x3.png/.pdf` | 3×3 | 第 1 行（冬季）：(a) DJF Precipitation (108 d)，(b) DJF Attention (108 d)，(c) DJF ΔMAE (108 d)；第 2 行（夏季）：(d) JJA Precipitation (92 d)，(e) JJA Attention (92 d)，(f) JJA ΔMAE (92 d)；第 3 行（全年）：(g) Attention Distance Profile (383 d)，(h) Patch10 Daily R (383 d)，(i) Patch10 Daily RMSE (383 d) |
| `FigS5_attention_supplementary_2x3.png/.pdf` | 2×3 | 第 1 行：(a) MAM Attention (92 d)，(b) SON Attention (91 d)，(c) All-Year ΔMAE (383 d)；第 2 行：(d) MAM ΔMAE (92 d)，(e) SON ΔMAE (91 d)，(f) Layer-Wise Distance (383 d) |

> 注：3×3 版本中季节和全年 ΔMAE 的色标统一为 ±0.025 m³/m³；原版 Fig. 5 中全年 ΔMAE 的色标为 ±0.02。
