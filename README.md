# GRU-ViT-RL: Spatiotemporal Soil Moisture Modeling and Residual Learning Framework

[English](README.md) | [中文](README_CN.md)

A modular two-stage Python framework for daily 9-km soil moisture modeling over the Loess Plateau (2017–2023) without target soil moisture input leakage:

- **Stage 1 — Spatiotemporal Covariate Modeling & Attention Diagnostics**: Two-level sliding-window **GRU-ViT** (`ViT-GRU`) alongside matched pure-covariate baselines (**CNN-5×5**, standalone **GRU**, standalone **ViT**), full-domain overlapping-window GeoTIFF inference, daily spatial accuracy evaluation, and full-season Patch10 Attention Rollout analysis (**Fig. 3**).
- **Stage 2 — Coordinate-Free Residual Learning (`GRU-ViT-RL` / `SMAP-RL`) & Applicability Diagnostics**: Nested Bayesian hyperparameter optimization (RF + GB + XGBoost equal-weight ensemble) with leak-free 7-fold Leave-One-Station-Out (LOSO), 3-fold Leave-One-Year-Out (LOYO), forward temporal validation (`2021–2022 → 2023`), external 10-cm cross-network transfer (`MAQU` & `SONTE-China`), MSE energy decomposition ($\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{ubRMSE}^2$), and Loess Plateau feature-envelope extrapolation (MESS) + weighted Dissimilarity Index / Area of Applicability (`DI/AOA`) diagnostics.

---

## Key Design Principles

1. **Zero Target Leakage in Covariate Inputs (11 channels by default, `doy_sincos`)**:
   `[PET, NDVI, Landcover, DEM, Slope, Aspect, Precip, Longitude, Latitude, DOY_Sin, DOY_Cos]`
   (Setting `time_encoding_mode: "linear"` selects the 10-channel monotonic `TimeEncoding` baseline. `SMAP_SM_1723_9km.tif` is used strictly as the prediction target and enforced by hard validation checks in `src/gru_vit_sm/config.py`.)
2. **Unified Chronological Split in Repository Configs**:
   All Stage-1 YAML configs and `DataConfig` defaults use **`Train 70% / Val 15% / Test 15%`** (for 2,556 days: **1,789 / 383 / 384 days**).
   *Note:* Pre-existing trained checkpoints generated prior to the unified split update record their exact training split inside `checkpoints/resolved_config.json`; `scripts/run_attention_experiment.py` dynamically reads and reports whatever split is stored in the loaded checkpoint's `resolved_config.json` and emits a warning if it differs from `0.70 / 0.15 / 0.15`.
3. **Missing-Value Imputation & Padding-Safe Standardization**:
   - Upstream offline temporal gap-filling (e.g., 10-day trailing mean) may be applied before exporting the GeoTIFF stacks.
   - Inside this pipeline, `DataPreprocessor` handles any remaining covariate `NaN`/`Inf` values strictly using **training-set per-channel global means** (never touching validation/test data). Target SM `NaN`s are never imputed and are masked out in both loss computation and evaluation metrics.
   - `StandardScaler` is fitted and applied **exclusively on original unpadded pixels** `(orig_img_h, orig_img_w)`. Spatial padding to `(padded_h, padded_w)` is applied *after* standardization with `0.0` (the standardized neutral mean), preventing border padding zeros from skewing channel means or variances.
4. **Two-Level Spatial Sliding-Window Architecture (`ViT-GRU` and standalone `ViT`)**:
   - Original rasters `(130, 170)` are padded to `(144, 176)` and sliced into `32 × 32` sub-windows with `stride=16` (50% overlap; full-frame prediction averages overlapping windows and crops back to `(130, 170)`).
   - Inside `ViT-GRU`, each `32 × 32` window is partitioned into `4 × 4` patches (`8 × 8 = 64` patches), aggregated via CLS token through a 12-layer ViT encoder, modeled temporally by a 2-layer GRU, and decoded to `(1, 32, 32)`.

---

## Stage-1 Models & Training Hyperparameters

All four Stage-1 models share identical 11-channel pure-covariate inputs, `70% / 15% / 15%` chronological split, `MinMaxScaler` target scaling, cosine warmup learning-rate schedule (`warmup_epochs=3`, `min_lr=1e-6`), and gradient clipping (`1.0`).

| Model | Config | Spatial Mode & Size | Temporal Mapping (`seq_len` / `horizon`) | Architecture Hyperparameters | Trainable Params | Optimizer / Training Hyperparameters | Output Dir |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| **ViT-GRU** (default / Exp2) | `configs/default.yaml`, `configs/exp2_doy_reg.yaml` | `sliding_window` `32×32` (`stride=16`), padded `(144, 176)` | `[t-4..t] → t` (`5` / `0`) | `patch=4` (`8×8=64`), `dim=384`, `depth=12`, `heads=6`, `mlp=512`, `gru=256×2`, `dropout=0.2` | `13,470,176` | `lr=3e-4`, `bs=512`, `wd=0.05`, `epochs=50`, `patience=10`, `AMP=bf16` | `outputs/`, `outputs/exp2_doy_reg/` |
| **CNN-5×5** | `configs/cnn_5x5.yaml` | `full_frame` `(130, 170)` | `t → t` (`1` / `0`) | Strict `5×5` RF, channels `[64, 128, 256, 512]`, `replicate` padding, `dropout=0.1` | `246,337` | `lr=1e-3`, `bs=32`, `wd=0.01`, `epochs=100`, `patience=15`, `AMP=bf16` | `outputs/cnn_5x5/` |
| **GRU** (pixel-wise) | `configs/gru.yaml` | `full_frame` `(130, 170)` (independent pixels) | `[t-9..t] → t` (`10` / `0`) | `hidden=64`, `layers=2`, `dropout=0.2` | `39,809` | `lr=1e-3`, `bs=2` (`44,200` pixel seqs/batch), `wd=0.0`, `epochs=50`, `patience=10`, `AMP=off` | `outputs/gru/` |
| **ViT** (standalone) | `configs/vit.yaml` | `sliding_window` `32×32` (`stride=16`), padded `(144, 176)` | `t → t` (`1` / `0`) | `patch=8` (`4×4=16`), `dim=32`, `heads=4`, `depth=2`, `mlp=256`, `dropout=0.1`, 3× `PixelShuffle(2)` | `78,081` | `lr=1e-4`, `bs=32`, `wd=0.0`, `epochs=50`, `patience=10`, `AMP=bf16` | `outputs/vit/` |

> Setting `model.prediction_horizon: 1` switches any model from same-day simulation to 1-day-ahead forecasting.

---

## Project Structure

```text
GRU-ViT-RL/
├── README.md                                  # English documentation (this file)
├── README_CN.md                               # Chinese documentation
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── default.yaml                           # ViT-GRU default config (11 ch, doy_sincos, 70/15/15)
│   ├── exp2_doy_reg.yaml                      # ViT-GRU Exp2 config -> outputs/exp2_doy_reg/
│   ├── cnn_5x5.yaml                           # Strict 5×5 RF CNN baseline -> outputs/cnn_5x5/
│   ├── gru.yaml                               # Pixel-wise GRU baseline -> outputs/gru/
│   ├── vit.yaml                               # Standalone ViT baseline (sliding_window 32×32, patch=8)
│   └── demo_synthetic.yaml                    # Lightweight synthetic smoke-test config
├── data/                                      # Local datasets (gitignored; see Data Preparation)
├── scripts/
│   ├── train.py                               # Stage-1 training CLI
│   ├── evaluate.py                            # Stage-1 pooled + daily spatial R² evaluation CLI
│   ├── predict.py                             # Stage-1 full-split and specific-date GeoTIFF export
│   ├── generate_synthetic_demo.py             # Generates synthetic EPSG:3857 GeoTIFFs for smoke testing
│   ├── run_attention_experiment.py            # Full-season Patch10 Attention Rollout analysis (Fig. 3)
│   ├── run_attention_experiment_3x3.py        # 3×3 aligned layout re-renderer for Fig. 3 (reads cache)
│   └── stage2_rl/
│       ├── run_rl_benchmark.py                # Stage-2 nested Bayesian RL benchmark (LOSO/LOYO/Fwd/External)
│       ├── analyze_error_decomposition.py     # MSE = Bias² + ubRMSE² decomposition & sub-pixel variability
│       ├── analyze_plateau_extrapolation_aoa.py  # MESS feature-envelope & Meyer-Pebesma DI/AOA diagnostics
│       └── plot_loso_and_plateau_aoa_2x2.py   # 2×2 combined LOSO & Loess Plateau AOA figure
├── src/gru_vit_sm/
│   ├── config.py                              # Dataclass configs, padding calculator & leakage checks
│   ├── data/
│   │   ├── __init__.py                        # Lazy PEP 562 torch imports (torch-free preprocessing/IO)
│   │   ├── raster_io.py                       # GeoTIFF I/O, lon/lat grids, padding & window stitching
│   │   ├── preprocessing.py                   # Covariate stacking, imputation, split & padding-safe scaler
│   │   └── dataset.py                         # Sliding-window & full-frame PyTorch Datasets/Loaders
│   ├── models/
│   │   ├── factory.py                         # Unified build_model & weight loading
│   │   ├── vit_gru.py                         # ViT_GRU_Regressor (32×32 window, 4×4 patch)
│   │   ├── cnn.py                             # Strict 5×5 RF CNN_SM_Regressor
│   │   ├── gru.py                             # Pixel-wise GRU_SM_Regressor
│   │   └── vit.py                             # Standalone ViT_SM_Regressor (power-of-2 patch + PixelShuffle)
│   ├── training/trainer.py                    # Masked MSE loop, AMP, cosine warmup, early stopping
│   ├── evaluation/evaluator.py                # Pooled & daily spatial R² evaluation
│   ├── inference/predictor.py                 # Overlapping-window stitching & GeoTIFF export
│   ├── visualization/plots.py                 # Training curves, R² histograms & spatial comparisons
│   └── utils/                                 # Reproducibility seed, device & checkpoint helpers
└── tests/
    └── test_core_modules.py                   # Unit tests (config, scaler, torch-free imports, models)
```

---

## Data Preparation

Raw raster and station files are excluded from Git (`.gitignore`). Place datasets under `data/` using the schemas below (or run the synthetic demo generator if you do not have access to the raw rasters).

### Stage-1 Daily 9-km GeoTIFF Inputs (`data/`)

- **CRS & Grid**: `EPSG:3857` (WGS 84 / Pseudo-Mercator), `9000 m × 9000 m`, `130 rows × 170 cols` (`100.82°E–114.48°E`, `33.62°N–41.85°N`)
- **Period**: `2017-01-01` to `2023-12-31` (`2,556` daily bands, no skipped dates)

| Filename | Role | Bands | Data Type | Typical Source |
| :--- | :--- | ---: | :--- | :--- |
| `SMAP_SM_1723_9km.tif` | Target SM (`m³/m³`) | 2,556 | `float32` | SMAP 9-km surface soil moisture |
| `PET_1723_9km.tif` | Covariate (`mm/d`) | 2,556 | `float32/64` | Potential evapotranspiration |
| `NDVI_1723_9km.tif` | Covariate (clipped to `[-1, 1]`) | 2,556 | `float32` | MODIS / NOAA NDVI |
| `CHIRPS_Precip_1723_9km.tif` | Covariate (`mm/d`) | 2,556 | `float32` | CHIRPS daily precipitation |
| `DEM_Slope_Aspect_9km.tif` | Static covariates (`DEM`, `Slope`, `Aspect`) | 3 | `float32` | DEM & derived terrain attributes |
| `Landcover_2019_9km.tif` | Static covariate | 1 | `uint8` | CGLS-LC100 (2019 discrete classification) |
| `lon.tif`, `lat.tif` | Optional static lon/lat grids | 1 each | `float32` | WGS84 pixel centers (auto-computed if omitted) |

- **Optional Patch10 cross-validation file**: `data/sm280patch10.tif` (`32 × 32`, slice `[32:64, 96:128]`). When absent, `scripts/run_attention_experiment.py` automatically derives Patch10 bounds directly from `SMAP_SM_1723_9km.tif`.

### Stage-2 Residual Learning Inputs (`data/stage2_rl/` or custom CLI paths)

- `--local-data` (default `data/stage2_rl/local_station_pairs.xlsx`): local 7-station monthly paired table containing columns `日期`, `站点`, `土地覆盖类型`, `经度`, `纬度`, `stationSM`, `SMAP`, `CNN`, `GRU`, `VIT`, `GRU-VIT`, `ndvi`, `pet`, `precip`.
- `--external-data` (default `data/stage2_rl/matched_10cm_all_models.csv`): external 10-cm cross-network table (`MAQU` & `SONTE-China`) containing `network`, `station`, `pixel_id`, `year_month`, `date_time`, `soil_moisture`, `SMAP`, `CNN`, `GRU`, `ViT`, `GRU-ViT`, `ndvi`, `pet`, `precip`.
- `--monthly-dir` (default `data/stage2_rl/monthly/`): 84-band monthly stacks (`2017-01` to `2023-12`) named `GRU_VIT_monthly_mean.tif`, `NDVI_1723_monthly.tif`, `PET_1723_monthly.tif`, `CHIRPS_Precip_1723_monthly.tif`.
- `--mask-tif` (default `data/stage2_rl/loess_plateau_mask_monthly.tif`): clipped Loess Plateau GeoTIFF mask defining valid 9-km grid cells.

---

## Installation

```bash
pip install -r requirements.txt
# Optional editable install (scripts also run directly without installation)
pip install -e .
```

> `gru_vit_sm.data.raster_io` and `gru_vit_sm.data.preprocessing` use lazy dataset imports and can be imported even without PyTorch installed.

---

## Quickstart

### 0. Synthetic Smoke Test (No Raw Rasters Required)

```bash
python scripts/generate_synthetic_demo.py
python scripts/train.py --config configs/demo_synthetic.yaml
python scripts/evaluate.py --config configs/demo_synthetic.yaml --splits val test --daily-r2
python scripts/predict.py --config configs/demo_synthetic.yaml --splits val test
```

### 1. Stage-1 Training, Evaluation & Prediction

```bash
# Train models
python scripts/train.py --config configs/default.yaml       # or configs/exp2_doy_reg.yaml
python scripts/train.py --config configs/cnn_5x5.yaml
python scripts/train.py --config configs/gru.yaml
python scripts/train.py --config configs/vit.yaml

# Evaluate pooled metrics & daily spatial R²
python scripts/evaluate.py --config configs/exp2_doy_reg.yaml --splits val test --daily-r2
python scripts/evaluate.py --config configs/cnn_5x5.yaml --splits val test --daily-r2
python scripts/evaluate.py --config configs/gru.yaml --splits val test --daily-r2
python scripts/evaluate.py --config configs/vit.yaml --splits val test --daily-r2

# Export GeoTIFF predictions
python scripts/predict.py --config configs/exp2_doy_reg.yaml --splits train val test --sample-val-day 50
python scripts/predict.py --config configs/cnn_5x5.yaml --splits val test --skip-specific-dates
python scripts/predict.py --config configs/gru.yaml --splits val test
python scripts/predict.py --config configs/vit.yaml --splits val test
```

### 2. Full-Season Patch10 Attention Rollout Analysis (**Fig. 3**)

**Prerequisites**: `scripts/run_attention_experiment.py` requires the trained checkpoint and prediction GeoTIFFs generated in Step 1 (`outputs/exp2_doy_reg/checkpoints/{resolved_config.json, preprocessor.pkl, best_model.pth}`, `outputs/exp2_doy_reg/predictions/Prediction_{Validation,Test}_SM.tif`, and `outputs/cnn_5x5/predictions/Prediction_{Validation,Test}_SM.tif`). Paths are configurable via `--exp-dir`, `--cnn-dir`, and optional `--patch10-tif`.

```bash
# Full computation (writes outputs/attention_experiment/Fig3_attention_seasonal.{png,pdf},
# attention_diagnostic_panels.{png,pdf}, ATTENTION_QUANTITATIVE_TABLES.md, CSVs, JSON, and _plot_cache.npz)
python scripts/run_attention_experiment.py

# Fast re-render from cached arrays
python scripts/run_attention_experiment.py --use-cache

# 3×3 aligned layout variant (reads cache only; writes to outputs/attention_experiment_3x3/)
python scripts/run_attention_experiment_3x3.py
```

### 3. Stage-2 Residual Learning, Error Decomposition & AOA/DI Diagnostics

All Stage-2 scripts accept explicit CLI path flags (use `--help` to view all options):

```bash
# Nested Bayesian CV (7-fold LOSO, 3-fold LOYO, 2021-2022 -> 2023 forward, external 10-cm transfer)
python scripts/stage2_rl/run_rl_benchmark.py --output-dir outputs/stage2_rl/benchmark

# MSE = Bias² + ubRMSE² error decomposition & SONTE-China sub-pixel variability
python scripts/stage2_rl/analyze_error_decomposition.py \
  --rl-dir outputs/stage2_rl/benchmark \
  --output-dir outputs/stage2_rl/representativeness

# Loess Plateau MESS extrapolation & weighted DI/AOA spatial diagnostics
python scripts/stage2_rl/analyze_plateau_extrapolation_aoa.py \
  --rl-dir outputs/stage2_rl/benchmark \
  --output-dir outputs/stage2_rl/representativeness

# Render publication 2×2 combined figure (Fig_loso_and_plateau_aoa_2x2.{png,svg,pdf})
python scripts/stage2_rl/plot_loso_and_plateau_aoa_2x2.py \
  --rep-dir outputs/stage2_rl/representativeness
```

---

## Unit Tests

```bash
python -m unittest -v tests/test_core_modules.py
```
