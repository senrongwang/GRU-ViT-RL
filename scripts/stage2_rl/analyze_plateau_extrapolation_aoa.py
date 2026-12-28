# -*- coding: utf-8 -*-
"""
Loess Plateau feature-envelope extrapolation (MESS) and Area of Applicability (DI / AOA) diagnostics.

Evaluated over the 9-km Loess Plateau mask:
  1. Feature-envelope extrapolation (MESS concept; Elith et al., 2010):
     - Computes pixel-month fractions outside the 7-station training envelope for
       [GRU-ViT SM, NDVI, PET, Precip] over 2021-2023 (36 months) and 2017-2023 (84 months);
     - Classifies each pixel into dominant extrapolation risk types.
  2. Standard AOA & Dissimilarity Index DI (Meyer & Pebesma, 2021, Methods Ecol. Evol.):
     - Rebuilds the full 7-station RF / GB / XGB ensemble from `bayesian_hyperparameters_log.csv`
       and computes normalized permutation importance weights;
     - Calibrates AOA threshold `DI_thr` via 7-fold LOSO out-of-station DI and Tukey upper fence;
     - Computes Loess Plateau spatial DI/AOA maps and correlates station DI with |Bias| across
       NMSEPL (7), MAQU (12), and SONTE-China (10) stations.
  3. Exports summary CSVs, diagnostic GeoTIFFs, and `plateau_extrapolation_aoa.(png|svg)`.
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer
from scipy.spatial.distance import cdist, pdist
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_DATA = PROJECT_ROOT / "data" / "stage2_rl" / "local_station_pairs.xlsx"
DEFAULT_RL_DIR = PROJECT_ROOT / "outputs" / "stage2_rl" / "benchmark"
DEFAULT_EXTERNAL_DATA = PROJECT_ROOT / "data" / "stage2_rl" / "matched_10cm_all_models.csv"
DEFAULT_MASK_TIF = PROJECT_ROOT / "data" / "stage2_rl" / "loess_plateau_mask_monthly.tif"
DEFAULT_MONTHLY_DIR = PROJECT_ROOT / "data" / "stage2_rl" / "monthly"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "stage2_rl" / "representativeness"

RANDOM_STATE = 42
FEATURE_COLS_LOCAL = ["GRU-VIT", "ndvi", "pet", "precip"]
FEATURE_COLS_EXT = ["GRU-ViT", "ndvi", "pet", "precip"]
FEATURE_LABELS = ["GRU-ViT SM", "NDVI", "PET", "Precip"]

STATION_SHORT = {
    "神木站六道沟": "Shenmu",
    "米脂站远志山": "Mizhi",
    "延安庙沟": "Yan'an",
    "安塞站方塌沟": "Ansai-FTG",
    "安塞站纸坊沟": "Ansai-ZFG",
    "固原站火岔湾": "Guyuan",
    "长武": "Changwu*",
}

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 16,
    "axes.titlesize": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "axes.edgecolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "axes.linewidth": 1.2,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def extract_official_feature_weights(df_loc: pd.DataFrame, hp_log_csv: Path, out_dir: Path):
    """Rebuild the full 7-station RF/GB/XGB ensemble from hyperparameter logs and compute permutation weights."""
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "AOA feature weighting requires `xgboost`. "
            "Please install dependencies via: pip install -r requirements.txt"
        ) from exc

    hp = pd.read_csv(hp_log_csv)
    sub = hp[(hp["scheme"] == "Full7Stations_ForExternal10cm") & (hp["model"] == "GRU-ViT-RL")].copy()
    assert len(sub) == 3, f"Expected 3 Full7Stations hyperparameter rows, found {len(sub)}"

    X = df_loc[FEATURE_COLS_LOCAL].to_numpy(dtype=float)
    y = (df_loc["stationSM"] - df_loc["GRU-VIT"]).to_numpy(dtype=float)

    weights_dict = {}
    models = {}
    for _, row in sub.iterrows():
        algo = row["algorithm"]
        if algo == "RF":
            max_feat = None if pd.isna(row["param_max_features"]) else row["param_max_features"]
            model = RandomForestRegressor(
                n_estimators=int(row["param_n_estimators"]),
                max_depth=int(row["param_max_depth"]),
                min_samples_split=int(row["param_min_samples_split"]),
                min_samples_leaf=int(row["param_min_samples_leaf"]),
                max_features=max_feat,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
        elif algo == "GB":
            max_feat = None if pd.isna(row["param_max_features"]) else row["param_max_features"]
            model = GradientBoostingRegressor(
                n_estimators=int(row["param_n_estimators"]),
                learning_rate=float(row["param_learning_rate"]),
                max_depth=int(row["param_max_depth"]),
                min_samples_split=int(row["param_min_samples_split"]),
                min_samples_leaf=int(row["param_min_samples_leaf"]),
                subsample=float(row["param_subsample"]),
                max_features=max_feat,
                random_state=RANDOM_STATE,
            )
        elif algo == "XGB":
            model = XGBRegressor(
                n_estimators=int(row["param_n_estimators"]),
                learning_rate=float(row["param_learning_rate"]),
                max_depth=int(row["param_max_depth"]),
                min_child_weight=int(row["param_min_child_weight"]),
                gamma=float(row["param_gamma"]),
                subsample=float(row["param_subsample"]),
                colsample_bytree=float(row["param_colsample_bytree"]),
                reg_alpha=float(row["param_reg_alpha"]),
                reg_lambda=float(row["param_reg_lambda"]),
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=0,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algo}")

        model.fit(X, y)
        models[algo] = model
        imp = np.asarray(model.feature_importances_, dtype=float)
        imp = imp / np.sum(imp) if np.sum(imp) > 0 else imp
        weights_dict[algo] = imp

    class _EnsemblePredictor:
        def fit(self, X_in, y_in):
            del X_in, y_in
            return self

        def predict(self, X_in):
            return (models["RF"].predict(X_in) + models["GB"].predict(X_in) + models["XGB"].predict(X_in)) / 3.0

    perm = permutation_importance(
        _EnsemblePredictor(), X, y, scoring="neg_root_mean_squared_error", n_repeats=50, random_state=RANDOM_STATE
    )
    perm_raw = np.maximum(perm.importances_mean, 0.0)
    perm_weights = perm_raw / np.sum(perm_raw)

    df_w = pd.DataFrame({
        "Feature": FEATURE_LABELS,
        "RF_Internal_Imp": weights_dict["RF"],
        "GB_Internal_Imp": weights_dict["GB"],
        "XGB_Internal_Imp": weights_dict["XGB"],
        "Ensemble_Perm_Imp_Raw": perm.importances_mean,
        "Ensemble_Perm_Imp_SD": perm.importances_std,
        "AOA_Weight_Normalized": perm_weights,
    })
    df_w.to_csv(out_dir / "part2_aoa_feature_weights.csv", index=False, encoding="utf-8-sig")
    print("\n[AOA Weights] Full 7-station ensemble permutation importance (50 repeats):")
    print(df_w[["Feature", "RF_Internal_Imp", "GB_Internal_Imp", "XGB_Internal_Imp", "AOA_Weight_Normalized"]].round(4).to_string(index=False))
    return perm_weights, df_w


def calibrate_aoa_loso(X_train: np.ndarray, station_groups: np.ndarray, weights: np.ndarray):
    """Calibrate AOA threshold DI_thr from 7-fold LOSO out-of-station distances (Meyer & Pebesma, 2021)."""
    mu = np.mean(X_train, axis=0)
    sd = np.std(X_train, axis=0, ddof=0)
    Xw = ((X_train - mu) / sd) * weights

    d_bar = float(np.mean(pdist(Xw, metric="euclidean")))

    n = len(X_train)
    di_loso = np.empty(n, dtype=float)
    for i in range(n):
        other_mask = station_groups != station_groups[i]
        dists = cdist(Xw[i : i + 1], Xw[other_mask], metric="euclidean")[0]
        di_loso[i] = float(np.min(dists)) / d_bar

    q25, q50, q75 = np.percentile(di_loso, [25, 50, 75])
    iqr = float(q75 - q25)
    upper_fence = float(q75 + 1.5 * iqr)
    non_outliers = di_loso[di_loso <= upper_fence]
    di_thr = float(np.max(non_outliers)) if len(non_outliers) > 0 else upper_fence

    dmat = cdist(Xw, Xw, metric="euclidean")
    np.fill_diagonal(dmat, np.inf)
    di_loo = np.min(dmat, axis=1) / d_bar

    calib = {
        "mu": mu,
        "sd": sd,
        "weights": weights,
        "Xw_train": Xw,
        "d_bar": d_bar,
        "di_loso": di_loso,
        "di_loo": di_loo,
        "q25": float(q25),
        "q50": float(q50),
        "q75": float(q75),
        "iqr": iqr,
        "upper_fence": upper_fence,
        "di_thr": di_thr,
        "n_loso_outliers": int(np.sum(di_loso > upper_fence)),
    }
    print("\n[AOA Threshold Calibration (Meyer & Pebesma, 2021, 7-fold LOSO)]:")
    print(f"  d_bar = {d_bar:.4f}, Q25={q25:.4f}, Median={q50:.4f}, Q75={q75:.4f}, IQR={iqr:.4f}")
    print(
        f"  Tukey Upper Fence (Q75+1.5*IQR) = {upper_fence:.4f} -> "
        f"DI_thr (max non-outlier) = {di_thr:.4f} (LOSO outliers={calib['n_loso_outliers']}/{n})"
    )
    return calib


def compute_di_batch(X: np.ndarray, calib: dict, chunk_size: int = 50000) -> np.ndarray:
    """Compute weighted nearest-neighbor dissimilarity index DI in chunks."""
    Xw_tr = calib["Xw_train"]
    mu, sd, w, d_bar = calib["mu"], calib["sd"], calib["weights"], calib["d_bar"]
    n = len(X)
    di = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        Xc = ((X[start:end] - mu) / sd) * w
        dists = cdist(Xc, Xw_tr, metric="euclidean")
        di[start:end] = (np.min(dists, axis=1) / d_bar).astype(np.float32)
    return di


def load_plateau_rasters(mask_tif: Path, monthly_dir: Path):
    with rasterio.open(mask_tif) as src:
        clip_b1 = src.read(1)
        lp_mask = np.isfinite(clip_b1)
        if src.nodata is not None and not np.isnan(src.nodata):
            lp_mask &= clip_b1 != src.nodata
        lp_mask &= clip_b1 > -900
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        bounds = src.bounds
        H, W = src.height, src.width

    rasters = {}
    for name, fname in [
        ("GRU-ViT SM", "GRU_VIT_monthly_mean.tif"),
        ("NDVI", "NDVI_1723_monthly.tif"),
        ("PET", "PET_1723_monthly.tif"),
        ("Precip", "CHIRPS_Precip_1723_monthly.tif"),
    ]:
        with rasterio.open(monthly_dir / fname) as src:
            arr = src.read().astype(np.float32)
            if src.nodata is not None and not np.isnan(src.nodata):
                arr[arr == src.nodata] = np.nan
            arr[arr < -900] = np.nan
            rasters[name] = arr

    pet_arr = rasters["PET"]
    pet_nan_in_lp_all = int(np.isnan(pet_arr[:, lp_mask]).sum())
    pet_nan_in_lp_2123 = int(np.isnan(pet_arr[48:, lp_mask]).sum())
    for b in range(pet_arr.shape[0]):
        band = pet_arr[b]
        nan_m = np.isnan(band)
        if np.any(nan_m):
            band[nan_m] = float(np.nanmean(band))
            pet_arr[b] = band
    rasters["PET"] = pet_arr

    print(f"\n[Loess Plateau Mask] shape={H}x{W}, CRS={crs}, valid_pixels={int(lp_mask.sum())} ({lp_mask.mean()*100:.2f}%)")
    print(
        f"  PET gap-fill inside mask: 2021-2023={pet_nan_in_lp_2123} "
        f"({100*pet_nan_in_lp_2123/(36*lp_mask.sum()):.2f}%), "
        f"2017-2023={pet_nan_in_lp_all} ({100*pet_nan_in_lp_all/(84*lp_mask.sum()):.2f}%)"
    )
    return rasters, lp_mask, profile, transform, crs, bounds


def analyze_period(
    period_label: str,
    band_slice: slice,
    rasters: dict,
    lp_mask: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    calib: dict,
):
    n_months = len(range(*band_slice.indices(84)))
    n_px = int(lp_mask.sum())
    H, W = lp_mask.shape

    cols = []
    for name in FEATURE_LABELS:
        sub = rasters[name][band_slice][:, lp_mask]
        cols.append(sub.reshape(-1))
    X_all = np.column_stack(cols)
    assert np.all(np.isfinite(X_all)), f"{period_label} contains NaN!"

    below = X_all < lo[None, :]
    above = X_all > hi[None, :]
    out_feat = below | above
    out_any = np.any(out_feat, axis=1)

    dry_any = below[:, 0] | below[:, 1]
    wet_any = above[:, 0] | above[:, 1] | above[:, 3]
    pet_only = (below[:, 2] | above[:, 2]) & (~dry_any) & (~wet_any)

    di_flat = compute_di_batch(X_all, calib)
    outside_aoa = di_flat > calib["di_thr"]

    summary_rows = []
    for idx, fname in enumerate(FEATURE_LABELS):
        summary_rows.append({
            "Period": period_label,
            "N_Months": n_months,
            "N_Plateau_Pixels": n_px,
            "N_PixelMonths": len(X_all),
            "Metric": f"Feature_{fname}",
            "Train_Min": float(lo[idx]),
            "Train_Max": float(hi[idx]),
            "Below_Min_Pct": 100.0 * float(np.mean(below[:, idx])),
            "Above_Max_Pct": 100.0 * float(np.mean(above[:, idx])),
            "Total_Outside_Pct": 100.0 * float(np.mean(out_feat[:, idx])),
        })
    summary_rows.append({
        "Period": period_label,
        "N_Months": n_months,
        "N_Plateau_Pixels": n_px,
        "N_PixelMonths": len(X_all),
        "Metric": "ANY_4Features_Outside_Envelope",
        "Train_Min": np.nan,
        "Train_Max": np.nan,
        "Below_Min_Pct": 100.0 * float(np.mean(dry_any & (~wet_any))),
        "Above_Max_Pct": 100.0 * float(np.mean(wet_any & (~dry_any))),
        "Total_Outside_Pct": 100.0 * float(np.mean(out_any)),
    })
    summary_rows.append({
        "Period": period_label,
        "N_Months": n_months,
        "N_Plateau_Pixels": n_px,
        "N_PixelMonths": len(X_all),
        "Metric": f"Outside_AOA (DI > {calib['di_thr']:.4f})",
        "Train_Min": 0.0,
        "Train_Max": calib["di_thr"],
        "Below_Min_Pct": np.nan,
        "Above_Max_Pct": 100.0 * float(np.mean(outside_aoa)),
        "Total_Outside_Pct": 100.0 * float(np.mean(outside_aoa)),
    })

    out_any_2d = np.full((H, W), np.nan, dtype=np.float32)
    dry_freq_2d = np.full((H, W), np.nan, dtype=np.float32)
    wet_freq_2d = np.full((H, W), np.nan, dtype=np.float32)
    di_mean_2d = np.full((H, W), np.nan, dtype=np.float32)
    di_p90_2d = np.full((H, W), np.nan, dtype=np.float32)
    aoa_out_freq_2d = np.full((H, W), np.nan, dtype=np.float32)
    zone_class_2d = np.full((H, W), np.nan, dtype=np.float32)

    out_any_m = out_any.reshape(n_months, n_px)
    dry_m = dry_any.reshape(n_months, n_px)
    wet_m = wet_any.reshape(n_months, n_px)
    pet_only_m = pet_only.reshape(n_months, n_px)
    di_m = di_flat.reshape(n_months, n_px)
    aoa_out_m = outside_aoa.reshape(n_months, n_px)

    f_any = 100.0 * out_any_m.mean(axis=0)
    f_dry = 100.0 * dry_m.mean(axis=0)
    f_wet = 100.0 * wet_m.mean(axis=0)
    f_pet = 100.0 * pet_only_m.mean(axis=0)
    f_aoa_out = 100.0 * aoa_out_m.mean(axis=0)

    out_any_2d[lp_mask] = f_any
    dry_freq_2d[lp_mask] = f_dry
    wet_freq_2d[lp_mask] = f_wet
    di_mean_2d[lp_mask] = di_m.mean(axis=0)
    di_p90_2d[lp_mask] = np.percentile(di_m, 90, axis=0)
    aoa_out_freq_2d[lp_mask] = f_aoa_out

    cls = np.zeros(n_px, dtype=np.float32)
    risk = f_any >= 10.0
    cls[risk & (f_dry > f_wet) & (f_dry >= f_pet)] = 1.0
    cls[risk & (f_wet >= f_dry) & (f_wet >= f_pet)] = 2.0
    cls[risk & (cls == 0.0)] = 3.0
    zone_class_2d[lp_mask] = cls

    zone_stats = {
        "Period": period_label,
        "Within_Envelope_Pixels_Pct": 100.0 * float(np.mean(cls == 0)),
        "Dry_End_Risk_Pixels_Pct": 100.0 * float(np.mean(cls == 1)),
        "Wet_End_Risk_Pixels_Pct": 100.0 * float(np.mean(cls == 2)),
        "PET_Mixed_Risk_Pixels_Pct": 100.0 * float(np.mean(cls == 3)),
        "AOA_Always_Inside_Pixels_Pct": 100.0 * float(np.mean(f_aoa_out == 0.0)),
        "AOA_MeanDI_Inside_Pixels_Pct": 100.0 * float(np.mean(di_m.mean(axis=0) <= calib["di_thr"])),
        "AOA_MeanDI_Outside_Pixels_Pct": 100.0 * float(np.mean(di_m.mean(axis=0) > calib["di_thr"])),
        "Plateau_Mean_DI": float(di_flat.mean()),
        "Plateau_Median_DI": float(np.median(di_flat)),
        "Plateau_P90_DI": float(np.percentile(di_flat, 90)),
    }

    spatial = {
        "out_any_freq": out_any_2d,
        "dry_freq": dry_freq_2d,
        "wet_freq": wet_freq_2d,
        "di_mean": di_mean_2d,
        "di_p90": di_p90_2d,
        "aoa_out_freq": aoa_out_freq_2d,
        "zone_class": zone_class_2d,
        "X_sample": X_all,
    }
    return summary_rows, zone_stats, spatial


def analyze_station_di_vs_bias(
    df_loc: pd.DataFrame,
    lo: np.ndarray,
    hi: np.ndarray,
    calib: dict,
    loso_by_st_csv: Path,
    ext_by_st_csv: Path,
    ext_matched_csv: Path,
    full_pet_tif: Path,
    out_dir: Path,
):
    df_loso = pd.read_csv(loso_by_st_csv)
    loso_gv = df_loso[(df_loso["scheme"] == "LOSO_7fold") & (df_loso["model"] == "GRU-ViT-RL")].set_index("station")

    df_loc = df_loc.copy()
    df_loc["DI_LOSO"] = calib["di_loso"]

    rows = []
    for st, g in df_loc.groupby("站点"):
        others = df_loc[df_loc["站点"] != st][FEATURE_COLS_LOCAL].to_numpy(dtype=float)
        o_lo, o_hi = others.min(axis=0), others.max(axis=0)
        Xs = g[FEATURE_COLS_LOCAL].to_numpy(dtype=float)
        out_env_loso = np.any((Xs < o_lo[None, :]) | (Xs > o_hi[None, :]), axis=1)

        met = loso_gv.loc[st]
        rows.append({
            "Group": "Local_NMSEPL_LOSO",
            "Network": "NMSEPL",
            "Station": STATION_SHORT[st],
            "Station_Raw": st,
            "N_Months": len(g),
            "Mean_GRU_ViT_SM": float(g["GRU-VIT"].mean()),
            "Mean_Obs_SM": float(g["stationSM"].mean()),
            "Mean_DI": float(g["DI_LOSO"].mean()),
            "Max_DI": float(g["DI_LOSO"].max()),
            "Outside_AOA_Pct": 100.0 * float((g["DI_LOSO"] > calib["di_thr"]).mean()),
            "Outside_Envelope_Pct": 100.0 * float(out_env_loso.mean()),
            "GRU_ViT_RL_R": float(met["R"]),
            "GRU_ViT_RL_RMSE": float(met["RMSE"]),
            "GRU_ViT_RL_ubRMSE": float(met["ubRMSE"]),
            "GRU_ViT_RL_Bias": float(met["Bias"]),
            "GRU_ViT_RL_AbsBias": float(abs(met["Bias"])),
        })

    df_ext = pd.read_csv(ext_matched_csv)
    nan_pet = df_ext["pet"].isna()
    if nan_pet.any():
        time_index = pd.date_range(start="2017-01-01", end="2023-12-31", freq="MS")
        ym_to_mean = {}
        with rasterio.open(full_pet_tif) as src:
            for i, dt in enumerate(time_index):
                arr = src.read(i + 1).astype(float)
                arr[arr < -900] = np.nan
                ym_to_mean[dt.strftime("%Y-%m")] = float(np.nanmean(arr))
        df_ext.loc[nan_pet, "pet"] = df_ext.loc[nan_pet, "year_month"].map(ym_to_mean)

    X_ext = df_ext[FEATURE_COLS_EXT].to_numpy(dtype=float)
    df_ext["DI_Ext"] = compute_di_batch(X_ext, calib)
    df_ext["Out_Env"] = np.any((X_ext < lo[None, :]) | (X_ext > hi[None, :]), axis=1)

    ext_met = pd.read_csv(ext_by_st_csv)
    ext_gv = ext_met[ext_met["model"] == "GRU-ViT-RL"].set_index(["network", "station"])

    for (net, st), g in df_ext.groupby(["network", "station"]):
        met = ext_gv.loc[(net, st)]
        rows.append({
            "Group": f"External_{net}",
            "Network": net,
            "Station": st,
            "Station_Raw": st,
            "N_Months": len(g),
            "Mean_GRU_ViT_SM": float(g["GRU-ViT"].mean()),
            "Mean_Obs_SM": float(g["soil_moisture"].mean()),
            "Mean_DI": float(g["DI_Ext"].mean()),
            "Max_DI": float(g["DI_Ext"].max()),
            "Outside_AOA_Pct": 100.0 * float((g["DI_Ext"] > calib["di_thr"]).mean()),
            "Outside_Envelope_Pct": 100.0 * float(g["Out_Env"].mean()),
            "GRU_ViT_RL_R": float(met["R"]),
            "GRU_ViT_RL_RMSE": float(met["RMSE"]),
            "GRU_ViT_RL_ubRMSE": float(met["ubRMSE"]),
            "GRU_ViT_RL_Bias": float(met["Bias"]),
            "GRU_ViT_RL_AbsBias": float(abs(met["Bias"])),
        })

    df_st_di = pd.DataFrame(rows)
    df_st_di.to_csv(out_dir / "part2_stations_di_vs_bias.csv", index=False, encoding="utf-8-sig")

    rho_bias, p_bias = spearmanr(df_st_di["Mean_DI"], df_st_di["GRU_ViT_RL_AbsBias"])
    r_bias, pr_bias = pearsonr(df_st_di["Mean_DI"], df_st_di["GRU_ViT_RL_AbsBias"])
    rho_ub, p_ub = spearmanr(df_st_di["Mean_DI"], df_st_di["GRU_ViT_RL_ubRMSE"])

    print("\n[DI vs |Bias| Analysis]")
    print(df_st_di.groupby("Network")[["Mean_DI", "Outside_AOA_Pct", "Outside_Envelope_Pct", "GRU_ViT_RL_AbsBias", "GRU_ViT_RL_ubRMSE"]].mean().round(4).to_string())
    print("\n  Local 7-station LOSO DI:")
    print(df_st_di[df_st_di["Network"] == "NMSEPL"][["Station", "Mean_DI", "Outside_AOA_Pct", "Outside_Envelope_Pct", "GRU_ViT_RL_Bias", "GRU_ViT_RL_ubRMSE"]].round(4).to_string(index=False))
    print(f"\n  All 29 stations: Spearman(DI, |Bias|) = {rho_bias:.4f} (p={p_bias:.3e}), Pearson = {r_bias:.4f} (p={pr_bias:.3e})")
    print(f"  All 29 stations: Spearman(DI, ubRMSE) = {rho_ub:.4f} (p={p_ub:.3e})")
    return df_st_di, df_ext, (rho_bias, p_bias, r_bias, pr_bias)


def save_spatial_geotiffs(spatial_2123: dict, profile: dict, out_dir: Path):
    out_prof = profile.copy()
    out_prof.update(count=1, dtype="float32", nodata=np.nan, compress="lzw")
    for key, fname in [
        ("di_mean", "plateau_2021_2023_mean_DI.tif"),
        ("aoa_out_freq", "plateau_2021_2023_outside_AOA_freq_pct.tif"),
        ("out_any_freq", "plateau_2021_2023_outside_envelope_freq_pct.tif"),
        ("zone_class", "plateau_2021_2023_extrapolation_zone_class.tif"),
    ]:
        with rasterio.open(out_dir / fname, "w", **out_prof) as dst:
            dst.write(spatial_2123[key].astype(np.float32), 1)


def set_lonlat_ticks(ax, crs, bounds):
    to_merc = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    lons = [102, 105, 108, 111, 114]
    lats = [34, 36, 38, 40]
    xs, xlabels = [], []
    for lon in lons:
        x, _ = to_merc.transform(lon, 37.0)
        if bounds.left <= x <= bounds.right:
            xs.append(x)
            xlabels.append(f"{lon}°E")
    ys, ylabels = [], []
    for lat in lats:
        _, y = to_merc.transform(108.0, lat)
        if bounds.bottom <= y <= bounds.top:
            ys.append(y)
            ylabels.append(f"{lat}°N")
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels)
    ax.set_yticks(ys)
    ax.set_yticklabels(ylabels)


def plot_plateau_extrapolation_aoa(
    spatial_2123: dict,
    zone_2123: dict,
    in_aoa_pct: float,
    df_loc: pd.DataFrame,
    calib: dict,
    crs,
    bounds,
    out_dir: Path,
):
    to_merc = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

    valid_rc = np.argwhere(np.isfinite(spatial_2123["di_mean"]))
    rmin, cmin = valid_rc.min(axis=0)
    rmax, cmax = valid_rc.max(axis=0)
    pad = 5
    H, W = spatial_2123["di_mean"].shape
    dx = (bounds.right - bounds.left) / W
    dy = (bounds.top - bounds.bottom) / H
    xlim = (bounds.left + max(cmin - pad, 0) * dx, bounds.left + min(cmax + pad + 1, W) * dx)
    ylim = (bounds.top - min(rmax + pad + 1, H) * dy, bounds.top - max(rmin - pad, 0) * dy)

    st_xy = {}
    for st, g in df_loc.groupby("站点"):
        x, y = to_merc.transform(g["经度"].iloc[0], g["纬度"].iloc[0])
        st_xy[st] = (x, y)

    fig_w = 7.0
    left_frac, right_frac = 0.145, 0.960
    ax_w_in = fig_w * (right_frac - left_frac)
    aspect_hw = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    ax_h_in = ax_w_in * aspect_hw

    bottom_bar_in = 0.62
    cbar_h_in = 0.21
    gap_cbar_ax2_in = 0.38
    y_ax2_in = bottom_bar_in + cbar_h_in + gap_cbar_ax2_in
    gap_mid_in = 1.24
    y_ax1_in = y_ax2_in + ax_h_in + gap_mid_in
    top_margin_in = 0.38
    fig_h = y_ax1_in + ax_h_in + top_margin_in

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax1 = fig.add_axes([left_frac, y_ax1_in / fig_h, right_frac - left_frac, ax_h_in / fig_h])
    ax2 = fig.add_axes([left_frac, y_ax2_in / fig_h, right_frac - left_frac, ax_h_in / fig_h])

    cmap_zone = ListedColormap(["#DCEEFB", "#E67E22", "#1B4F72", "#9B59B6"])
    norm_zone = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_zone.N)

    ax1.imshow(spatial_2123["zone_class"], extent=extent, origin="upper", cmap=cmap_zone, norm=norm_zone, interpolation="nearest")
    ax1.set_xlim(xlim)
    ax1.set_ylim(ylim)
    set_lonlat_ticks(ax1, crs, bounds)
    ax1.tick_params(axis="both", labelsize=16, colors="#000000")

    for st, (sx, sy) in st_xy.items():
        if st == "长武":
            ax1.scatter(sx, sy, s=160, marker="*", c="#D62728", edgecolors="white", linewidths=0.8, zorder=6)
        else:
            ax1.scatter(sx, sy, s=62, marker="o", c="#111111", edgecolors="white", linewidths=0.8, zorder=5)

    ax1.set_title("(a) Feature-Envelope Extrapolation", fontsize=16, fontweight="bold", color="#000000", pad=8)
    ax1.grid(linestyle=":", alpha=0.35)

    legend_handles_a = [
        Patch(facecolor="#DCEEFB", edgecolor="#555555", linewidth=0.7, label=f"Within Range ({zone_2123['Within_Envelope_Pixels_Pct']:.1f}%)"),
        Patch(facecolor="#9B59B6", edgecolor="#555555", linewidth=0.7, label=f"PET / Mixed ({zone_2123['PET_Mixed_Risk_Pixels_Pct']:.1f}%)"),
        Patch(facecolor="#E67E22", edgecolor="#555555", linewidth=0.7, label=f"Drier Zone ({zone_2123['Dry_End_Risk_Pixels_Pct']:.1f}%)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#111111", markersize=7.5, label="Other 6 Sites"),
        Patch(facecolor="#1B4F72", edgecolor="#555555", linewidth=0.7, label=f"Wetter Zone ({zone_2123['Wet_End_Risk_Pixels_Pct']:.1f}%)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#D62728", markersize=10.5, label="Changwu Site"),
    ]
    ax1.legend(
        handles=legend_handles_a, loc="upper center", bbox_to_anchor=(0.49, -0.076),
        frameon=False, ncol=3, fontsize=11.5, columnspacing=0.80, handlelength=1.1, handletextpad=0.35, labelspacing=0.22,
    )

    di_map = spatial_2123["di_mean"]
    vmax_di = 0.75
    im = ax2.imshow(di_map, extent=extent, origin="upper", cmap="YlOrRd", vmin=0.0, vmax=vmax_di, interpolation="nearest")

    for st, (sx, sy) in st_xy.items():
        if st == "长武":
            ax2.scatter(sx, sy, s=160, marker="*", c="#00E5FF", edgecolors="#111111", linewidths=0.8, zorder=6)
        else:
            ax2.scatter(sx, sy, s=62, marker="o", c="#FFFFFF", edgecolors="#111111", linewidths=0.9, zorder=5)

    ax2.set_xlim(xlim)
    ax2.set_ylim(ylim)
    set_lonlat_ticks(ax2, crs, bounds)
    ax2.tick_params(axis="both", labelsize=16, colors="#000000")
    ax2.grid(linestyle=":", alpha=0.35)
    ax2.set_title(f"(b) Weighted DI & AOA (thr = {calib['di_thr']:.2f})", fontsize=16, fontweight="bold", color="#000000", pad=8)

    ax2.text(
        0.02, 0.96,
        f"In AOA: {in_aoa_pct:.1f}%\nMean DI≤thr: {zone_2123['AOA_MeanDI_Inside_Pixels_Pct']:.1f}%",
        transform=ax2.transAxes, ha="left", va="top", fontsize=13, color="#000000",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#888888", alpha=0.92),
    )

    cax = fig.add_axes([left_frac, bottom_bar_in / fig_h, right_frac - left_frac, cbar_h_in / fig_h])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max", ticks=[0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    cbar.set_label("Mean Weighted DI", fontsize=16, color="#000000", labelpad=4)
    cbar.ax.tick_params(labelsize=16, colors="#000000")
    cbar.ax.axvline(calib["di_thr"], color="#000000", linestyle="--", linewidth=1.8)

    for ext in ["png", "svg"]:
        fig.savefig(out_dir / f"plateau_extrapolation_aoa.{ext}", dpi=300)
    plt.close(fig)
    print(f"\n  Saved Loess Plateau AOA figure: {out_dir / 'plateau_extrapolation_aoa.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Loess Plateau MESS feature-envelope extrapolation and DI/AOA spatial diagnostics."
    )
    parser.add_argument("--local-data", type=str, default=str(DEFAULT_LOCAL_DATA))
    parser.add_argument("--rl-dir", type=str, default=str(DEFAULT_RL_DIR), help="Output directory of run_rl_benchmark.py.")
    parser.add_argument("--external-data", type=str, default=str(DEFAULT_EXTERNAL_DATA))
    parser.add_argument("--mask-tif", type=str, default=str(DEFAULT_MASK_TIF), help="Clipped Loess Plateau mask GeoTIFF.")
    parser.add_argument(
        "--monthly-dir",
        type=str,
        default=str(DEFAULT_MONTHLY_DIR),
        help="Directory holding GRU_VIT_monthly_mean.tif, NDVI_1723_monthly.tif, PET_1723_monthly.tif, CHIRPS_Precip_1723_monthly.tif.",
    )
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUT_DIR))
    return parser.parse_args()


def _validate_inputs(local_xlsx: Path, rl_dir: Path, ext_csv: Path, mask_tif: Path, monthly_dir: Path) -> None:
    required = [
        local_xlsx,
        rl_dir / "bayesian_hyperparameters_log.csv",
        rl_dir / "local_loso_by_station.csv",
        rl_dir / "external_10cm_by_station.csv",
        ext_csv,
        mask_tif,
        monthly_dir / "GRU_VIT_monthly_mean.tif",
        monthly_dir / "NDVI_1723_monthly.tif",
        monthly_dir / "PET_1723_monthly.tif",
        monthly_dir / "CHIRPS_Precip_1723_monthly.tif",
    ]
    missing = [p for p in required if not p.is_file()]
    if missing:
        lines = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing required input file(s):\n  - {lines}\n"
            "Run `python scripts/stage2_rl/run_rl_benchmark.py` first and supply valid monthly raster paths."
        )


def main() -> None:
    args = parse_args()
    local_xlsx = _resolve_path(args.local_data)
    rl_dir = _resolve_path(args.rl_dir)
    ext_csv = _resolve_path(args.external_data)
    mask_tif = _resolve_path(args.mask_tif)
    monthly_dir = _resolve_path(args.monthly_dir)
    out_dir = _resolve_path(args.output_dir)

    _validate_inputs(local_xlsx, rl_dir, ext_csv, mask_tif, monthly_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 76)
    print("Loess Plateau MESS Extrapolation & Standard DI/AOA Spatial Diagnostics")
    print("=" * 76)

    df_loc = pd.read_excel(local_xlsx)
    df_loc["站点"] = df_loc["站点"].astype(str).str.strip()
    X_train = df_loc[FEATURE_COLS_LOCAL].to_numpy(dtype=float)
    groups = df_loc["站点"].to_numpy()
    lo = X_train.min(axis=0)
    hi = X_train.max(axis=0)

    weights, _ = extract_official_feature_weights(df_loc, rl_dir / "bayesian_hyperparameters_log.csv", out_dir)
    calib = calibrate_aoa_loso(X_train, groups, weights)
    rasters, lp_mask, profile, _transform, crs, bounds = load_plateau_rasters(mask_tif, monthly_dir)

    sum_2123, zone_2123, spatial_2123 = analyze_period("2021-2023 (36m)", slice(48, 84), rasters, lp_mask, lo, hi, calib)
    sum_1723, zone_1723, _ = analyze_period("2017-2023 (84m)", slice(0, 84), rasters, lp_mask, lo, hi, calib)

    df_env = pd.DataFrame(sum_2123 + sum_1723)
    df_env.to_csv(out_dir / "part2_plateau_envelope_aoa_summary.csv", index=False, encoding="utf-8-sig")

    df_zone = pd.DataFrame([zone_2123, zone_1723])
    df_zone.to_csv(out_dir / "part2_plateau_spatial_zone_summary.csv", index=False, encoding="utf-8-sig")

    print("\n[Loess Plateau MESS & AOA Summary]:")
    print(df_env[["Period", "Metric", "Below_Min_Pct", "Above_Max_Pct", "Total_Outside_Pct"]].round(2).to_string(index=False))

    print("\n[Spatial Dominant Zone Shares (% of valid pixels)]:")
    print(df_zone.round(2).to_string(index=False))

    save_spatial_geotiffs(spatial_2123, profile, out_dir)
    analyze_station_di_vs_bias(
        df_loc=df_loc,
        lo=lo,
        hi=hi,
        calib=calib,
        loso_by_st_csv=rl_dir / "local_loso_by_station.csv",
        ext_by_st_csv=rl_dir / "external_10cm_by_station.csv",
        ext_matched_csv=ext_csv,
        full_pet_tif=monthly_dir / "PET_1723_monthly.tif",
        out_dir=out_dir,
    )

    aoa_row_2123 = df_env[
        (df_env["Period"] == "2021-2023 (36m)") & (df_env["Metric"].astype(str).str.startswith("Outside_AOA"))
    ].iloc[0]
    in_aoa_pct = 100.0 - float(aoa_row_2123["Total_Outside_Pct"])
    plot_plateau_extrapolation_aoa(spatial_2123, zone_2123, in_aoa_pct, df_loc, calib, crs, bounds, out_dir)
    print(f"\nAOA & extrapolation diagnostics complete. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
