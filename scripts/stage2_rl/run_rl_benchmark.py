# -*- coding: utf-8 -*-
"""
Stage-2 Residual Learning (RL) leak-free benchmark pipeline with nested Bayesian tuning.

Covers three evaluation protocols using unified coordinate-free 4 features
[base_SM, ndvi, pet, precip]:
  1. Nested Bayesian hyperparameter optimization per outer fold (RF + GB + XGB
     equal-weight ensemble) with full hyperparameter log export;
  2. Local 7-station (216 station-months) strict spatiotemporal validation:
     - 7-fold Leave-One-Station-Out (LOSO; inner 6-fold group CV by station),
     - 3-fold Leave-One-Year-Out (LOYO; inner 4-fold half-year block CV),
     - Forward temporal split (2021-2022 train -> 2023 test; inner 4-fold half-year block CV),
     reporting both pooled and per-station Mean +/- SD (R, RMSE, ubRMSE, MAE, Bias);
  3. External 10-cm cross-network transfer on MAQU (12 stations) & SONTE-China (10 stations):
     - Trained on all 7 local stations with inner 7-fold LOSO Bayesian tuning,
     - Evaluating SMAP / CNN / GRU / ViT / GRU-ViT and their `-RL` counterparts.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import pearsonr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import LeaveOneGroupOut

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_DATA = PROJECT_ROOT / "data" / "stage2_rl" / "local_station_pairs.xlsx"
DEFAULT_EXTERNAL_DATA = PROJECT_ROOT / "data" / "stage2_rl" / "matched_10cm_all_models.csv"
DEFAULT_PET_TIF = PROJECT_ROOT / "data" / "stage2_rl" / "monthly" / "PET_1723_monthly.tif"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "stage2_rl" / "benchmark"

SCORING = "neg_root_mean_squared_error"

# Unified model name -> (local column name, external column name)
MODEL_COL_MAP: Dict[str, Tuple[str, str]] = {
    "SMAP": ("SMAP", "SMAP"),
    "CNN": ("CNN", "CNN"),
    "GRU": ("GRU", "GRU"),
    "ViT": ("VIT", "ViT"),
    "GRU-ViT": ("GRU-VIT", "GRU-ViT"),
}
ENV_FEATURES: List[str] = ["ndvi", "pet", "precip"]


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _import_stage2_opt_deps():
    try:
        from skopt import BayesSearchCV
        from skopt.space import Categorical, Integer, Real
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "Stage-2 RL benchmark requires `xgboost` and `scikit-optimize`. "
            "Please install dependencies via: pip install -r requirements.txt"
        ) from exc
    return BayesSearchCV, Categorical, Integer, Real, XGBRegressor


def build_search_spaces() -> Dict[str, dict]:
    """Shared Bayesian search spaces across all 5 base models."""
    _, Categorical, Integer, Real, _ = _import_stage2_opt_deps()
    return {
        "RF": {
            "n_estimators": Integer(50, 400),
            "max_depth": Integer(2, 20),
            "min_samples_split": Integer(2, 20),
            "min_samples_leaf": Integer(2, 15),
            "max_features": Categorical(["sqrt", "log2", None]),
        },
        "GB": {
            "n_estimators": Integer(30, 400),
            "learning_rate": Real(0.005, 0.2, prior="log-uniform"),
            "max_depth": Integer(2, 8),
            "min_samples_split": Integer(2, 20),
            "min_samples_leaf": Integer(2, 15),
            "subsample": Real(0.6, 1.0),
            "max_features": Categorical(["sqrt", "log2", None]),
        },
        "XGB": {
            "n_estimators": Integer(30, 400),
            "learning_rate": Real(0.005, 0.2, prior="log-uniform"),
            "max_depth": Integer(2, 8),
            "min_child_weight": Integer(2, 15),
            "gamma": Real(0.0, 0.5),
            "subsample": Real(0.5, 1.0),
            "colsample_bytree": Real(0.5, 1.0),
            "reg_alpha": Real(0.0, 1.0),
            "reg_lambda": Real(0.1, 2.0),
        },
    }


def calc_metrics(obs: np.ndarray, sim: np.ndarray) -> Dict[str, float]:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    n = len(obs)
    if n < 3:
        return {"R": np.nan, "RMSE": np.nan, "ubRMSE": np.nan, "MAE": np.nan, "Bias": np.nan, "Count": int(n)}
    r = float(pearsonr(obs, sim)[0]) if (np.std(obs) > 1e-12 and np.std(sim) > 1e-12) else np.nan
    rmse = float(np.sqrt(mean_squared_error(obs, sim)))
    mae = float(mean_absolute_error(obs, sim))
    bias = float(np.mean(sim - obs))
    ubrmse = float(np.sqrt(max(rmse**2 - bias**2, 0.0)))
    return {"R": r, "RMSE": rmse, "ubRMSE": ubrmse, "MAE": mae, "Bias": bias, "Count": int(n)}


def summarize_local_eval(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str = "stationSM",
    station_col: str = "站点",
):
    pooled = calc_metrics(df[target_col].to_numpy(), df[pred_col].to_numpy())
    st_rows = []
    for st, grp in df.groupby(station_col):
        met = calc_metrics(grp[target_col].to_numpy(), grp[pred_col].to_numpy())
        st_rows.append({"station": st, **met})
    st_df = pd.DataFrame(st_rows)
    summary = {
        "Pooled_R": pooled["R"],
        "Pooled_RMSE": pooled["RMSE"],
        "Pooled_ubRMSE": pooled["ubRMSE"],
        "Pooled_MAE": pooled["MAE"],
        "Pooled_Bias": pooled["Bias"],
        "Pooled_N": pooled["Count"],
        "StMean_R": float(st_df["R"].mean()),
        "StSD_R": float(st_df["R"].std()),
        "StMean_RMSE": float(st_df["RMSE"].mean()),
        "StSD_RMSE": float(st_df["RMSE"].std()),
        "StMean_ubRMSE": float(st_df["ubRMSE"].mean()),
        "StSD_ubRMSE": float(st_df["ubRMSE"].std()),
        "StMean_MAE": float(st_df["MAE"].mean()),
        "StMean_Bias": float(st_df["Bias"].mean()),
        "N_Stations": int(len(st_df)),
    }
    return summary, st_df


def build_base_estimator(algo: str, seed: int):
    if algo == "RF":
        return RandomForestRegressor(random_state=seed, n_jobs=1)
    if algo == "GB":
        return GradientBoostingRegressor(random_state=seed)
    if algo == "XGB":
        _, _, _, _, XGBRegressor = _import_stage2_opt_deps()
        return XGBRegressor(random_state=seed, n_jobs=1, verbosity=0)
    raise ValueError(f"Unknown algorithm: {algo}")


def fit_nested_bayes_ensemble(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    inner_groups: np.ndarray,
    meta_tag: dict,
    search_spaces: Dict[str, dict],
    n_iter: int,
    n_points: int,
    n_jobs: int,
    seed: int,
):
    """Run grouped nested Bayesian tuning inside the training fold for RF, GB, and XGB."""
    BayesSearchCV, _, _, _, _ = _import_stage2_opt_deps()
    logo_inner = LeaveOneGroupOut()
    inner_splits = list(logo_inner.split(X_tr, y_tr, groups=inner_groups))

    fitted_models = {}
    hp_logs = []

    for algo in ["RF", "GB", "XGB"]:
        estimator = build_base_estimator(algo, seed=seed)
        search = BayesSearchCV(
            estimator=estimator,
            search_spaces=search_spaces[algo],
            n_iter=n_iter,
            n_points=n_points,
            cv=inner_splits,
            scoring=SCORING,
            n_jobs=n_jobs,
            random_state=seed,
            refit=True,
        )
        search.fit(X_tr, y_tr)
        fitted_models[algo] = search.best_estimator_

        log_entry = {
            **meta_tag,
            "algorithm": algo,
            "inner_cv_folds": len(inner_splits),
            "inner_best_rmse": float(-search.best_score_),
        }
        for k, v in dict(search.best_params_).items():
            log_entry[f"param_{k}"] = v
        hp_logs.append(log_entry)

    return fitted_models, hp_logs


def predict_ensemble(models: dict, X: np.ndarray):
    X = np.asarray(X, dtype=float)
    n = len(X)
    valid = np.all(np.isfinite(X), axis=1)
    p_rf = np.full(n, np.nan, dtype=float)
    p_gb = np.full(n, np.nan, dtype=float)
    p_xgb = np.full(n, np.nan, dtype=float)
    if np.any(valid):
        Xv = X[valid]
        p_rf[valid] = models["RF"].predict(Xv)
        p_gb[valid] = models["GB"].predict(Xv)
        p_xgb[valid] = models["XGB"].predict(Xv)
    p_ens = (p_rf + p_gb + p_xgb) / 3.0
    return p_ens, p_rf, p_gb, p_xgb


def fill_external_pet_band_mean(df_ext: pd.DataFrame, pet_tif_path: Path) -> pd.DataFrame:
    """Fill missing PET values in the external table using the monthly full-grid PET spatial mean."""
    df_out = df_ext.copy()
    nan_mask = df_out["pet"].isna()
    df_out["pet_imputed"] = nan_mask.astype(int)
    n_nan = int(nan_mask.sum())
    if n_nan == 0:
        return df_out

    time_index = pd.date_range(start="2017-01-01", end="2023-12-31", freq="MS")
    ym_to_mean = {}
    with rasterio.open(pet_tif_path) as src:
        for i, dt in enumerate(time_index):
            arr = src.read(i + 1).astype(float)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            arr[arr < -900] = np.nan
            ym_to_mean[dt.strftime("%Y-%m")] = float(np.nanmean(arr))

    df_out.loc[nan_mask, "pet"] = df_out.loc[nan_mask, "year_month"].map(ym_to_mean)
    print(
        f"Filled missing external PET with monthly raster means: {n_nan} rows "
        f"(remaining NaN={int(df_out['pet'].isna().sum())})",
        flush=True,
    )
    return df_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage-2 coordinate-free Residual Learning (RL) nested Bayesian CV benchmark."
    )
    parser.add_argument(
        "--local-data",
        type=str,
        default=str(DEFAULT_LOCAL_DATA),
        help="Path to local 7-station monthly paired Excel file.",
    )
    parser.add_argument(
        "--external-data",
        type=str,
        default=str(DEFAULT_EXTERNAL_DATA),
        help="Path to external 10-cm cross-network matched CSV file (MAQU & SONTE-China).",
    )
    parser.add_argument(
        "--pet-tif",
        type=str,
        default=str(DEFAULT_PET_TIF),
        help="Path to monthly PET GeoTIFF (2017-2023, 84 bands) for gap-filling missing external PET.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUT_DIR),
        help="Directory to write benchmark metrics, predictions, and hyperparameter logs.",
    )
    parser.add_argument("--n-iter", type=int, default=20, help="Bayesian optimization iterations per fold/algorithm.")
    parser.add_argument("--n-points", type=int, default=4, help="Parallel Bayesian candidate points per step.")
    parser.add_argument("--n-jobs", type=int, default=4, help="Parallel worker processes for BayesSearchCV.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def _validate_inputs(local_path: Path, external_path: Path, pet_tif_path: Path) -> None:
    missing = [p for p in (local_path, external_path, pet_tif_path) if not p.is_file()]
    if missing:
        lines = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing required Stage-2 RL input file(s):\n  - {lines}\n"
            "Please supply valid paths via --local-data, --external-data, and --pet-tif "
            "(see README.md for the expected data schema)."
        )


def main() -> None:
    args = parse_args()
    local_data_path = _resolve_path(args.local_data)
    external_data_path = _resolve_path(args.external_data)
    pet_tif_path = _resolve_path(args.pet_tif)
    out_dir = _resolve_path(args.output_dir)

    _validate_inputs(local_data_path, external_data_path, pet_tif_path)
    search_spaces = build_search_spaces()
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    print("=" * 80)
    print("Stage-2 Residual Learning (RL) Leak-Free Benchmark Pipeline")
    print("=" * 80)

    # 1. Load local 7-station data
    df_loc = pd.read_excel(local_data_path)
    df_loc["站点"] = df_loc["站点"].astype(str).str.strip()
    df_loc["土地覆盖类型"] = df_loc["土地覆盖类型"].astype(str).str.strip()
    df_loc["日期"] = pd.to_datetime(df_loc["日期"])
    df_loc["年份"] = df_loc["日期"].dt.year
    df_loc["半年块"] = df_loc["年份"] * 2 + (df_loc["日期"].dt.month > 6).astype(int)
    print(
        f"Loaded local data: {df_loc.shape}, stations={df_loc['站点'].nunique()}, "
        f"years={sorted(df_loc['年份'].unique().tolist())}"
    )

    # 2. Load external 10-cm cross-network data and impute missing PET from monthly raster mean
    df_ext = pd.read_csv(external_data_path)
    df_ext = fill_external_pet_band_mean(df_ext, pet_tif_path)
    print(
        f"Loaded external 10-cm data: {df_ext.shape}, "
        f"networks={df_ext.groupby('network')['station'].nunique().to_dict()}",
        flush=True,
    )

    local_summary_rows = []
    loso_station_rows = []
    loyo_year_rows = []
    hp_all_logs = []

    oof_store = df_loc[["日期", "年份", "站点", "土地覆盖类型", "stationSM", "ndvi", "pet", "precip"]].copy()
    ext_pred_store = df_ext[
        ["network", "station", "pixel_id", "year_month", "date_time", "soil_moisture", "ndvi", "pet", "pet_imputed", "precip"]
    ].copy()

    # A. Base models (without RL)
    print("\n[Stage 1/4] Evaluating base models (no RL) on all 216 local samples and 2023 subset...")
    for model_name, (loc_col, ext_col) in MODEL_COL_MAP.items():
        oof_store[model_name] = df_loc[loc_col].to_numpy()
        ext_pred_store[model_name] = df_ext[ext_col].to_numpy()

        s_all, st_all = summarize_local_eval(df_loc, loc_col)
        local_summary_rows.append({"scheme": "No_RL_All216", "model": model_name, **s_all})
        for _, r in st_all.iterrows():
            loso_station_rows.append({"scheme": "No_RL_All216", "model": model_name, **r.to_dict()})

        df_2023 = df_loc[df_loc["年份"] == 2023]
        s_23, _ = summarize_local_eval(df_2023, loc_col)
        local_summary_rows.append({"scheme": "No_RL_2023Only", "model": model_name, **s_23})

    # B. Nested Bayesian CV protocols (LOSO / LOYO / Forward-2023 / Full-7 -> External)
    print("\n[Stage 2/4] Running 7-fold LOSO, 3-fold LOYO, and 2021-2022 -> 2023 nested Bayesian CV...")
    logo = LeaveOneGroupOut()

    for model_name, (loc_col, ext_col) in MODEL_COL_MAP.items():
        rl_name = f"{model_name}-RL"
        feat_cols = [loc_col] + ENV_FEATURES
        X_all = df_loc[feat_cols].to_numpy(dtype=float)
        base_all = df_loc[loc_col].to_numpy(dtype=float)
        y_res_all = (df_loc["stationSM"] - df_loc[loc_col]).to_numpy(dtype=float)
        stations_all = df_loc["站点"].to_numpy()
        years_all = df_loc["年份"].to_numpy()
        half_years_all = df_loc["半年块"].to_numpy()

        print(f"\n  >>> Model: {rl_name} (features: {feat_cols})")

        # B1. 7-fold Leave-One-Station-Out (LOSO)
        oof_loso_raw = np.zeros(len(df_loc), dtype=float)
        for tr_idx, te_idx in logo.split(X_all, y_res_all, groups=stations_all):
            te_station = stations_all[te_idx[0]]
            models, logs = fit_nested_bayes_ensemble(
                X_all[tr_idx],
                y_res_all[tr_idx],
                inner_groups=stations_all[tr_idx],
                meta_tag={"scheme": "LOSO_7fold", "model": rl_name, "outer_fold": f"leave_{te_station}"},
                search_spaces=search_spaces,
                n_iter=args.n_iter,
                n_points=args.n_points,
                n_jobs=args.n_jobs,
                seed=args.seed,
            )
            hp_all_logs.extend(logs)
            pred_res, _, _, _ = predict_ensemble(models, X_all[te_idx])
            oof_loso_raw[te_idx] = base_all[te_idx] + pred_res

        n_neg_loso = int(np.sum(oof_loso_raw < 0))
        oof_loso = np.clip(oof_loso_raw, 0.0, 1.0)
        oof_store[f"{rl_name}_LOSO"] = oof_loso

        tmp_df = df_loc.copy()
        tmp_df["pred"] = oof_loso
        s_loso, st_loso = summarize_local_eval(tmp_df, "pred")
        local_summary_rows.append({"scheme": "LOSO_7fold", "model": rl_name, **s_loso})
        for _, r in st_loso.iterrows():
            loso_station_rows.append({"scheme": "LOSO_7fold", "model": rl_name, **r.to_dict()})
        print(
            f"      [LOSO 7-fold] Pooled R={s_loso['Pooled_R']:.4f}, RMSE={s_loso['Pooled_RMSE']:.4f}, "
            f"ubRMSE={s_loso['Pooled_ubRMSE']:.4f} | StMean R={s_loso['StMean_R']:.4f}, "
            f"ubRMSE={s_loso['StMean_ubRMSE']:.4f} (clipped_at_0={n_neg_loso})"
        )

        # B2. 3-fold Leave-One-Year-Out (LOYO)
        oof_loyo_raw = np.zeros(len(df_loc), dtype=float)
        for tr_idx, te_idx in logo.split(X_all, y_res_all, groups=years_all):
            te_year = int(years_all[te_idx[0]])
            models, logs = fit_nested_bayes_ensemble(
                X_all[tr_idx],
                y_res_all[tr_idx],
                inner_groups=half_years_all[tr_idx],
                meta_tag={"scheme": "LOYO_3fold", "model": rl_name, "outer_fold": f"leave_{te_year}"},
                search_spaces=search_spaces,
                n_iter=args.n_iter,
                n_points=args.n_points,
                n_jobs=args.n_jobs,
                seed=args.seed,
            )
            hp_all_logs.extend(logs)
            pred_res, _, _, _ = predict_ensemble(models, X_all[te_idx])
            oof_loyo_raw[te_idx] = base_all[te_idx] + pred_res

            yr_met = calc_metrics(df_loc.iloc[te_idx]["stationSM"].to_numpy(), np.clip(oof_loyo_raw[te_idx], 0.0, 1.0))
            loyo_year_rows.append({"scheme": "LOYO_3fold", "model": rl_name, "year": te_year, **yr_met})

        n_neg_loyo = int(np.sum(oof_loyo_raw < 0))
        oof_loyo = np.clip(oof_loyo_raw, 0.0, 1.0)
        oof_store[f"{rl_name}_LOYO"] = oof_loyo

        tmp_df = df_loc.copy()
        tmp_df["pred"] = oof_loyo
        s_loyo, _ = summarize_local_eval(tmp_df, "pred")
        local_summary_rows.append({"scheme": "LOYO_3fold", "model": rl_name, **s_loyo})
        print(
            f"      [LOYO 3-fold] Pooled R={s_loyo['Pooled_R']:.4f}, RMSE={s_loyo['Pooled_RMSE']:.4f}, "
            f"ubRMSE={s_loyo['Pooled_ubRMSE']:.4f} | StMean R={s_loyo['StMean_R']:.4f}, "
            f"ubRMSE={s_loyo['StMean_ubRMSE']:.4f} (clipped_at_0={n_neg_loyo})"
        )

        # B3. Strict forward temporal split (2021-2022 train -> 2023 test)
        tr_mask = years_all < 2023
        te_mask = years_all == 2023
        models_fwd, logs_fwd = fit_nested_bayes_ensemble(
            X_all[tr_mask],
            y_res_all[tr_mask],
            inner_groups=half_years_all[tr_mask],
            meta_tag={"scheme": "Temporal_Forward_2023", "model": rl_name, "outer_fold": "test_2023"},
            search_spaces=search_spaces,
            n_iter=args.n_iter,
            n_points=args.n_points,
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        hp_all_logs.extend(logs_fwd)
        pred_res_23, _, _, _ = predict_ensemble(models_fwd, X_all[te_mask])
        pred_23 = np.clip(base_all[te_mask] + pred_res_23, 0.0, 1.0)

        oof_fwd_col = np.full(len(df_loc), np.nan)
        oof_fwd_col[te_mask] = pred_23
        oof_store[f"{rl_name}_Fwd2023"] = oof_fwd_col

        tmp_23 = df_loc[te_mask].copy()
        tmp_23["pred"] = pred_23
        s_fwd, _ = summarize_local_eval(tmp_23, "pred")
        local_summary_rows.append({"scheme": "Temporal_Forward_2023", "model": rl_name, **s_fwd})

        tmp_23_seen = tmp_23[tmp_23["站点"] != "长武"]
        s_fwd_seen, _ = summarize_local_eval(tmp_23_seen, "pred")
        local_summary_rows.append({"scheme": "Temporal_Forward_2023_SeenStations", "model": rl_name, **s_fwd_seen})
        print(
            f"      [Forward 2023] Pooled R={s_fwd['Pooled_R']:.4f}, RMSE={s_fwd['Pooled_RMSE']:.4f}, "
            f"ubRMSE={s_fwd['Pooled_ubRMSE']:.4f} | (excl. unseen Changwu: R={s_fwd_seen['Pooled_R']:.4f}, "
            f"RMSE={s_fwd_seen['Pooled_RMSE']:.4f})"
        )

        # C. Full 7-station fit (inner 7-fold LOSO tuning) -> external 10-cm cross-network transfer
        models_full, logs_full = fit_nested_bayes_ensemble(
            X_all,
            y_res_all,
            inner_groups=stations_all,
            meta_tag={"scheme": "Full7Stations_ForExternal10cm", "model": rl_name, "outer_fold": "all_7_stations"},
            search_spaces=search_spaces,
            n_iter=args.n_iter,
            n_points=args.n_points,
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        hp_all_logs.extend(logs_full)

        X_ext = df_ext[[ext_col] + ENV_FEATURES].to_numpy(dtype=float)
        base_ext = df_ext[ext_col].to_numpy(dtype=float)
        res_ext, _, _, _ = predict_ensemble(models_full, X_ext)
        pred_ext_raw = base_ext + res_ext
        n_neg_ext = int(np.sum(pred_ext_raw < 0))
        pred_ext = np.clip(pred_ext_raw, 0.0, 1.0)
        ext_pred_store[rl_name] = pred_ext
        ext_pred_store[f"{rl_name}_raw_unclipped"] = pred_ext_raw
        print(f"      [Full 7 -> External 10 cm] done (clipped_at_0={n_neg_ext}/{len(pred_ext)})")

    df_23_seen = df_loc[(df_loc["年份"] == 2023) & (df_loc["站点"] != "长武")]
    for model_name, (loc_col, _) in MODEL_COL_MAP.items():
        s_23s, _ = summarize_local_eval(df_23_seen, loc_col)
        local_summary_rows.append({"scheme": "No_RL_2023Only_SeenStations", "model": model_name, **s_23s})

    # D. External MAQU & SONTE-China (10 cm) summary
    print("\n[Stage 3/4] Summarizing external MAQU (12 stations) & SONTE-China (10 stations) metrics...")
    all_eval_models = list(MODEL_COL_MAP.keys()) + [f"{m}-RL" for m in MODEL_COL_MAP.keys()]

    ext_st_rows = []
    for (net, st, pid), grp in ext_pred_store.groupby(["network", "station", "pixel_id"]):
        for m in all_eval_models:
            met = calc_metrics(grp["soil_moisture"].to_numpy(), grp[m].to_numpy())
            ext_st_rows.append({"network": net, "station": st, "pixel_id": pid, "model": m, **met})
    df_ext_st = pd.DataFrame(ext_st_rows)

    ext_sum_rows = []
    for net in ["MAQU", "SONTE-China"]:
        sub_st = df_ext_st[df_ext_st["network"] == net]
        sub_raw = ext_pred_store[ext_pred_store["network"] == net]
        agg_dict = {"soil_moisture": "mean", **{m: "mean" for m in all_eval_models}}
        sub_pix = sub_raw.groupby(["pixel_id", "year_month"], as_index=False).agg(agg_dict)

        for m in all_eval_models:
            sm = sub_st[sub_st["model"] == m]
            ext_sum_rows.append(
                {
                    "network": net,
                    "model": m,
                    "aggregation": "per_station_mean",
                    "n_units": int(sm["station"].nunique()),
                    "R": float(sm["R"].mean()),
                    "R_std": float(sm["R"].std()),
                    "RMSE": float(sm["RMSE"].mean()),
                    "ubRMSE": float(sm["ubRMSE"].mean()),
                    "MAE": float(sm["MAE"].mean()),
                    "Bias": float(sm["Bias"].mean()),
                }
            )
            ext_sum_rows.append(
                {
                    "network": net,
                    "model": m,
                    "aggregation": "per_station_median",
                    "n_units": int(sm["station"].nunique()),
                    "R": float(sm["R"].median()),
                    "R_std": np.nan,
                    "RMSE": float(sm["RMSE"].median()),
                    "ubRMSE": float(sm["ubRMSE"].median()),
                    "MAE": float(sm["MAE"].median()),
                    "Bias": float(sm["Bias"].median()),
                }
            )
            pix_met = calc_metrics(sub_pix["soil_moisture"].to_numpy(), sub_pix[m].to_numpy())
            ext_sum_rows.append(
                {
                    "network": net,
                    "model": m,
                    "aggregation": "pixel_aggregated_pooled",
                    "n_units": int(sub_pix["pixel_id"].nunique()),
                    "R": pix_met["R"],
                    "R_std": np.nan,
                    "RMSE": pix_met["RMSE"],
                    "ubRMSE": pix_met["ubRMSE"],
                    "MAE": pix_met["MAE"],
                    "Bias": pix_met["Bias"],
                }
            )
            pool_met = calc_metrics(sub_raw["soil_moisture"].to_numpy(), sub_raw[m].to_numpy())
            ext_sum_rows.append(
                {
                    "network": net,
                    "model": m,
                    "aggregation": "all_station_months_pooled",
                    "n_units": int(pool_met["Count"]),
                    "R": pool_met["R"],
                    "R_std": np.nan,
                    "RMSE": pool_met["RMSE"],
                    "ubRMSE": pool_met["ubRMSE"],
                    "MAE": pool_met["MAE"],
                    "Bias": pool_met["Bias"],
                }
            )
    df_ext_sum = pd.DataFrame(ext_sum_rows)

    # E. Export tables
    print("\n[Stage 4/4] Saving CSV outputs...")
    df_loc_sum = pd.DataFrame(local_summary_rows)
    df_loso_st = pd.DataFrame(loso_station_rows)
    df_loyo_yr = pd.DataFrame(loyo_year_rows)
    df_hp = pd.DataFrame(hp_all_logs)

    df_loc_sum.to_csv(out_dir / "local_summary_metrics.csv", index=False, encoding="utf-8-sig")
    df_loso_st.to_csv(out_dir / "local_loso_by_station.csv", index=False, encoding="utf-8-sig")
    df_loyo_yr.to_csv(out_dir / "local_loyo_by_year.csv", index=False, encoding="utf-8-sig")
    oof_store.to_csv(out_dir / "local_oof_predictions.csv", index=False, encoding="utf-8-sig")
    df_ext_sum.to_csv(out_dir / "external_10cm_network_summary.csv", index=False, encoding="utf-8-sig")
    df_ext_st.to_csv(out_dir / "external_10cm_by_station.csv", index=False, encoding="utf-8-sig")
    ext_pred_store.to_csv(out_dir / "external_10cm_predictions.csv", index=False, encoding="utf-8-sig")
    df_hp.to_csv(out_dir / "bayesian_hyperparameters_log.csv", index=False, encoding="utf-8-sig")

    elapsed = time.time() - t0
    print(f"\nStage-2 RL benchmark finished in {elapsed:.1f}s. Outputs saved to: {out_dir}")

    print("\n================ 1. Local 7-Station Summary ================")
    show_cols = [
        "scheme", "model", "Pooled_R", "Pooled_RMSE", "Pooled_ubRMSE", "Pooled_Bias",
        "StMean_R", "StMean_RMSE", "StMean_ubRMSE",
    ]
    print(df_loc_sum[show_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n================ 2. External 10-cm Summary (Per-Station Mean) ================")
    ext_show = df_ext_sum[df_ext_sum["aggregation"] == "per_station_mean"]
    print(ext_show[["network", "model", "n_units", "R", "R_std", "RMSE", "ubRMSE", "MAE", "Bias"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n================ 3. External 10-cm Summary (Pixel-Aggregated Pooled) ================")
    ext_pix = df_ext_sum[df_ext_sum["aggregation"] == "pixel_aggregated_pooled"]
    print(ext_pix[["network", "model", "n_units", "R", "RMSE", "ubRMSE", "MAE", "Bias"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
