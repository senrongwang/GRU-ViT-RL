"""Full-season (zero cherry-picking) ViT Attention Rollout & CNN vs. GRU-ViT comparison experiment.

Replaces single-day case selection with full-season aggregation across ALL 383 days
of the withheld last-15% period (2022-12-14 to 2023-12-31: DJF 108d, MAM 92d, JJA 92d, SON 91d),
plus companion statistics for the exact test split recorded in the loaded checkpoint's
`resolved_config.json` (default repository configs use a 70% / 15% / 15% chronological split).

Outputs (saved under `outputs/attention_experiment/`):
1. Publication-grade IEEE GRSL figures (strictly pure black #000000 + Times New Roman, no DEM in Col 1,
   no embedded tables inside figures):
   - Fig3_attention_seasonal.png / .pdf (main manuscript Fig. 3):
       * Row 1 (1x4): DJF & JJA full-season mean Attention Rollout and CHIRPS precipitation on Patch10
       * Row 2 (1x3): All-year spatial Delta-MAE, Attention Rollout weight vs. distance (9-km grid),
         and seasonal daily R & RMSE for CNN-5x5 vs. GRU-ViT on Patch10
   - attention_diagnostic_panels.png / .pdf (diagnostic companion panels):
       * Row 1 (1x4): MAM & SON Attention Rollout, DJF & JJA spatial Delta-MAE on Patch10
       * Row 2 (1x2): Per-layer (Layers 1-12) mean Attention Distance (km) vs. CNN-5x5 RF,
         and daily beyond-CNN-RF (>=72 km) attention share boxplots
2. Quantitative Markdown tables & CSV/JSON files:
   - ATTENTION_QUANTITATIVE_TABLES.md
   - seasonal_metrics_last15.csv, seasonal_metrics_strict_test.csv
   - attention_distance_stats.csv, attention_distance_profile_by_bin.csv, per_layer_attention_distance.csv
   - attention_experiment_summary.json
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gru_vit_sm.config import load_config
from gru_vit_sm.data.preprocessing import DataPreprocessor, prepare_data
from gru_vit_sm.data.raster_io import generate_lon_lat_grids
from gru_vit_sm.models.factory import build_model, load_model_weights

# Patch10 exact grid coordinates (cross-validated against data/sm280patch10.tif)
PATCH10_R0, PATCH10_R1 = 32, 64
PATCH10_C0, PATCH10_C1 = 96, 128

SEASON_ORDER = ["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Autumn (SON)"]
SEASON_SHORT = {
    "Winter (DJF)": "DJF",
    "Spring (MAM)": "MAM",
    "Summer (JJA)": "JJA",
    "Autumn (SON)": "SON",
    "All": "All",
}
SEASON_COLORS = {
    "Winter (DJF)": "#1F5A99",
    "Spring (MAM)": "#2E8B57",
    "Summer (JJA)": "#C0392B",
    "Autumn (SON)": "#D48806",
}
SEASON_MARKERS = {
    "Winter (DJF)": "o",
    "Spring (MAM)": "s",
    "Summer (JJA)": "^",
    "Autumn (SON)": "D",
}
SEASON_LINESTYLES = {
    "Winter (DJF)": "-",
    "Spring (MAM)": "--",
    "Summer (JJA)": "-",
    "Autumn (SON)": "-.",
}


def season_of_month(month: int) -> str:
    if month in (3, 4, 5):
        return "Spring (MAM)"
    if month in (6, 7, 8):
        return "Summer (JJA)"
    if month in (9, 10, 11):
        return "Autumn (SON)"
    return "Winter (DJF)"


def haversine_km(lon1: np.ndarray, lat1: np.ndarray, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    r_earth = 6371.0088
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def calc_pooled_metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    valid = np.isfinite(pred) & np.isfinite(true)
    p = pred[valid].astype(np.float64)
    t = true[valid].astype(np.float64)
    diff = p - t
    rmse = float(np.sqrt(np.mean(diff**2)))
    bias = float(np.mean(diff))
    ubrmse = float(np.sqrt(np.mean(((p - p.mean()) - (t - t.mean())) ** 2)))
    mae = float(np.mean(np.abs(diff)))
    r = float(np.corrcoef(p, t)[0, 1]) if (np.std(p) > 1e-12 and np.std(t) > 1e-12) else float("nan")
    ss_res = float(np.sum(diff**2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    return {
        "valid_pixels": int(valid.sum()),
        "R": r,
        "RMSE": rmse,
        "ubRMSE": ubrmse,
        "MAE": mae,
        "Bias": bias,
        "R2": r2,
    }


def calc_daily_series(
    cnn_arr: np.ndarray,
    vit_arr: np.ndarray,
    true_arr: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute per-day spatial R, RMSE, ubRMSE, MAE for CNN and GRU-ViT."""
    n_days = true_arr.shape[0]
    out = {
        k: np.full(n_days, np.nan, dtype=np.float64)
        for k in ["cnn_R", "vit_R", "cnn_RMSE", "vit_RMSE", "cnn_ubRMSE", "vit_ubRMSE", "cnn_MAE", "vit_MAE"]
    }
    for i in range(n_days):
        t = true_arr[i].ravel().astype(np.float64)
        pc = cnn_arr[i].ravel().astype(np.float64)
        pv = vit_arr[i].ravel().astype(np.float64)
        valid = np.isfinite(t) & np.isfinite(pc) & np.isfinite(pv)
        t, pc, pv = t[valid], pc[valid], pv[valid]
        out["cnn_R"][i] = np.corrcoef(pc, t)[0, 1]
        out["vit_R"][i] = np.corrcoef(pv, t)[0, 1]
        out["cnn_RMSE"][i] = np.sqrt(np.mean((pc - t) ** 2))
        out["vit_RMSE"][i] = np.sqrt(np.mean((pv - t) ** 2))
        out["cnn_ubRMSE"][i] = np.sqrt(np.mean(((pc - pc.mean()) - (t - t.mean())) ** 2))
        out["vit_ubRMSE"][i] = np.sqrt(np.mean(((pv - pv.mean()) - (t - t.mean())) ** 2))
        out["cnn_MAE"][i] = np.mean(np.abs(pc - t))
        out["vit_MAE"][i] = np.mean(np.abs(pv - t))
    return out


def cross_validate_patch10(
    patch10_path: Optional[Path],
    smap_path: Path,
    lon_path: Optional[Path],
    lat_path: Optional[Path],
    start_date: str = "2017-01-01",
) -> Dict[str, object]:
    """Compute Patch10 ([32:64, 96:128]) geometry, cross-validating pixels if sm280patch10.tif exists."""
    row0, row1, col0, col1 = PATCH10_R0, PATCH10_R1, PATCH10_C0, PATCH10_C1
    has_patch10 = patch10_path is not None and patch10_path.exists()

    with rasterio.open(smap_path) as s_src:
        s_crs = s_src.crs
        s_tr = s_src.transform
        left = s_tr.c + col0 * s_tr.a
        right = s_tr.c + col1 * s_tr.a
        top = s_tr.f + row0 * s_tr.e
        bottom = s_tr.f + row1 * s_tr.e

        tr = Transformer.from_crs(s_crs, "EPSG:4326", always_xy=True)
        lon_min, lat_min = tr.transform(left, bottom)
        lon_max, lat_max = tr.transform(right, top)

        mean_abs_diff: Optional[float] = None
        max_abs_diff: Optional[float] = None
        if has_patch10:
            assert patch10_path is not None
            with rasterio.open(patch10_path) as p_src:
                p10 = p_src.read(1).astype(np.float32)
                p_col0 = int(round((p_src.transform.c - s_tr.c) / s_tr.a))
                p_row0 = int(round((p_src.transform.f - s_tr.f) / s_tr.e))
                p_row1 = p_row0 + p_src.height
                p_col1 = p_col0 + p_src.width
                assert (p_row0, p_row1, p_col0, p_col1) == (row0, row1, col0, col1)
                p_tr = Transformer.from_crs(p_src.crs, "EPSG:4326", always_xy=True)
                lon_min, lat_min = p_tr.transform(p_src.bounds.left, p_src.bounds.bottom)
                lon_max, lat_max = p_tr.transform(p_src.bounds.right, p_src.bounds.top)
                smap_band280 = s_src.read(280).astype(np.float32)[row0:row1, col0:col1]
                max_abs_diff = float(np.nanmax(np.abs(smap_band280 - p10)))
                mean_abs_diff = float(np.nanmean(np.abs(smap_band280 - p10)))
        else:
            print(
                f"  Info: optional cross-validation file not found ({patch10_path}); "
                f"deriving Patch10 bounds directly from {smap_path.name} slice [{row0}:{row1}, {col0}:{col1}]."
            )

        if lon_path is not None and lat_path is not None and lon_path.exists() and lat_path.exists():
            with rasterio.open(lon_path) as s_lon, rasterio.open(lat_path) as s_lat:
                lon_sub = s_lon.read(1)[row0:row1, col0:col1]
                lat_sub = s_lat.read(1)[row0:row1, col0:col1]
        else:
            lon_grid, lat_grid = generate_lon_lat_grids(s_src.height, s_src.width, s_tr, s_crs)
            lon_sub = lon_grid[0, row0:row1, col0:col1]
            lat_sub = lat_grid[0, row0:row1, col0:col1]

    dx_geo = float(haversine_km(lon_sub[16, 15], lat_sub[16, 15], lon_sub[16, 16], lat_sub[16, 16]))
    dy_geo = float(haversine_km(lon_sub[15, 16], lat_sub[15, 16], lon_sub[16, 16], lat_sub[16, 16]))

    base = datetime.date.fromisoformat(start_date)
    return {
        "file": str(patch10_path) if has_patch10 else None,
        "cross_validated_against_patch10_tif": has_patch10,
        "shape": [row1 - row0, col1 - col0],
        "crs": str(s_crs) if s_crs is not None else "EPSG:3857",
        "grid_rows": [row0, row1],
        "grid_cols": [col0, col1],
        "outer_bounds_wgs84": {
            "lon_min": round(float(lon_min), 4),
            "lon_max": round(float(lon_max), 4),
            "lat_min": round(float(lat_min), 4),
            "lat_max": round(float(lat_max), 4),
        },
        "pixel_center_wgs84": {
            "lon_min": round(float(lon_sub.min()), 4),
            "lon_max": round(float(lon_sub.max()), 4),
            "lat_min": round(float(lat_sub.min()), 4),
            "lat_max": round(float(lat_sub.max()), 4),
        },
        "pixel_spacing_9km_grid_km": 9.0,
        "cnn_5x5_rf_9km_grid_km": {"half_width": 22.5, "full_width": 45.0},
        "geodesic_pixel_spacing_km": {"dx": round(dx_geo, 3), "dy": round(dy_geo, 3)},
        "matched_smap_band_1based": 280 if has_patch10 else None,
        "matched_smap_day_index_0based": 279 if has_patch10 else None,
        "matched_date": str(base + datetime.timedelta(days=279)) if has_patch10 else None,
        "pixel_mean_abs_diff": mean_abs_diff,
        "pixel_max_abs_diff": max_abs_diff,
        "aligned_with_stride16_sliding_window": (row0 % 16 == 0 and col0 % 16 == 0),
    }


def summarize_temporal_split(
    cfg,
    prepared,
    hold_days: np.ndarray,
    mask_last15: np.ndarray,
    mask_strict_test: np.ndarray,
) -> Dict[str, Dict[str, object]]:
    """Derive exact split ratios, day counts, and date ranges dynamically from resolved config & indices."""
    base = datetime.date.fromisoformat(cfg.data.start_date)
    total_days = int(cfg.data.num_timesteps)

    def _span(idxs: np.ndarray) -> Dict[str, object]:
        arr = np.asarray(idxs, dtype=np.int64)
        n_days = int(len(arr))
        if n_days == 0:
            return {"days": 0, "pct": 0.0, "start_date": None, "end_date": None}
        d0 = base + datetime.timedelta(days=int(arr[0]))
        d1 = base + datetime.timedelta(days=int(arr[-1]))
        return {
            "days": n_days,
            "pct": round(n_days / total_days * 100.0, 2),
            "start_date": str(d0),
            "end_date": str(d1),
        }

    test_ratio_cfg = round(max(0.0, 1.0 - cfg.data.train_ratio - cfg.data.val_ratio), 6)
    return {
        "total_days": total_days,
        "configured_ratios": {
            "train": round(float(cfg.data.train_ratio), 6),
            "val": round(float(cfg.data.val_ratio), 6),
            "test": test_ratio_cfg,
        },
        "train": _span(prepared.train_indices),
        "val": _span(prepared.val_indices),
        "test": _span(prepared.test_indices),
        "last15_eval": _span(hold_days[mask_last15]),
        "strict_test_eval": _span(hold_days[mask_strict_test]),
    }


def load_heldout_predictions(pred_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    with rasterio.open(pred_dir / "Prediction_Validation_SM.tif") as s1:
        val = s1.read().astype(np.float32)
        vd = list(s1.descriptions)
        if s1.nodata is not None and not np.isnan(s1.nodata):
            val[val == s1.nodata] = np.nan
    with rasterio.open(pred_dir / "Prediction_Test_SM.tif") as s2:
        tst = s2.read().astype(np.float32)
        td = list(s2.descriptions)
        if s2.nodata is not None and not np.isnan(s2.nodata):
            tst[tst == s2.nodata] = np.nan
    preds = np.concatenate([val, tst], axis=0)
    day_indices = np.array([int(d.split("_")[1]) for d in vd + td], dtype=np.int64)
    return preds, day_indices


def compute_attention_rollout_batch(attn_layers: Sequence[torch.Tensor]) -> np.ndarray:
    """
    Compute 12-layer Attention Rollout for a batch of target-day attention matrices.
    Each tensor in `attn_layers` has shape (B, heads, N_tokens, N_tokens).
    Uses A_hat^(l) = 0.5*I + 0.5*mean_h(A^(l)), row-normalized, left-multiplied from l=1..L.
    Returns float64 array of shape (B, N_tokens, N_tokens).
    """
    n_tok = attn_layers[0].shape[-1]
    eye = torch.eye(n_tok, dtype=torch.float64)[None, :, :]
    rollout = None
    for layer_attn in attn_layers:
        a_bar = layer_attn.to(torch.float64).mean(dim=1)
        a_hat = 0.5 * eye + 0.5 * a_bar
        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True)
        rollout = a_hat if rollout is None else torch.bmm(a_hat, rollout)
    assert rollout is not None
    return rollout.numpy()


def extract_all_days_attention(
    model: torch.nn.Module,
    all_inputs_scaled: np.ndarray,
    days: np.ndarray,
    sequence_length: int,
    dist_geo_km: np.ndarray,
    mask_non_adj: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    """
    Run batched PyTorch forward-hook inference on ALL withheld days (zero cherry-picking!).
    Returns:
      - p2p_rollout: (N_days, 64, 64) normalized patch-to-patch 12-layer Attention Rollout
      - layer_dist_km: (N_days, 12) per-layer all-patch mean Attention Distance (geodesic km)
      - layer_nonadj_frac: (N_days, 12) per-layer all-patch non-adjacent (>CNN RF) attention share
      - softmax_rowsum_minmax: (2,) verification of exact softmax probability normalization
    """
    captured: List[torch.Tensor] = []
    hooks = []
    for attn_mod, _ff_mod in model.vit_encoder.transformer.layers:
        hooks.append(
            attn_mod.attend.register_forward_hook(lambda _m, _i, out: captured.append(out.detach().float().cpu()))
        )

    n_days = len(days)
    n_layers = len(model.vit_encoder.transformer.layers)
    p2p_rollout = np.zeros((n_days, 64, 64), dtype=np.float32)
    layer_dist_km = np.zeros((n_days, n_layers), dtype=np.float32)
    layer_nonadj_frac = np.zeros((n_days, n_layers), dtype=np.float32)
    rs_min, rs_max = 1.0, 1.0

    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, n_days, batch_size):
                b_days = days[start : start + batch_size]
                b_sz = len(b_days)
                x_batch = np.stack(
                    [
                        all_inputs_scaled[t - sequence_length + 1 : t + 1, :, PATCH10_R0:PATCH10_R1, PATCH10_C0:PATCH10_C1]
                        for t in b_days
                    ],
                    axis=0,
                )  # (B, S=5, C=11, 32, 32)
                captured.clear()
                _ = model(torch.from_numpy(np.ascontiguousarray(x_batch, dtype=np.float32)).to(device))
                assert len(captured) == n_layers

                # Extract last timestep (target day t) from each hooked layer: (B, heads, 65, 65)
                target_layers: List[torch.Tensor] = []
                for l_idx, raw_l in enumerate(captured):
                    rs_min = min(rs_min, float(raw_l.sum(dim=-1).min().item()))
                    rs_max = max(rs_max, float(raw_l.sum(dim=-1).max().item()))
                    a_t = raw_l.reshape(b_sz, sequence_length, raw_l.shape[1], raw_l.shape[2], raw_l.shape[3])[:, -1]
                    target_layers.append(a_t)

                    # Per-layer patch-to-patch distance & beyond-RF share (averaged over all 64 queries)
                    a_p2p = a_t.to(torch.float64).mean(dim=1)[:, 1:, 1:].numpy()
                    a_p2p /= a_p2p.sum(axis=-1, keepdims=True)
                    layer_dist_km[start : start + b_sz, l_idx] = (a_p2p * dist_geo_km[None, :, :]).sum(axis=-1).mean(axis=-1)
                    layer_nonadj_frac[start : start + b_sz, l_idx] = (a_p2p * mask_non_adj[None, :, :]).sum(axis=-1).mean(axis=-1)

                # Full 12-layer Attention Rollout
                ro_b = compute_attention_rollout_batch(target_layers)  # (B, 65, 65)
                p2p_b = ro_b[:, 1:, 1:]
                p2p_b = p2p_b / p2p_b.sum(axis=-1, keepdims=True)
                p2p_rollout[start : start + b_sz] = p2p_b.astype(np.float32)
    finally:
        for h in hooks:
            h.remove()

    return {
        "p2p_rollout": p2p_rollout,
        "layer_dist_km": layer_dist_km,
        "layer_nonadj_frac": layer_nonadj_frac,
        "softmax_rowsum_minmax": np.array([rs_min, rs_max], dtype=np.float64),
    }


def build_seasonal_metrics_rows(
    cnn_hold: np.ndarray,
    vit_hold: np.ndarray,
    smap_hold: np.ndarray,
    hold_days: np.ndarray,
    period_mask: np.ndarray,
    start_date: str = "2017-01-01",
) -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, np.ndarray]]]:
    """Compute both pooled and daily Mean±SD + win-rate metrics across all 4 seasons."""
    base = datetime.date.fromisoformat(start_date)
    seasons = np.array([season_of_month((base + datetime.timedelta(days=int(d))).month) for d in hold_days])

    rows: List[Dict[str, object]] = []
    daily_store: Dict[str, Dict[str, np.ndarray]] = {}

    for scope, slc in [
        ("Patch10", (slice(PATCH10_R0, PATCH10_R1), slice(PATCH10_C0, PATCH10_C1))),
        ("FullDomain", (slice(None), slice(None))),
    ]:
        c_sub = cnn_hold[period_mask][:, slc[0], slc[1]]
        v_sub = vit_hold[period_mask][:, slc[0], slc[1]]
        t_sub = smap_hold[period_mask][:, slc[0], slc[1]]
        s_sub = seasons[period_mask]

        daily = calc_daily_series(c_sub, v_sub, t_sub)
        daily["seasons"] = s_sub
        daily_store[scope] = daily

        for sname in SEASON_ORDER + ["All"]:
            sm = np.ones(len(s_sub), dtype=bool) if sname == "All" else (s_sub == sname)
            n_days = int(sm.sum())
            if n_days == 0:
                continue
            cm = calc_pooled_metrics(c_sub[sm], t_sub[sm])
            vm = calc_pooled_metrics(v_sub[sm], t_sub[sm])
            dmae_map = np.abs(c_sub[sm] - t_sub[sm]).mean(axis=0) - np.abs(v_sub[sm] - t_sub[sm]).mean(axis=0)
            rows.append(
                {
                    "scope": scope,
                    "season": sname,
                    "days": n_days,
                    "pooled_cnn_R": round(cm["R"], 4),
                    "pooled_vit_R": round(vm["R"], 4),
                    "pooled_cnn_RMSE": round(cm["RMSE"], 4),
                    "pooled_vit_RMSE": round(vm["RMSE"], 4),
                    "pooled_cnn_ubRMSE": round(cm["ubRMSE"], 4),
                    "pooled_vit_ubRMSE": round(vm["ubRMSE"], 4),
                    "pooled_cnn_MAE": round(cm["MAE"], 4),
                    "pooled_vit_MAE": round(vm["MAE"], 4),
                    "pooled_cnn_Bias": round(cm["Bias"], 4),
                    "pooled_vit_Bias": round(vm["Bias"], 4),
                    "pooled_cnn_R2": round(cm["R2"], 4),
                    "pooled_vit_R2": round(vm["R2"], 4),
                    "rmse_reduction_pct": round((cm["RMSE"] - vm["RMSE"]) / cm["RMSE"] * 100.0, 2),
                    "daily_cnn_R_mean": round(float(np.nanmean(daily["cnn_R"][sm])), 4),
                    "daily_cnn_R_std": round(float(np.nanstd(daily["cnn_R"][sm])), 4),
                    "daily_vit_R_mean": round(float(np.nanmean(daily["vit_R"][sm])), 4),
                    "daily_vit_R_std": round(float(np.nanstd(daily["vit_R"][sm])), 4),
                    "daily_R_win_pct": round(float(np.nanmean(daily["vit_R"][sm] > daily["cnn_R"][sm]) * 100.0), 1),
                    "daily_cnn_RMSE_mean": round(float(np.nanmean(daily["cnn_RMSE"][sm])), 4),
                    "daily_cnn_RMSE_std": round(float(np.nanstd(daily["cnn_RMSE"][sm])), 4),
                    "daily_vit_RMSE_mean": round(float(np.nanmean(daily["vit_RMSE"][sm])), 4),
                    "daily_vit_RMSE_std": round(float(np.nanstd(daily["vit_RMSE"][sm])), 4),
                    "daily_RMSE_win_pct": round(float(np.nanmean(daily["vit_RMSE"][sm] < daily["cnn_RMSE"][sm]) * 100.0), 1),
                    "daily_ubRMSE_win_pct": round(float(np.nanmean(daily["vit_ubRMSE"][sm] < daily["cnn_ubRMSE"][sm]) * 100.0), 1),
                    "pixel_dMAE_mean": round(float(np.nanmean(dmae_map)), 4),
                    "pixel_dMAE_improved_pct": round(float(np.nanmean(dmae_map > 0) * 100.0), 1),
                }
            )
    return rows, daily_store


def save_csv(rows: List[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


FONT_PT = 18


def configure_grsl_style() -> None:
    """Enforce IEEE GRSL strict pure black #000000 + Times New Roman at uniform 18 pt."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "font.size": FONT_PT,
            "axes.titlesize": FONT_PT,
            "axes.labelsize": FONT_PT,
            "xtick.labelsize": FONT_PT,
            "ytick.labelsize": FONT_PT,
            "legend.fontsize": FONT_PT,
            "mathtext.fontset": "stix",
            "text.color": "#000000",
            "axes.labelcolor": "#000000",
            "axes.edgecolor": "#000000",
            "axes.linewidth": 1.3,
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )


def _lookup(rows: List[Dict[str, object]], scope: str, season: str) -> Dict[str, object]:
    for r in rows:
        if r["scope"] == scope and r["season"] == season:
            return r
    raise KeyError(f"Missing row scope={scope}, season={season}")


def render_fig3_seasonal(
    precip_15: np.ndarray,
    p2p_rollout_15: np.ndarray,
    cnn_p10_15: np.ndarray,
    vit_p10_15: np.ndarray,
    smap_p10_15: np.ndarray,
    seasons_15: np.ndarray,
    dist_9km: np.ndarray,
    mask_non_adj: np.ndarray,
    bounds_wgs84: Dict[str, float],
    seasonal_rows_15: List[Dict[str, object]],
    dist_bins_info: List[Dict[str, object]],
    save_stem: Path,
) -> None:
    """
    Compact 2-row double-column Fig. 3 (strictly uniform 18 pt Times New Roman #000000,
    no topography, no embedded tables, no in-map corner text boxes, 9 km unit pixel spacing):
      - Row 1 (1x4): (a) DJF Attn (108 d), (b) JJA Attn (92 d),
                     (c) DJF Precip (108 d, 0-0.5 mm/d), (d) JJA Precip (92 d, 0-3 mm/d)
      - Row 2 (1x3): (e) All-Year Spatial ΔMAE (383 d),
                     (f) Attention Weight vs. Distance on 9-km Grid (all 4 seasons, 383 d),
                     (g) Patch10 Seasonal Daily R & RMSE (merged dual-axis, CNN-5x5 vs. GRU-ViT, 383 d)
    """
    configure_grsl_style()

    lon_min, lon_max = bounds_wgs84["lon_min"], bounds_wgs84["lon_max"]
    lat_min, lat_max = bounds_wgs84["lat_min"], bounds_wgs84["lat_max"]
    extent = [lon_min, lon_max, lat_min, lat_max]
    lon_ticks = [109.0, 110.0, 111.0]
    lat_ticks = [38.0, 38.8, 39.6]

    fig = plt.figure(figsize=(18.8, 9.15), dpi=300)

    # --- Row 1 (1x4 spatial maps): clean, zero in-map corner boxes ---
    y1_bot, y1_h = 0.626, 0.336
    w1 = 0.209
    gap_pair = 0.016
    gap_sep = 0.030
    x_a = 0.068
    x_b = x_a + w1 + gap_pair
    x_c = x_b + w1 + gap_sep
    x_d = x_c + w1 + gap_sep

    ax_a = fig.add_axes([x_a, y1_bot, w1, y1_h])
    ax_b = fig.add_axes([x_b, y1_bot, w1, y1_h])
    ax_c = fig.add_axes([x_c, y1_bot, w1, y1_h])
    ax_d = fig.add_axes([x_d, y1_bot, w1, y1_h])

    a_daily_8x8 = p2p_rollout_15.mean(axis=1).reshape(-1, 8, 8)
    sm_djf = seasons_15 == "Winter (DJF)"
    sm_jja = seasons_15 == "Summer (JJA)"

    attn_djf = a_daily_8x8[sm_djf].mean(axis=0)
    attn_jja = a_daily_8x8[sm_jja].mean(axis=0)
    precip_djf = precip_15[sm_djf].mean(axis=0)
    precip_jja = precip_15[sm_jja].mean(axis=0)
    dmae_all = np.abs(cnn_p10_15 - smap_p10_15).mean(axis=0) - np.abs(vit_p10_15 - smap_p10_15).mean(axis=0)

    # (a) DJF Mean Attention Rollout (108 d)
    im_a = ax_a.imshow(attn_djf, cmap="YlOrRd", vmin=0.0, vmax=0.095, extent=extent, origin="upper", interpolation="nearest", aspect="auto")
    for xe in np.linspace(lon_min, lon_max, 9)[1:-1]:
        ax_a.axvline(xe, color="#000000", linewidth=0.75, alpha=0.55)
    for ye in np.linspace(lat_min, lat_max, 9)[1:-1]:
        ax_a.axhline(ye, color="#000000", linewidth=0.75, alpha=0.55)
    ax_a.set_title("(a) DJF Attention (108 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)

    # (b) JJA Mean Attention Rollout (92 d)
    ax_b.imshow(attn_jja, cmap="YlOrRd", vmin=0.0, vmax=0.095, extent=extent, origin="upper", interpolation="nearest", aspect="auto")
    for xe in np.linspace(lon_min, lon_max, 9)[1:-1]:
        ax_b.axvline(xe, color="#000000", linewidth=0.75, alpha=0.55)
    for ye in np.linspace(lat_min, lat_max, 9)[1:-1]:
        ax_b.axhline(ye, color="#000000", linewidth=0.75, alpha=0.55)
    ax_b.set_title("(b) JJA Attention (92 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)

    # (c) DJF Mean Precipitation (108 d, 0-0.5 mm/d, NO topography!)
    im_pc = ax_c.imshow(precip_djf, cmap="Blues", vmin=0.0, vmax=0.5, extent=extent, origin="upper", interpolation="nearest", aspect="auto")
    ax_c.set_title("(c) DJF Precipitation (108 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)

    # (d) JJA Mean Precipitation (92 d, 0-3 mm/d, NO topography!)
    im_pd = ax_d.imshow(precip_jja, cmap="Blues", vmin=0.0, vmax=3.0, extent=extent, origin="upper", interpolation="nearest", aspect="auto")
    ax_d.set_title("(d) JJA Precipitation (92 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)

    for idx_m, ax in enumerate([ax_a, ax_b, ax_c, ax_d]):
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_xticks(lon_ticks)
        ax.set_yticks(lat_ticks)
        ax.set_xticklabels([f"{x:.0f}°E" for x in lon_ticks], fontsize=FONT_PT, color="#000000")
        if idx_m == 0:
            ax.set_yticklabels([f"{y:.1f}°N" for y in lat_ticks], fontsize=FONT_PT, color="#000000")
        else:
            ax.set_yticklabels([])
        ax.tick_params(pad=4)

    # Row 1 horizontal colorbars
    cb_y, cb_h = 0.546, 0.020
    # Shared Attention colorbar under (a)+(b)
    cax_ab = fig.add_axes([x_a, cb_y, (x_b + w1) - x_a, cb_h])
    cb_ab = fig.colorbar(im_a, cax=cax_ab, orientation="horizontal", extend="max")
    cb_ab.set_ticks([0.00, 0.03, 0.06, 0.09])
    cb_ab.set_ticklabels(["0.00", "0.03", "0.06", "0.09"])
    cb_ab.ax.tick_params(labelsize=FONT_PT, color="#000000", labelcolor="#000000", pad=3, length=4.5, width=1.1)
    cb_ab.outline.set_edgecolor("#000000")
    cb_ab.outline.set_linewidth(1.1)
    cb_ab.set_label("Attention Rollout Weight", fontsize=FONT_PT, color="#000000", labelpad=4)

    # DJF Precip colorbar under (c) (0-0.5 mm/d)
    cax_c = fig.add_axes([x_c, cb_y, w1, cb_h])
    cb_c = fig.colorbar(im_pc, cax=cax_c, orientation="horizontal", extend="max")
    cb_c.set_ticks([0.0, 0.25, 0.5])
    cb_c.set_ticklabels(["0", "0.25", "0.5"])
    cb_c.ax.tick_params(labelsize=FONT_PT, color="#000000", labelcolor="#000000", pad=3, length=4.5, width=1.1)
    cb_c.outline.set_edgecolor("#000000")
    cb_c.outline.set_linewidth(1.1)
    cb_c.set_label("DJF Precipitation (mm/d)", fontsize=FONT_PT, color="#000000", labelpad=4)

    # JJA Precip colorbar under (d) (0-3 mm/d)
    cax_d = fig.add_axes([x_d, cb_y, w1, cb_h])
    cb_d = fig.colorbar(im_pd, cax=cax_d, orientation="horizontal", extend="max")
    cb_d.set_ticks([0, 1, 2, 3])
    cb_d.set_ticklabels(["0", "1", "2", "3"])
    cb_d.ax.tick_params(labelsize=FONT_PT, color="#000000", labelcolor="#000000", pad=3, length=4.5, width=1.1)
    cb_d.outline.set_edgecolor("#000000")
    cb_d.outline.set_linewidth(1.1)
    cb_d.set_label("JJA Precipitation (mm/d)", fontsize=FONT_PT, color="#000000", labelpad=4)

    # --- Row 2 (1x3): (e) All-Year ΔMAE | (f) Attention vs. Distance (9 km) | (g) Patch10 Daily R & RMSE ---
    y2_bot, y2_h = 0.095, 0.318

    # (e) All-Year Spatial ΔMAE (383 d) + vertical colorbar aligned with Row 2 baseline
    x_e, w_e = 0.068, 0.184
    ax_e = fig.add_axes([x_e, y2_bot, w_e, y2_h])
    im_e = ax_e.imshow(
        dmae_all,
        cmap="RdBu",
        norm=TwoSlopeNorm(vmin=-0.020, vcenter=0.0, vmax=0.020),
        extent=extent,
        origin="upper",
        interpolation="nearest",
        aspect="auto",
    )
    ax_e.set_xlim(lon_min, lon_max)
    ax_e.set_ylim(lat_min, lat_max)
    ax_e.set_xticks(lon_ticks)
    ax_e.set_yticks(lat_ticks)
    ax_e.set_xticklabels([f"{x:.0f}°E" for x in lon_ticks], fontsize=FONT_PT, color="#000000")
    ax_e.set_yticklabels([f"{y:.1f}°N" for y in lat_ticks], fontsize=FONT_PT, color="#000000")
    ax_e.tick_params(pad=4)
    ax_e.set_title(r"(e) All-Year $\Delta\mathrm{MAE}$ (383 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)

    cax_e = fig.add_axes([x_e + w_e + 0.008, y2_bot, 0.011, y2_h])
    cb_e = fig.colorbar(im_e, cax=cax_e, orientation="vertical", extend="both")
    cb_e.set_ticks([-0.02, 0.0, 0.02])
    cb_e.set_ticklabels(["-0.02", "0", "+0.02"])
    cb_e.ax.tick_params(labelsize=FONT_PT, color="#000000", labelcolor="#000000", pad=3, length=4.5, width=1.1)
    cb_e.outline.set_edgecolor("#000000")
    cb_e.outline.set_linewidth(1.1)
    cb_e.set_label(r"$\Delta\mathrm{MAE}$ (m$^3$/m$^3$)", fontsize=FONT_PT, color="#000000", labelpad=4)

    # (f) Attention Weight vs. Physical Distance (9 km grid, all 4 seasons, 383 d)
    ax_f = fig.add_axes([0.398, y2_bot, 0.240, y2_h])
    ax_f.axvspan(0.0, 45.0, color="#DCDCDC", alpha=0.70, zorder=1)
    ax_f.axvline(45.0, color="#000000", linestyle="--", linewidth=1.4, zorder=2)
    ax_f.axhline(1.0 / 64.0, color="#555555", linestyle="-.", linewidth=1.2, zorder=2)

    centers = np.array([b["center_km"] for b in dist_bins_info], dtype=np.float64)
    for sname in SEASON_ORDER:
        means = np.array([b[f"{SEASON_SHORT[sname]}_mean"] for b in dist_bins_info], dtype=np.float64)
        sds = np.array([b[f"{SEASON_SHORT[sname]}_sd"] for b in dist_bins_info], dtype=np.float64)
        col = SEASON_COLORS[sname]
        ax_f.plot(
            centers,
            means,
            color=col,
            linestyle=SEASON_LINESTYLES[sname],
            marker=SEASON_MARKERS[sname],
            markersize=6.5,
            linewidth=2.2,
            label=SEASON_SHORT[sname],
            zorder=4,
        )
        ax_f.fill_between(centers, means - sds, means + sds, color=col, alpha=0.11, linewidth=0.0, zorder=3)

    ax_f.text(
        22.5, 0.0124, "CNN\nRF", ha="center", va="bottom",
        fontsize=FONT_PT, fontweight="bold", color="#000000", linespacing=0.95, zorder=6,
    )
    ax_f.set_xlim(-6.0, 330.0)
    ax_f.set_ylim(0.0110, 0.0258)
    ax_f.set_xticks([0, 100, 200, 300])
    ax_f.set_yticks([0.012, 0.018, 0.024])
    ax_f.set_yticklabels(["0.012", "0.018", "0.024"], fontsize=FONT_PT, color="#000000")
    ax_f.tick_params(axis="both", labelsize=FONT_PT, pad=4)
    ax_f.set_xlabel("Distance (km)", fontsize=FONT_PT, color="#000000", labelpad=5)
    ax_f.set_ylabel("Attention Weight", fontsize=FONT_PT, color="#000000", labelpad=6)
    ax_f.set_title("(f) Attention vs. Distance (383 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)
    ax_f.grid(True, linestyle=":", linewidth=0.8, color="#AAAAAA", alpha=0.7)
    leg_f = ax_f.legend(
        loc="upper left",
        bbox_to_anchor=(0.16, 0.99),
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#000000",
        framealpha=0.92,
        fontsize=FONT_PT,
        handlelength=1.4,
        columnspacing=0.6,
        handletextpad=0.35,
        borderpad=0.25,
    )
    leg_f.get_frame().set_linewidth(0.9)

    # (g) Merged Patch10-only Seasonal Daily R (left axis, circles) & Daily RMSE (right axis, bars)
    ax_g = fig.add_axes([0.698, y2_bot, 0.222, y2_h])
    ax_g2 = ax_g.twinx()

    x_base = np.arange(len(SEASON_ORDER), dtype=np.float64)
    bar_w = 0.145
    for s_i, sname in enumerate(SEASON_ORDER):
        if s_i > 0:
            ax_g.axvline(s_i - 0.5, color="#CCCCCC", linestyle=":", linewidth=1.0, zorder=1)
        row_d = _lookup(seasonal_rows_15, "Patch10", sname)

        # Left side of each season: Daily R (circles + connecting line + ±SD)
        xr_c, xr_v = x_base[s_i] - 0.25, x_base[s_i] - 0.10
        ax_g.plot([xr_c, xr_v], [row_d["daily_cnn_R_mean"], row_d["daily_vit_R_mean"]], color="#666666", lw=1.4, zorder=3)
        ax_g.errorbar(
            xr_c, row_d["daily_cnn_R_mean"], yerr=row_d["daily_cnn_R_std"],
            fmt="o", color="#C0392B", mfc="#FFFFFF", mec="#C0392B", mew=1.8, ms=8.0,
            elinewidth=1.8, capsize=3.8, capthick=1.6, zorder=5,
        )
        ax_g.errorbar(
            xr_v, row_d["daily_vit_R_mean"], yerr=row_d["daily_vit_R_std"],
            fmt="o", color="#1F5A99", mfc="#1F5A99", mec="#1F5A99", mew=1.8, ms=8.0,
            elinewidth=1.8, capsize=3.8, capthick=1.6, zorder=5,
        )

        # Right side of each season: Daily RMSE (bars + ±SD error bars on ax_g2)
        xe_c, xe_v = x_base[s_i] + 0.10, x_base[s_i] + 0.26
        ax_g2.bar(
            xe_c, row_d["daily_cnn_RMSE_mean"], width=bar_w,
            color="#F2C6C2", edgecolor="#C0392B", linewidth=1.4, zorder=2,
        )
        ax_g2.errorbar(
            xe_c, row_d["daily_cnn_RMSE_mean"], yerr=row_d["daily_cnn_RMSE_std"],
            fmt="none", ecolor="#C0392B", elinewidth=1.6, capsize=3.5, capthick=1.4, zorder=4,
        )
        ax_g2.bar(
            xe_v, row_d["daily_vit_RMSE_mean"], width=bar_w,
            color="#8FB4DC", edgecolor="#1F5A99", linewidth=1.4, zorder=2,
        )
        ax_g2.errorbar(
            xe_v, row_d["daily_vit_RMSE_mean"], yerr=row_d["daily_vit_RMSE_std"],
            fmt="none", ecolor="#1F5A99", elinewidth=1.6, capsize=3.5, capthick=1.4, zorder=4,
        )

    ax_g.set_xlim(-0.5, 3.5)
    ax_g.set_ylim(0.20, 1.18)
    ax_g.set_xticks(x_base)
    ax_g.set_xticklabels([SEASON_SHORT[s] for s in SEASON_ORDER], fontsize=FONT_PT, color="#000000")
    ax_g.set_yticks([0.4, 0.7, 1.0])
    ax_g.set_yticklabels(["0.4", "0.7", "1.0"], fontsize=FONT_PT, color="#000000")
    ax_g.tick_params(axis="both", labelsize=FONT_PT, pad=4)
    ax_g.set_xlabel("Season (2022–2023)", fontsize=FONT_PT, color="#000000", labelpad=5)
    ax_g.set_ylabel("Daily R (○/●)", fontsize=FONT_PT, color="#000000", labelpad=5)
    ax_g.set_title("(g) Patch10 R & RMSE (383 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)
    ax_g.grid(True, axis="y", linestyle=":", linewidth=0.8, color="#AAAAAA", alpha=0.7)

    ax_g2.set_ylim(0.0, 0.062)
    ax_g2.set_yticks([0.00, 0.02, 0.04])
    ax_g2.set_yticklabels(["0.00", "0.02", "0.04"], fontsize=FONT_PT, color="#000000")
    ax_g2.tick_params(axis="y", labelsize=FONT_PT, color="#000000", labelcolor="#000000", pad=4)
    ax_g2.set_ylabel("RMSE (m³/m³, bar)", fontsize=FONT_PT, color="#000000", labelpad=6)
    ax_g2.spines["right"].set_color("#000000")
    ax_g2.spines["right"].set_linewidth(1.3)

    # Keep R markers drawn cleanly in front of ax_g2 bars
    ax_g.set_zorder(ax_g2.get_zorder() + 1)
    ax_g.patch.set_visible(False)

    # Compact 2-item model legend in wide-open upper band
    leg_g = ax_g.legend(
        handles=[
            Patch(facecolor="#F2C6C2", edgecolor="#C0392B", linewidth=1.4, label="CNN-5×5"),
            Patch(facecolor="#8FB4DC", edgecolor="#1F5A99", linewidth=1.4, label="GRU-ViT"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.99),
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#000000",
        framealpha=0.92,
        fontsize=FONT_PT,
        handlelength=1.1,
        columnspacing=0.8,
        handletextpad=0.35,
        borderpad=0.22,
    )
    leg_g.get_frame().set_linewidth(0.9)

    save_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = save_stem.with_suffix(".png")
    pdf_path = save_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, dpi=600, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved Fig. 3 -> {png_path} & {pdf_path}")


def render_attention_diagnostics(
    precip_15: np.ndarray,
    p2p_rollout_15: np.ndarray,
    layer_dist_km: np.ndarray,
    cnn_p10_15: np.ndarray,
    vit_p10_15: np.ndarray,
    smap_p10_15: np.ndarray,
    seasons_15: np.ndarray,
    dist_9km: np.ndarray,
    mask_non_adj: np.ndarray,
    bounds_wgs84: Dict[str, float],
    seasonal_rows_15: List[Dict[str, object]],
    save_stem: Path,
) -> None:
    """
    Compact 2-row attention diagnostic figure (uniform 18 pt Times New Roman #000000, 9 km unit grid,
    zero in-map corner text boxes):
      - Row 1 (1x4): (a) MAM Attention Rollout (92 d), (b) SON Attention Rollout (91 d),
                     (c) DJF Spatial ΔMAE (108 d), (d) JJA Spatial ΔMAE (92 d)
      - Row 2 (1x2): (e) Per-Layer (Layers 1-12) Attention Distance (9 km grid) vs. CNN-5x5 RF (45 km),
                     (f) Daily Non-Adjacent (≥72 km) Beyond-CNN-RF Attention Share Boxplots
    """
    configure_grsl_style()

    lon_min, lon_max = bounds_wgs84["lon_min"], bounds_wgs84["lon_max"]
    lat_min, lat_max = bounds_wgs84["lat_min"], bounds_wgs84["lat_max"]
    extent = [lon_min, lon_max, lat_min, lat_max]
    lon_ticks = [109.0, 110.0, 111.0]
    lat_ticks = [38.0, 38.8, 39.6]

    fig = plt.figure(figsize=(18.8, 9.15), dpi=300)

    y1_bot, y1_h = 0.626, 0.336
    w1 = 0.210
    gap_pair = 0.016
    gap_mid = 0.044
    x_a = 0.068
    x_b = x_a + w1 + gap_pair
    x_c = x_b + w1 + gap_mid
    x_d = x_c + w1 + gap_pair

    ax_a = fig.add_axes([x_a, y1_bot, w1, y1_h])
    ax_b = fig.add_axes([x_b, y1_bot, w1, y1_h])
    ax_c = fig.add_axes([x_c, y1_bot, w1, y1_h])
    ax_d = fig.add_axes([x_d, y1_bot, w1, y1_h])

    a_daily_8x8 = p2p_rollout_15.mean(axis=1).reshape(-1, 8, 8)
    sm_mam = seasons_15 == "Spring (MAM)"
    sm_son = seasons_15 == "Autumn (SON)"
    sm_djf = seasons_15 == "Winter (DJF)"
    sm_jja = seasons_15 == "Summer (JJA)"

    attn_mam = a_daily_8x8[sm_mam].mean(axis=0)
    attn_son = a_daily_8x8[sm_son].mean(axis=0)
    dmae_djf = np.abs(cnn_p10_15[sm_djf] - smap_p10_15[sm_djf]).mean(axis=0) - np.abs(vit_p10_15[sm_djf] - smap_p10_15[sm_djf]).mean(axis=0)
    dmae_jja = np.abs(cnn_p10_15[sm_jja] - smap_p10_15[sm_jja]).mean(axis=0) - np.abs(vit_p10_15[sm_jja] - smap_p10_15[sm_jja]).mean(axis=0)

    # (a) MAM Attention Rollout
    im_a = ax_a.imshow(attn_mam, cmap="YlOrRd", vmin=0.0, vmax=0.095, extent=extent, origin="upper", interpolation="nearest", aspect="auto")
    for xe in np.linspace(lon_min, lon_max, 9)[1:-1]:
        ax_a.axvline(xe, color="#000000", linewidth=0.75, alpha=0.55)
    for ye in np.linspace(lat_min, lat_max, 9)[1:-1]:
        ax_a.axhline(ye, color="#000000", linewidth=0.75, alpha=0.55)
    ax_a.set_title("(a) MAM Attention (92 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)

    # (b) SON Attention Rollout
    ax_b.imshow(attn_son, cmap="YlOrRd", vmin=0.0, vmax=0.095, extent=extent, origin="upper", interpolation="nearest", aspect="auto")
    for xe in np.linspace(lon_min, lon_max, 9)[1:-1]:
        ax_b.axvline(xe, color="#000000", linewidth=0.75, alpha=0.55)
    for ye in np.linspace(lat_min, lat_max, 9)[1:-1]:
        ax_b.axhline(ye, color="#000000", linewidth=0.75, alpha=0.55)
    ax_b.set_title("(b) SON Attention (91 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)

    # (c) DJF ΔMAE & (d) JJA ΔMAE
    norm_d = TwoSlopeNorm(vmin=-0.025, vcenter=0.0, vmax=0.025)
    im_d = ax_c.imshow(dmae_djf, cmap="RdBu", norm=norm_d, extent=extent, origin="upper", interpolation="nearest", aspect="auto")
    ax_c.set_title(r"(c) DJF $\Delta\mathrm{MAE}$ (108 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)

    ax_d.imshow(dmae_jja, cmap="RdBu", norm=norm_d, extent=extent, origin="upper", interpolation="nearest", aspect="auto")
    ax_d.set_title(r"(d) JJA $\Delta\mathrm{MAE}$ (92 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)

    for idx_m, ax in enumerate([ax_a, ax_b, ax_c, ax_d]):
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_xticks(lon_ticks)
        ax.set_yticks(lat_ticks)
        ax.set_xticklabels([f"{x:.0f}°E" for x in lon_ticks], fontsize=FONT_PT, color="#000000")
        if idx_m == 0:
            ax.set_yticklabels([f"{y:.1f}°N" for y in lat_ticks], fontsize=FONT_PT, color="#000000")
        else:
            ax.set_yticklabels([])
        ax.tick_params(pad=4)

    cb_y, cb_h = 0.546, 0.020
    cax_ab = fig.add_axes([x_a, cb_y, (x_b + w1) - x_a, cb_h])
    cb_ab = fig.colorbar(im_a, cax=cax_ab, orientation="horizontal", extend="max")
    cb_ab.set_ticks([0.00, 0.03, 0.06, 0.09])
    cb_ab.set_ticklabels(["0.00", "0.03", "0.06", "0.09"])
    cb_ab.ax.tick_params(labelsize=FONT_PT, color="#000000", labelcolor="#000000", pad=3, length=4.5, width=1.1)
    cb_ab.outline.set_edgecolor("#000000")
    cb_ab.outline.set_linewidth(1.1)
    cb_ab.set_label("Attention Rollout Weight", fontsize=FONT_PT, color="#000000", labelpad=4)

    cax_cd = fig.add_axes([x_c, cb_y, (x_d + w1) - x_c, cb_h])
    cb_cd = fig.colorbar(im_d, cax=cax_cd, orientation="horizontal", extend="both")
    cb_cd.set_ticks([-0.02, -0.01, 0.0, 0.01, 0.02])
    cb_cd.set_ticklabels(["-0.02", "-0.01", "0", "+0.01", "+0.02"])
    cb_cd.ax.tick_params(labelsize=FONT_PT, color="#000000", labelcolor="#000000", pad=3, length=4.5, width=1.1)
    cb_cd.outline.set_edgecolor("#000000")
    cb_cd.outline.set_linewidth(1.1)
    cb_cd.set_label(r"$\Delta\mathrm{MAE}$ (m$^3$/m$^3$, +: GRU-ViT better)", fontsize=FONT_PT, color="#000000", labelpad=4)

    # --- Row 2 (1x2): (e) Layer-Wise Attention Distance (9 km grid) & (f) Daily Beyond-RF Share ---
    y2_bot, y2_h = 0.095, 0.318
    w2 = 0.415
    ax_e = fig.add_axes([0.068, y2_bot, w2, y2_h])
    ax_f = fig.add_axes([0.569, y2_bot, w2, y2_h])

    layers_x = np.arange(1, 13)
    ax_e.axhspan(0.0, 45.0, color="#DCDCDC", alpha=0.70, zorder=1)
    ax_e.axhline(45.0, color="#000000", linestyle="--", linewidth=1.4, zorder=2)
    ax_e.axhline(148.9, color="#555555", linestyle="-.", linewidth=1.2, zorder=2)
    for sname in SEASON_ORDER:
        sm = seasons_15 == sname
        m_l = layer_dist_km[sm].mean(axis=0)
        sd_l = layer_dist_km[sm].std(axis=0)
        col = SEASON_COLORS[sname]
        ax_e.plot(
            layers_x, m_l, color=col, linestyle=SEASON_LINESTYLES[sname],
            marker=SEASON_MARKERS[sname], ms=6.5, lw=2.2, label=SEASON_SHORT[sname], zorder=4,
        )
        ax_e.fill_between(layers_x, m_l - sd_l, m_l + sd_l, color=col, alpha=0.11, lw=0.0, zorder=3)
    ax_e.text(6.5, 22.5, "CNN 5×5 RF (≤45 km)", ha="center", va="center", fontsize=FONT_PT, fontweight="bold", color="#000000")
    ax_e.text(12.2, 112.0, "Uniform (148.9 km)", ha="right", va="top", fontsize=FONT_PT, color="#000000")
    ax_e.annotate("", xy=(11.3, 148.0), xytext=(11.3, 115.0), arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.3})
    ax_e.set_xlim(0.5, 12.5)
    ax_e.set_ylim(0.0, 185.0)
    ax_e.set_xticks([1, 3, 5, 7, 9, 11])
    ax_e.set_yticks([0, 45, 90, 135, 180])
    ax_e.tick_params(labelsize=FONT_PT, pad=4)
    ax_e.set_xlabel("ViT Encoder Layer", fontsize=FONT_PT, color="#000000", labelpad=5)
    ax_e.set_ylabel("Attention Distance (km)", fontsize=FONT_PT, color="#000000", labelpad=6)
    ax_e.set_title("(e) Layer-Wise Attention Distance (383 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)
    ax_e.grid(True, linestyle=":", linewidth=0.8, color="#AAAAAA", alpha=0.7)
    leg_e = ax_e.legend(
        loc="center left", bbox_to_anchor=(0.02, 0.56), ncol=2, frameon=True,
        facecolor="#FFFFFF", edgecolor="#000000", fontsize=FONT_PT,
        handlelength=1.4, columnspacing=0.6, handletextpad=0.35, borderpad=0.25,
    )
    leg_e.get_frame().set_linewidth(0.9)

    daily_nonadj = (p2p_rollout_15.astype(np.float64) * mask_non_adj[None, :, :]).sum(axis=-1).mean(axis=-1) * 100.0
    box_data = [daily_nonadj[seasons_15 == s] for s in SEASON_ORDER]
    bp = ax_f.boxplot(
        box_data,
        positions=np.arange(1, 5),
        widths=0.45,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 4.5, "markerfacecolor": "#000000", "markeredgecolor": "#000000", "alpha": 0.45},
        medianprops={"color": "#000000", "linewidth": 2.2},
        whiskerprops={"color": "#000000", "linewidth": 1.4},
        capprops={"color": "#000000", "linewidth": 1.4},
        boxprops={"edgecolor": "#000000", "linewidth": 1.4},
    )
    for patch, sname in zip(bp["boxes"], SEASON_ORDER):
        patch.set_facecolor(SEASON_COLORS[sname])
        patch.set_alpha(0.35)
    ax_f.axhline(88.18, color="#555555", linestyle="-.", linewidth=1.2, zorder=1)
    ax_f.text(
        0.52, 87.15, "Uniform: 88.2%", ha="left", va="bottom", fontsize=FONT_PT, color="#000000",
        bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
    )
    for idx_s, arr_s in enumerate(box_data, start=1):
        ax_f.text(idx_s, 90.42, f"{arr_s.mean():.1f}%", ha="center", va="bottom", fontsize=FONT_PT, fontweight="bold", color="#000000")
    ax_f.set_xlim(0.45, 4.55)
    ax_f.set_ylim(87.0, 91.15)
    ax_f.set_xticks([1, 2, 3, 4])
    ax_f.set_xticklabels([SEASON_SHORT[s] for s in SEASON_ORDER], fontsize=FONT_PT, color="#000000")
    ax_f.set_yticks([88, 89, 90])
    ax_f.tick_params(labelsize=FONT_PT, pad=4)
    ax_f.set_xlabel("Season (2022–2023)", fontsize=FONT_PT, color="#000000", labelpad=5)
    ax_f.set_ylabel("Beyond-RF Share (%)", fontsize=FONT_PT, color="#000000", labelpad=6)
    ax_f.set_title("(f) Daily Beyond-RF (≥72 km) Share (383 d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)
    ax_f.grid(True, axis="y", linestyle=":", linewidth=0.8, color="#AAAAAA", alpha=0.7)

    save_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = save_stem.with_suffix(".png")
    pdf_path = save_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, dpi=600, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved attention diagnostic panels -> {png_path} & {pdf_path}")


def write_attention_tables_md(
    out_path: Path,
    p10_cv: Dict[str, object],
    temporal_split: Dict[str, Dict[str, object]],
    exp_dir_label: str,
    cnn_dir_label: str,
    attn_stats_rows: List[Dict[str, object]],
    per_layer_rows: List[Dict[str, object]],
    dist_bins_info: List[Dict[str, object]],
    rows_last15: List[Dict[str, object]],
    rows_strict_test: List[Dict[str, object]],
) -> None:
    """Write comprehensive quantitative Markdown tables derived dynamically from the loaded checkpoint split."""
    tr_s = temporal_split["train"]
    va_s = temporal_split["val"]
    te_s = temporal_split["test"]
    l15_s = temporal_split["last15_eval"]
    st_s = temporal_split["strict_test_eval"]
    cfg_r = temporal_split["configured_ratios"]
    cv_line = (
        f"| Pixel-Wise Verification Diff | `mean_abs_diff = {p10_cv['pixel_mean_abs_diff']}`, "
        f"`max_abs_diff = {p10_cv['pixel_max_abs_diff']}` |"
        if p10_cv["cross_validated_against_patch10_tif"]
        else "| Pixel-Wise Verification Diff | Skipped (derived directly from SMAP GeoTIFF transform/CRS) |"
    )
    band_line = (
        f"| Matched SMAP Band / Date | Band `{p10_cv['matched_smap_band_1based']}` "
        f"(0-based `{p10_cv['matched_smap_day_index_0based']}`, `{p10_cv['matched_date']}`) |"
        if p10_cv["cross_validated_against_patch10_tif"]
        else "| Matched SMAP Band / Date | N/A (optional `sm280patch10.tif` not supplied) |"
    )
    ref_file = p10_cv["file"] if p10_cv["file"] else "Derived from SMAP_SM_1723_9km.tif"

    lines: List[str] = [
        "# Quantitative Diagnostic Tables: Full-Season Attention & Accuracy Comparison (Zero Cherry-Picking)",
        "",
        f"- **Evaluated Models**: `GRU-ViT` (`{exp_dir_label}/checkpoints/best_model.pth`) vs. strict 5×5 receptive-field `CNN-5×5` (`{cnn_dir_label}/checkpoints/best_model.pth`), both trained on identical 11-channel pure-covariate inputs (zero SM input leakage).",
        f"- **Temporal Split (loaded from checkpoint `resolved_config.json`)**: configured ratios `{cfg_r['train']*100:.0f}% / {cfg_r['val']*100:.0f}% / {cfg_r['test']*100:.0f}%` — Train `{tr_s['start_date']}` to `{tr_s['end_date']}` ({tr_s['days']} days, {tr_s['pct']:.1f}%); Validation (early-stopping only) `{va_s['start_date']}` to `{va_s['end_date']}` ({va_s['days']} days, {va_s['pct']:.1f}%); Test `{te_s['start_date']}` to `{te_s['end_date']}` ({te_s['days']} days, {te_s['pct']:.1f}%). Full-season aggregation below evaluates **100% of all {l15_s['days']} days** in the withheld last-15% period (`{l15_s['start_date']}` to `{l15_s['end_date']}`, 4 complete seasons, zero training overlap) and also reports the checkpoint test split breakdown (Table A4, `{st_s['start_date']}` to `{st_s['end_date']}`, {st_s['days']} days).",
        "",
        "---",
        "",
        "## Table A1. Geometric Metadata and Optional Cross-Validation of Patch10",
        "",
        "| Verification Item | Value |",
        "| :--- | :--- |",
        f"| Reference File | `{ref_file}` |",
        f"| CRS & Shape | `{p10_cv['crs']}`, `{p10_cv['shape'][0]} × {p10_cv['shape'][1]}` |",
        f"| Exact Grid Slice in `SMAP_SM_1723_9km.tif` | `row [{p10_cv['grid_rows'][0]}:{p10_cv['grid_rows'][1]}], col [{p10_cv['grid_cols'][0]}:{p10_cv['grid_cols'][1]}]` |",
        f"| Outer Bounds (WGS84) | `{p10_cv['outer_bounds_wgs84']['lon_min']:.4f}°E–{p10_cv['outer_bounds_wgs84']['lon_max']:.4f}°E`, `{p10_cv['outer_bounds_wgs84']['lat_min']:.4f}°N–{p10_cv['outer_bounds_wgs84']['lat_max']:.4f}°N` |",
        f"| Pixel-Center Extent (WGS84) | `{p10_cv['pixel_center_wgs84']['lon_min']:.4f}°E–{p10_cv['pixel_center_wgs84']['lon_max']:.4f}°E`, `{p10_cv['pixel_center_wgs84']['lat_min']:.4f}°N–{p10_cv['pixel_center_wgs84']['lat_max']:.4f}°N` |",
        f"| Grid Resolution & CNN 5×5 RF | `9.0 km × 9.0 km` per pixel (CNN 5×5 RF: half-width `22.5 km`, full width `45.0 km`; non-adjacent patches `≥72.0 km`) |",
        band_line,
        cv_line,
        f"| Native Alignment with `stride=16` ViT Window | `{p10_cv['aligned_with_stride16_sliding_window']}` |",
        "",
        "---",
        "",
        f"## Table A2. Whole-Window (All 64 Query Patches × All {l15_s['days']} Days) ViT Attention Rollout Statistics (9-km Grid)",
        "",
        "| Season | Days | Mean Precip (mm/d) | Beyond-CNN-RF Share (≥72 km, %) | Non-Self Share (%) | Mean Attn Dist (9-km Grid, km) | Peak Rollout Weight (r,c) | Inter-Day SD | r(Mean Attn, Mean P) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for r in attn_stats_rows:
        lines.append(
            f"| {r['season']} | {r['days']} | {r['precip_mean_mm']:.2f} | "
            f"{r['non_adj_gt_rf_mean_pct']:.2f} ± {r['non_adj_gt_rf_std_pct']:.2f} | "
            f"{r['non_self_mean_pct']:.2f} | "
            f"{r['attn_dist_9km_mean_km']:.1f} ± {r['attn_dist_9km_std_km']:.1f} | "
            f"{r['peak_rollout_weight']:.4f} {r['peak_rollout_rc']} | "
            f"{r['interday_sd_mean']:.4f} | {r['corr_mean_attn_precip']:+.3f} |"
        )
    lines.extend(
        [
            "",
            "> **Reference Baselines (9-km Grid)**: Uniform 64-patch attention yields `Beyond-CNN-RF (≥72 km) = 88.18%`, `Non-Self = 98.44%`, `Mean Distance = 148.9 km`. Strict CNN-5×5 allocates **0.00%** weight beyond `45.0 km` (5×5 receptive field width; half-width `22.5 km`).",
            "",
            "---",
            "",
            f"## Table A3. Full-Season Quantitative Comparison on Withheld Last 15% (`{l15_s['start_date']}` to `{l15_s['end_date']}`, {l15_s['days']} Days)",
            "",
            "| Scope | Season (Days) | Pooled CNN R / RMSE | Pooled GRU-ViT R / RMSE (ubRMSE) | RMSE Change | Daily CNN R (Mean±SD) | Daily GRU-ViT R (Mean±SD) | Daily R Win | Daily CNN RMSE (Mean±SD) | Daily GRU-ViT RMSE (Mean±SD) | Daily RMSE Win | Pixel ΔMAE > 0 |",
            "| :--- | :--- | :---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: | ---: | ---: |",
        ]
    )
    for r in rows_last15:
        lines.append(
            f"| {r['scope']} | {r['season']} ({r['days']}d) | "
            f"{r['pooled_cnn_R']:.3f} / {r['pooled_cnn_RMSE']:.4f} | "
            f"**{r['pooled_vit_R']:.3f}** / {r['pooled_vit_RMSE']:.4f} ({r['pooled_vit_ubRMSE']:.4f}) | "
            f"{-r['rmse_reduction_pct']:+.1f}% | "
            f"{r['daily_cnn_R_mean']:.3f}±{r['daily_cnn_R_std']:.3f} | "
            f"**{r['daily_vit_R_mean']:.3f}±{r['daily_vit_R_std']:.3f}** | "
            f"**{r['daily_R_win_pct']:.1f}%** | "
            f"{r['daily_cnn_RMSE_mean']:.4f}±{r['daily_cnn_RMSE_std']:.4f} | "
            f"{r['daily_vit_RMSE_mean']:.4f}±{r['daily_vit_RMSE_std']:.4f} | "
            f"{r['daily_RMSE_win_pct']:.1f}% | "
            f"{r['pixel_dMAE_improved_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Table A4. Companion Four-Season Comparison on Checkpoint Test Split (`{st_s['start_date']}` to `{st_s['end_date']}`, {st_s['days']} Days)",
            "",
            "| Scope | Season (Days) | Pooled CNN R / RMSE | Pooled GRU-ViT R / RMSE (ubRMSE) | RMSE Change | Daily R Win | Daily RMSE Win | Pixel ΔMAE > 0 |",
            "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in rows_strict_test:
        lines.append(
            f"| {r['scope']} | {r['season']} ({r['days']}d) | "
            f"{r['pooled_cnn_R']:.3f} / {r['pooled_cnn_RMSE']:.4f} | "
            f"**{r['pooled_vit_R']:.3f}** / {r['pooled_vit_RMSE']:.4f} ({r['pooled_vit_ubRMSE']:.4f}) | "
            f"{-r['rmse_reduction_pct']:+.1f}% | "
            f"**{r['daily_R_win_pct']:.1f}%** | "
            f"{r['daily_RMSE_win_pct']:.1f}% | "
            f"{r['pixel_dMAE_improved_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Table A5. Pairwise Attention Rollout Weight by Distance Bin (9-km Grid, All {l15_s['days']} Days, vs. Uniform `0.01563`)",
            "",
            "| Distance Bin (km) | Bin Center (km) | Patch Pairs | DJF Mean ± SD | MAM Mean ± SD | JJA Mean ± SD | SON Mean ± SD |",
            "| :--- | ---: | ---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for b in dist_bins_info:
        lines.append(
            f"| {b['bin_label']} | {b['center_km']:.1f} | {b['num_pairs']} | "
            f"{b['DJF_mean']:.4f} ± {b['DJF_sd']:.4f} | "
            f"{b['MAM_mean']:.4f} ± {b['MAM_sd']:.4f} | "
            f"{b['JJA_mean']:.4f} ± {b['JJA_sd']:.4f} | "
            f"{b['SON_mean']:.4f} ± {b['SON_sd']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Table A6. Per-Layer ViT Attention Distance (Layers 1–12, 9-km Grid, All {l15_s['days']} Days, All 64 Query Patches)",
            "",
            "| Encoder Layer | Mean Attn Dist (9-km Grid, km) | Beyond-CNN-RF Share (≥72 km, %) |",
            "| :---: | :---: | :---: |",
        ]
    )
    for lr in per_layer_rows:
        lines.append(
            f"| Layer {lr['layer']} | {lr['dist_9km_mean_km']:.1f} ± {lr['dist_9km_std_km']:.1f} | "
            f"{lr['non_adj_gt_rf_mean_pct']:.2f} ± {lr['non_adj_gt_rf_std_pct']:.2f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved attention quantitative tables -> {out_path}")


def _check_required_artifacts(exp_dir: Path, cnn_dir: Path) -> None:
    required = [
        exp_dir / "checkpoints" / "resolved_config.json",
        exp_dir / "checkpoints" / "preprocessor.pkl",
        exp_dir / "checkpoints" / "best_model.pth",
        exp_dir / "predictions" / "Prediction_Validation_SM.tif",
        exp_dir / "predictions" / "Prediction_Test_SM.tif",
        cnn_dir / "predictions" / "Prediction_Validation_SM.tif",
        cnn_dir / "predictions" / "Prediction_Test_SM.tif",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        missing_list = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            "Missing required model checkpoint or prediction GeoTIFF files:\n"
            f"  - {missing_list}\n"
            "Please generate them first:\n"
            "  python scripts/train.py --config configs/exp2_doy_reg.yaml\n"
            "  python scripts/predict.py --config configs/exp2_doy_reg.yaml --splits val test --skip-specific-dates\n"
            "  python scripts/train.py --config configs/cnn_5x5.yaml\n"
            "  python scripts/predict.py --config configs/cnn_5x5.yaml --splits val test --skip-specific-dates"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 100% full-season aggregated ViT attention comparison experiment (Fig. 3).")
    parser.add_argument("--exp-dir", type=str, default="outputs/exp2_doy_reg", help="GRU-ViT output directory containing checkpoints/ and predictions/.")
    parser.add_argument("--cnn-dir", type=str, default="outputs/cnn_5x5", help="CNN-5x5 output directory containing predictions/.")
    parser.add_argument(
        "--patch10-tif",
        type=str,
        default="data/sm280patch10.tif",
        help="Optional GeoTIFF for pixel-level Patch10 cross-validation (skipped if absent).",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/attention_experiment")
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse cached 383-day arrays in <output-dir>/_plot_cache.npz for fast figure re-rendering.",
    )
    args = parser.parse_args()
    out_dir = (PROJECT_ROOT / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = out_dir / "_plot_cache.npz"
    summary_json = out_dir / "attention_experiment_summary.json"

    if args.use_cache and cache_npz.exists() and summary_json.exists():
        print(f"Fast re-rendering from cache: {cache_npz}")
        c = np.load(cache_npz, allow_pickle=True)
        meta = json.loads(summary_json.read_text(encoding="utf-8"))
        render_fig3_seasonal(
            precip_15=c["precip_15"],
            p2p_rollout_15=c["p2p_15"],
            cnn_p10_15=c["cnn_p10_15"],
            vit_p10_15=c["vit_p10_15"],
            smap_p10_15=c["smap_p10_15"],
            seasons_15=c["seasons_15"],
            dist_9km=c["dist_9km"],
            mask_non_adj=c["mask_non_adj"],
            bounds_wgs84=meta["patch10_cross_validation"]["outer_bounds_wgs84"],
            seasonal_rows_15=meta["seasonal_metrics_last15"],
            dist_bins_info=meta["attention_distance_profile_by_bin"],
            save_stem=out_dir / "Fig3_attention_seasonal",
        )
        render_attention_diagnostics(
            precip_15=c["precip_15"],
            p2p_rollout_15=c["p2p_15"],
            layer_dist_km=c["layer_dist_9km"],
            cnn_p10_15=c["cnn_p10_15"],
            vit_p10_15=c["vit_p10_15"],
            smap_p10_15=c["smap_p10_15"],
            seasons_15=c["seasons_15"],
            dist_9km=c["dist_9km"],
            mask_non_adj=c["mask_non_adj"],
            bounds_wgs84=meta["patch10_cross_validation"]["outer_bounds_wgs84"],
            seasonal_rows_15=meta["seasonal_metrics_last15"],
            save_stem=out_dir / "attention_diagnostic_panels",
        )
        return

    exp_dir = Path(args.exp_dir) if Path(args.exp_dir).is_absolute() else (PROJECT_ROOT / args.exp_dir)
    cnn_dir = Path(args.cnn_dir) if Path(args.cnn_dir).is_absolute() else (PROJECT_ROOT / args.cnn_dir)
    patch10_tif = Path(args.patch10_tif) if Path(args.patch10_tif).is_absolute() else (PROJECT_ROOT / args.patch10_tif)
    _check_required_artifacts(exp_dir, cnn_dir)

    # 1. Patch10 geometry and optional pixel-level cross-validation
    print("\n[1/6] Resolving Patch10 geometry (with optional sm280patch10.tif cross-validation)...")
    p10_cv = cross_validate_patch10(
        patch10_path=patch10_tif,
        smap_path=PROJECT_ROOT / "data" / "SMAP_SM_1723_9km.tif",
        lon_path=PROJECT_ROOT / "data" / "lon.tif",
        lat_path=PROJECT_ROOT / "data" / "lat.tif",
    )

    # 2. Load GRU-ViT model and prepared data
    print("\n[2/6] Loading GRU-ViT model and full raster dataset...")
    cfg = load_config(exp_dir / "checkpoints" / "resolved_config.json")
    cfg.data.data_dir = str(PROJECT_ROOT / cfg.data.data_dir)
    if abs(cfg.data.train_ratio - 0.7) > 1e-6 or abs(cfg.data.val_ratio - 0.15) > 1e-6:
        test_ratio = max(0.0, 1.0 - cfg.data.train_ratio - cfg.data.val_ratio)
        print(
            f"  WARNING: Checkpoint resolved_config.json uses split "
            f"{cfg.data.train_ratio:.2f}/{cfg.data.val_ratio:.2f}/{test_ratio:.2f}, "
            f"which differs from current configs/*.yaml default 0.70/0.15/0.15. "
            f"Tables will accurately report the checkpoint's recorded split."
        )
    preprocessor = DataPreprocessor.load(exp_dir / "checkpoints" / "preprocessor.pkl")
    prepared = prepare_data(cfg, preprocessor=preprocessor)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device)
    load_model_weights(model, exp_dir / "checkpoints" / "best_model.pth", device)

    # 3. Load SMAP, Precip, and official Val+Test predictions for CNN-5x5 and GRU-ViT
    print("\n[3/6] Computing full-season accuracy statistics (Zero Cherry-Picking)...")
    smap_full = prepared.sm_target_raw[:, 0, :, :]
    with rasterio.open(PROJECT_ROOT / "data" / "CHIRPS_Precip_1723_9km.tif") as src:
        precip_p10_all = src.read()[:, PATCH10_R0:PATCH10_R1, PATCH10_C0:PATCH10_C1].astype(np.float32)

    vit_hold, hold_days = load_heldout_predictions(exp_dir / "predictions")
    cnn_hold, cnn_days = load_heldout_predictions(cnn_dir / "predictions")
    assert np.array_equal(hold_days, cnn_days)
    smap_hold = smap_full[hold_days]

    last15_start = cfg.data.num_timesteps - int(round(cfg.data.num_timesteps * 0.15))
    strict_test_start = int(prepared.test_indices[0])
    mask_last15 = hold_days >= last15_start
    mask_strict_test = hold_days >= strict_test_start
    temporal_split = summarize_temporal_split(cfg, prepared, hold_days, mask_last15, mask_strict_test)

    rows_last15, _ = build_seasonal_metrics_rows(cnn_hold, vit_hold, smap_hold, hold_days, mask_last15, cfg.data.start_date)
    rows_strict_test, _ = build_seasonal_metrics_rows(cnn_hold, vit_hold, smap_hold, hold_days, mask_strict_test, cfg.data.start_date)
    save_csv(rows_last15, out_dir / "seasonal_metrics_last15.csv")
    save_csv(rows_strict_test, out_dir / "seasonal_metrics_strict_test.csv")

    # 4. Build patch-pair distance geometry (exact 9-km grid spacing) & extract real Attention Rollout on ALL 383 days
    print("\n[4/6] Extracting real 12-layer Attention Rollout & per-layer distances (9-km grid) on ALL 383 days...")
    pr = np.repeat(np.arange(8), 8)
    pc = np.tile(np.arange(8), 8)
    cheb_patch = np.maximum(np.abs(pr[:, None] - pr[None, :]), np.abs(pc[:, None] - pc[None, :]))
    dist_9km = np.hypot((pr[:, None] - pr[None, :]) * 4.0, (pc[:, None] - pc[None, :]) * 4.0) * 9.0
    mask_non_self = cheb_patch >= 1
    mask_non_adj = cheb_patch >= 2

    days_15 = hold_days[mask_last15]
    base = datetime.date.fromisoformat(cfg.data.start_date)
    seasons_15 = np.array([season_of_month((base + datetime.timedelta(days=int(d))).month) for d in days_15])

    attn_out = extract_all_days_attention(
        model=model,
        all_inputs_scaled=prepared.all_inputs_scaled,
        days=days_15,
        sequence_length=cfg.model.sequence_length,
        dist_geo_km=dist_9km,
        mask_non_adj=mask_non_adj,
        device=device,
        batch_size=32,
    )
    p2p_15 = attn_out["p2p_rollout"]  # (383, 64, 64)
    layer_dist_9km = attn_out["layer_dist_km"]  # (383, 12) in 9-km grid units
    layer_nonadj_15 = attn_out["layer_nonadj_frac"]  # (383, 12)
    print(f"  Verified Softmax row sums across all 383d x 12 layers: {attn_out['softmax_rowsum_minmax'].tolist()}")

    # 5. Compute whole-window distance stats, distance-binned profiles (9-km grid), and per-layer tables
    print("\n[5/6] Aggregating whole-window 9-km distance & layer profiles...")
    precip_15 = precip_p10_all[days_15]
    cnn_p10_15 = cnn_hold[mask_last15][:, PATCH10_R0:PATCH10_R1, PATCH10_C0:PATCH10_C1]
    vit_p10_15 = vit_hold[mask_last15][:, PATCH10_R0:PATCH10_R1, PATCH10_C0:PATCH10_C1]
    smap_p10_15 = smap_hold[mask_last15][:, PATCH10_R0:PATCH10_R1, PATCH10_C0:PATCH10_C1]

    p2p_f64 = p2p_15.astype(np.float64)
    daily_non_adj = (p2p_f64 * mask_non_adj[None, :, :]).sum(axis=-1).mean(axis=-1) * 100.0
    daily_non_self = (p2p_f64 * mask_non_self[None, :, :]).sum(axis=-1).mean(axis=-1) * 100.0
    daily_dist_9km = (p2p_f64 * dist_9km[None, :, :]).sum(axis=-1).mean(axis=-1)
    a_daily_8x8 = p2p_f64.mean(axis=1).reshape(-1, 8, 8)

    attn_stats_rows: List[Dict[str, object]] = []
    for sname in SEASON_ORDER + ["All"]:
        sm = np.ones(len(days_15), dtype=bool) if sname == "All" else (seasons_15 == sname)
        a_mean = a_daily_8x8[sm].mean(axis=0)
        a_sd = a_daily_8x8[sm].std(axis=0)
        p_mean = precip_15[sm].mean(axis=0)
        p_mean_8 = p_mean.reshape(8, 4, 8, 4).mean(axis=(1, 3))
        top_rc = np.unravel_index(int(np.argmax(a_mean)), (8, 8))
        attn_stats_rows.append(
            {
                "season": sname,
                "days": int(sm.sum()),
                "precip_mean_mm": round(float(p_mean.mean()), 3),
                "precip_max_mm": round(float(p_mean.max()), 3),
                "non_adj_gt_rf_mean_pct": round(float(daily_non_adj[sm].mean()), 2),
                "non_adj_gt_rf_std_pct": round(float(daily_non_adj[sm].std()), 2),
                "non_self_mean_pct": round(float(daily_non_self[sm].mean()), 2),
                "attn_dist_9km_mean_km": round(float(daily_dist_9km[sm].mean()), 2),
                "attn_dist_9km_std_km": round(float(daily_dist_9km[sm].std()), 2),
                "peak_rollout_weight": round(float(a_mean.max()), 4),
                "peak_rollout_rc": f"({top_rc[0]},{top_rc[1]})",
                "interday_sd_mean": round(float(a_sd.mean()), 4),
                "corr_mean_attn_precip": round(float(np.corrcoef(a_mean.ravel(), p_mean_8.ravel())[0, 1]), 4),
            }
        )
    save_csv(attn_stats_rows, out_dir / "attention_distance_stats.csv")

    # Distance-binned pairwise attention curve on exact 9-km grid (0 to 356.4 km)
    bin_defs = [
        ("0 (Self)", 0.0, 1.0),
        ("1–45", 1.0, 45.0),
        ("45–85", 45.0, 85.0),
        ("85–125", 85.0, 125.0),
        ("125–165", 125.0, 165.0),
        ("165–205", 165.0, 205.0),
        ("205–245", 205.0, 245.0),
        ("245–290", 245.0, 290.0),
        ("290–360", 290.0, 365.0),
    ]
    dist_bins_info: List[Dict[str, object]] = []
    for blbl, lo, hi in bin_defs:
        bmask = (dist_9km >= lo) & (dist_9km < hi)
        n_pairs = int(bmask.sum())
        center_km = float(dist_9km[bmask].mean())
        entry: Dict[str, object] = {
            "bin_label": blbl,
            "center_km": round(center_km, 2),
            "num_pairs": n_pairs,
        }
        daily_bin_w = p2p_f64[:, bmask].mean(axis=1)
        for sname in SEASON_ORDER:
            sm = seasons_15 == sname
            sc = SEASON_SHORT[sname]
            entry[f"{sc}_mean"] = round(float(daily_bin_w[sm].mean()), 5)
            entry[f"{sc}_sd"] = round(float(daily_bin_w[sm].std()), 5)
        dist_bins_info.append(entry)
    save_csv(dist_bins_info, out_dir / "attention_distance_profile_by_bin.csv")

    per_layer_rows: List[Dict[str, object]] = []
    for l_idx in range(layer_dist_9km.shape[1]):
        per_layer_rows.append(
            {
                "layer": l_idx + 1,
                "dist_9km_mean_km": round(float(layer_dist_9km[:, l_idx].mean()), 2),
                "dist_9km_std_km": round(float(layer_dist_9km[:, l_idx].std()), 2),
                "non_adj_gt_rf_mean_pct": round(float(layer_nonadj_15[:, l_idx].mean() * 100.0), 2),
                "non_adj_gt_rf_std_pct": round(float(layer_nonadj_15[:, l_idx].std() * 100.0), 2),
            }
        )
    save_csv(per_layer_rows, out_dir / "per_layer_attention_distance.csv")

    # Save compact plot cache for fast typography/layout iteration
    np.savez_compressed(
        cache_npz,
        precip_15=precip_15,
        p2p_15=p2p_15,
        layer_dist_9km=layer_dist_9km,
        cnn_p10_15=cnn_p10_15,
        vit_p10_15=vit_p10_15,
        smap_p10_15=smap_p10_15,
        seasons_15=seasons_15,
        dist_9km=dist_9km,
        mask_non_adj=mask_non_adj,
    )

    # 6. Render publication-grade Fig. 3, diagnostic panels, and quantitative tables Markdown
    print("\n[6/6] Rendering publication-grade Fig. 3, diagnostic panels, and quantitative tables...")
    render_fig3_seasonal(
        precip_15=precip_15,
        p2p_rollout_15=p2p_15,
        cnn_p10_15=cnn_p10_15,
        vit_p10_15=vit_p10_15,
        smap_p10_15=smap_p10_15,
        seasons_15=seasons_15,
        dist_9km=dist_9km,
        mask_non_adj=mask_non_adj,
        bounds_wgs84=p10_cv["outer_bounds_wgs84"],
        seasonal_rows_15=rows_last15,
        dist_bins_info=dist_bins_info,
        save_stem=out_dir / "Fig3_attention_seasonal",
    )

    render_attention_diagnostics(
        precip_15=precip_15,
        p2p_rollout_15=p2p_15,
        layer_dist_km=layer_dist_9km,
        cnn_p10_15=cnn_p10_15,
        vit_p10_15=vit_p10_15,
        smap_p10_15=smap_p10_15,
        seasons_15=seasons_15,
        dist_9km=dist_9km,
        mask_non_adj=mask_non_adj,
        bounds_wgs84=p10_cv["outer_bounds_wgs84"],
        seasonal_rows_15=rows_last15,
        save_stem=out_dir / "attention_diagnostic_panels",
    )

    write_attention_tables_md(
        out_path=out_dir / "ATTENTION_QUANTITATIVE_TABLES.md",
        p10_cv=p10_cv,
        temporal_split=temporal_split,
        exp_dir_label=args.exp_dir,
        cnn_dir_label=args.cnn_dir,
        attn_stats_rows=attn_stats_rows,
        per_layer_rows=per_layer_rows,
        dist_bins_info=dist_bins_info,
        rows_last15=rows_last15,
        rows_strict_test=rows_strict_test,
    )

    summary = {
        "experiment_design": f"100% full-season aggregation across all {len(days_15)} withheld days (zero cherry-picked days, zero cherry-picked query patches)",
        "temporal_split": temporal_split,
        "patch10_cross_validation": p10_cv,
        "softmax_rowsum_verification": attn_out["softmax_rowsum_minmax"].tolist(),
        "attention_distance_stats": attn_stats_rows,
        "attention_distance_profile_by_bin": dist_bins_info,
        "per_layer_attention_distance": per_layer_rows,
        "seasonal_metrics_last15": rows_last15,
        "seasonal_metrics_strict_test": rows_strict_test,
    }
    (out_dir / "attention_experiment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved JSON summary -> {out_dir / 'attention_experiment_summary.json'}")


if __name__ == "__main__":
    main()
