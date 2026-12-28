# -*- coding: utf-8 -*-
"""
Error energy decomposition (MSE = Bias^2 + ubRMSE^2) and station representativeness analysis.

Two independent modules aligned with the manuscript structure:
  - Module A (local Loess Plateau NMSEPL 7 stations):
      1. Training-set residual variance decomposition (SS_total = SS_between + SS_within);
      2. 7-fold LOSO per-station MSE = Bias^2 + ubRMSE^2 decomposition;
      3. Adjacent 9-km pixel heterogeneity calibration (Ansai FTG vs. Ansai ZFG);
      4. Exports `local_loso_error_decomposition.(png|svg)`.
  - Module B (external cross-network 10-cm validation: MAQU & SONTE-China):
      1. MSE = Bias^2 + ubRMSE^2 decomposition for MAQU (12 stations) & SONTE-China (10 probes / 1 pixel);
      2. Monthly sub-pixel variability analysis on SONTE-China (mean vs. spatial SD);
      3. Single-probe representativeness error vs. 10-probe pixel mean;
      4. Exports `external_error_decomposition_subpixel.(png|svg)`.
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_DATA = PROJECT_ROOT / "data" / "stage2_rl" / "local_station_pairs.xlsx"
DEFAULT_RL_DIR = PROJECT_ROOT / "outputs" / "stage2_rl" / "benchmark"
DEFAULT_EXTERNAL_DATA = PROJECT_ROOT / "data" / "stage2_rl" / "matched_10cm_all_models.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "stage2_rl" / "representativeness"

STATION_META = {
    "神木站六道沟": {"en": "Shenmu (LDG)", "short": "Shenmu", "pixel": "(48,119)", "zone": "Central-Northern Semiarid", "order": 1},
    "米脂站远志山": {"en": "Mizhi (YZS)", "short": "Mizhi", "pixel": "(65,115)", "zone": "Central-Northern Semiarid", "order": 2},
    "延安庙沟": {"en": "Yan'an (MG)", "short": "Yan'an", "pixel": "(79,87)", "zone": "Central-Northern Semiarid", "order": 3},
    "安塞站方塌沟": {"en": "Ansai (FTG)", "short": "Ansai-FTG", "pixel": "(79,105)", "zone": "Central-Northern Semiarid", "order": 4},
    "安塞站纸坊沟": {"en": "Ansai (ZFG)", "short": "Ansai-ZFG", "pixel": "(80,104)", "zone": "Central-Northern Semiarid", "order": 5},
    "固原站火岔湾": {"en": "Guyuan (HCW)", "short": "Guyuan", "pixel": "(93,67)", "zone": "Central-Northern Semiarid", "order": 6},
    "长武": {"en": "Changwu (CW)", "short": "Changwu*", "pixel": "(104,84)", "zone": "Wetter Southern Margin", "order": 7},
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


def decompose_mse_row(rmse: float, bias: float, ubrmse: float):
    """Exact error energy decomposition: MSE = Bias^2 + ubRMSE^2."""
    mse = float(rmse ** 2)
    b2 = float(bias ** 2)
    u2 = float(ubrmse ** 2)
    denom = b2 + u2 if (b2 + u2) > 0 else np.nan
    b2_pct = 100.0 * b2 / denom if np.isfinite(denom) else np.nan
    u2_pct = 100.0 * u2 / denom if np.isfinite(denom) else np.nan
    return mse, b2, u2, b2_pct, u2_pct


def run_module_a_local(local_xlsx: Path, rl_dir: Path, out_dir: Path):
    print("\n" + "=" * 72)
    print("Module A: Local Loess Plateau NMSEPL 7-station error decomposition")
    print("=" * 72)

    df_loc = pd.read_excel(local_xlsx)
    df_loc["站点"] = df_loc["站点"].astype(str).str.strip()
    df_loc["日期"] = pd.to_datetime(df_loc["日期"])

    # A1. Residual variance decomposition (SS_total = SS_between + SS_within)
    var_rows = []
    for base_name, col in [("GRU-ViT", "GRU-VIT"), ("SMAP", "SMAP")]:
        res = df_loc["stationSM"].to_numpy() - df_loc[col].to_numpy()
        grand_mean = float(np.mean(res))
        ss_total = float(np.sum((res - grand_mean) ** 2))

        site_means = df_loc.assign(_res=res).groupby("站点")["_res"].transform("mean").to_numpy()
        ss_between = float(np.sum((site_means - grand_mean) ** 2))
        ss_within = float(np.sum((res - site_means) ** 2))

        n = len(res)
        k = df_loc["站点"].nunique()
        var_rows.append({
            "Residual_Target": f"InSitu_10cm - {base_name}",
            "N_Samples": n,
            "N_Stations": k,
            "Grand_Mean_Residual": grand_mean,
            "Total_SD": float(np.std(res, ddof=1)),
            "SS_Total": ss_total,
            "SS_Between_Station": ss_between,
            "SS_Within_Station": ss_within,
            "Between_Station_Share_Pct": 100.0 * ss_between / ss_total,
            "Within_Station_Share_Pct": 100.0 * ss_within / ss_total,
            "Between_Station_RMS": float(np.sqrt(ss_between / n)),
            "Within_Station_RMS": float(np.sqrt(ss_within / n)),
        })
    df_var = pd.DataFrame(var_rows)
    df_var.to_csv(out_dir / "part1_local_variance_decomposition.csv", index=False, encoding="utf-8-sig")
    print("\n[A1] Training residual SS decomposition (SS_total = SS_between + SS_within):")
    print(df_var[["Residual_Target", "Grand_Mean_Residual", "Total_SD", "Between_Station_Share_Pct", "Within_Station_Share_Pct"]].round(4).to_string(index=False))

    # A2. 7-fold LOSO per-station MSE = Bias^2 + ubRMSE^2 decomposition
    df_loso = pd.read_csv(rl_dir / "local_loso_by_station.csv")
    obs_stats = df_loc.groupby("站点").agg(
        Obs_Mean=("stationSM", "mean"),
        Obs_SD=("stationSM", "std"),
        LandCover=("土地覆盖类型", "first"),
        Lon=("经度", "first"),
        Lat=("纬度", "first"),
    ).reset_index().rename(columns={"站点": "station"})

    keep_pairs = [
        ("No_RL_All216", "SMAP"),
        ("No_RL_All216", "GRU-ViT"),
        ("LOSO_7fold", "SMAP-RL"),
        ("LOSO_7fold", "GRU-ViT-RL"),
    ]
    sub = df_loso[df_loso.apply(lambda r: (r["scheme"], r["model"]) in keep_pairs, axis=1)].copy()
    sub = sub.merge(obs_stats, on="station", how="left")

    decomp_rows = []
    smap_base = sub[(sub["scheme"] == "No_RL_All216") & (sub["model"] == "SMAP")].set_index("station")

    for _, r in sub.iterrows():
        st = r["station"]
        meta = STATION_META[st]
        mse, b2, u2, b2_pct, u2_pct = decompose_mse_row(r["RMSE"], r["Bias"], r["ubRMSE"])
        sm_r = float(smap_base.loc[st, "R"])
        sm_ub = float(smap_base.loc[st, "ubRMSE"])
        sm_rmse = float(smap_base.loc[st, "RMSE"])
        decomp_rows.append({
            "order": meta["order"],
            "station_cn": st,
            "station_en": meta["en"],
            "station_short": meta["short"],
            "pixel_id": meta["pixel"],
            "climate_zone": meta["zone"],
            "land_cover": r["LandCover"],
            "Count": int(r["Count"]),
            "Obs_Mean": float(r["Obs_Mean"]),
            "scheme": r["scheme"],
            "model": r["model"],
            "R": float(r["R"]),
            "Delta_R_vs_SMAP": float(r["R"] - sm_r),
            "RMSE": float(r["RMSE"]),
            "Delta_RMSE_vs_SMAP": float(r["RMSE"] - sm_rmse),
            "MSE": mse,
            "Bias": float(r["Bias"]),
            "Bias2": b2,
            "Bias2_Share_Pct": b2_pct,
            "ubRMSE": float(r["ubRMSE"]),
            "ubRMSE2": u2,
            "ubRMSE2_Share_Pct": u2_pct,
            "Delta_ubRMSE_vs_SMAP": float(r["ubRMSE"] - sm_ub),
            "ubRMSE_Reduction_Pct": 100.0 * (sm_ub - float(r["ubRMSE"])) / sm_ub,
        })
    df_local_mse = pd.DataFrame(decomp_rows).sort_values(["scheme", "model", "order"]).reset_index(drop=True)
    df_local_mse.to_csv(out_dir / "part1_local_loso_mse_decomposition.csv", index=False, encoding="utf-8-sig")

    grp_rows = []
    for (sch, mod), g in df_local_mse.groupby(["scheme", "model"]):
        for grp_label, mask in [
            ("Central-Northern 6 Stations (Mean)", g["climate_zone"] == "Central-Northern Semiarid"),
            ("Southern Margin: Changwu (N=12)", g["station_cn"] == "长武"),
            ("All 7 Stations (Station Mean)", np.ones(len(g), dtype=bool)),
        ]:
            sg = g[mask]
            mean_mse = float(sg["MSE"].mean())
            mean_b2 = float(sg["Bias2"].mean())
            mean_u2 = float(sg["ubRMSE2"].mean())
            grp_rows.append({
                "scheme": sch,
                "model": mod,
                "group": grp_label,
                "n_stations": int(len(sg)),
                "Mean_R": float(sg["R"].mean()),
                "Mean_RMSE": float(sg["RMSE"].mean()),
                "Mean_ubRMSE": float(sg["ubRMSE"].mean()),
                "Mean_Abs_Bias": float(sg["Bias"].abs().mean()),
                "Mean_Bias": float(sg["Bias"].mean()),
                "Mean_MSE": mean_mse,
                "Mean_Bias2": mean_b2,
                "Mean_ubRMSE2": mean_u2,
                "Energy_Bias2_Share_Pct": 100.0 * mean_b2 / (mean_b2 + mean_u2),
                "Energy_ubRMSE2_Share_Pct": 100.0 * mean_u2 / (mean_b2 + mean_u2),
                "StationAvg_Bias2_Share_Pct": float(sg["Bias2_Share_Pct"].mean()),
            })
    df_local_grp = pd.DataFrame(grp_rows)
    df_local_grp.to_csv(out_dir / "part1_local_loso_group_summary.csv", index=False, encoding="utf-8-sig")

    print("\n[A2] 7-fold LOSO per-station MSE decomposition (GRU-ViT-RL vs SMAP):")
    show_gv = df_local_mse[df_local_mse["model"] == "GRU-ViT-RL"]
    print(show_gv[["station_short", "Count", "Obs_Mean", "R", "Delta_R_vs_SMAP", "RMSE", "Bias", "ubRMSE", "Bias2_Share_Pct", "ubRMSE2_Share_Pct"]].round(4).to_string(index=False))

    # A3. Adjacent 9-km pixel heterogeneity (Ansai FTG vs Ansai ZFG)
    a1 = df_loc[df_loc["站点"] == "安塞站方塌沟"].set_index("日期")
    a2 = df_loc[df_loc["站点"] == "安塞站纸坊沟"].set_index("日期")
    common_dates = a1.index.intersection(a2.index)
    diff_obs = a1.loc[common_dates, "stationSM"] - a2.loc[common_dates, "stationSM"]
    diff_gv = a1.loc[common_dates, "GRU-VIT"] - a2.loc[common_dates, "GRU-VIT"]
    diff_res = (a1.loc[common_dates, "stationSM"] - a1.loc[common_dates, "GRU-VIT"]) - (
        a2.loc[common_dates, "stationSM"] - a2.loc[common_dates, "GRU-VIT"]
    )
    r_obs, p_obs = pearsonr(a1.loc[common_dates, "stationSM"], a2.loc[common_dates, "stationSM"])
    r_res, p_res = pearsonr(
        a1.loc[common_dates, "stationSM"] - a1.loc[common_dates, "GRU-VIT"],
        a2.loc[common_dates, "stationSM"] - a2.loc[common_dates, "GRU-VIT"],
    )
    df_ansai = pd.DataFrame([
        {
            "Pair": "Ansai-FTG (79,105) vs Ansai-ZFG (80,104)",
            "Variable": "In-situ 10-cm SM",
            "N_Overlap_Months": len(common_dates),
            "Mean_Diff": float(diff_obs.mean()),
            "SD_Diff": float(diff_obs.std(ddof=1)),
            "RMSD": float(np.sqrt(np.mean(diff_obs ** 2))),
            "Max_Abs_Diff": float(diff_obs.abs().max()),
            "Pearson_R": float(r_obs),
            "P_Value": float(p_obs),
        },
        {
            "Pair": "Ansai-FTG (79,105) vs Ansai-ZFG (80,104)",
            "Variable": "Residual (In-situ - GRU-ViT)",
            "N_Overlap_Months": len(common_dates),
            "Mean_Diff": float(diff_res.mean()),
            "SD_Diff": float(diff_res.std(ddof=1)),
            "RMSD": float(np.sqrt(np.mean(diff_res ** 2))),
            "Max_Abs_Diff": float(diff_res.abs().max()),
            "Pearson_R": float(r_res),
            "P_Value": float(p_res),
        },
        {
            "Pair": "Ansai-FTG (79,105) vs Ansai-ZFG (80,104)",
            "Variable": "GRU-ViT Trend (9 km)",
            "N_Overlap_Months": len(common_dates),
            "Mean_Diff": float(diff_gv.mean()),
            "SD_Diff": float(diff_gv.std(ddof=1)),
            "RMSD": float(np.sqrt(np.mean(diff_gv ** 2))),
            "Max_Abs_Diff": float(diff_gv.abs().max()),
            "Pearson_R": float(pearsonr(a1.loc[common_dates, "GRU-VIT"], a2.loc[common_dates, "GRU-VIT"])[0]),
            "P_Value": float(pearsonr(a1.loc[common_dates, "GRU-VIT"], a2.loc[common_dates, "GRU-VIT"])[1]),
        },
    ])
    df_ansai.to_csv(out_dir / "part1_local_ansai_adjacent_pixels.csv", index=False, encoding="utf-8-sig")
    print("\n[A3] Adjacent 9-km pixel heterogeneity (Ansai):")
    print(df_ansai[["Variable", "N_Overlap_Months", "Mean_Diff", "SD_Diff", "Max_Abs_Diff", "Pearson_R"]].round(4).to_string(index=False))

    plot_local_loso_decomposition(df_local_mse, out_dir)
    return df_var, df_local_mse, df_local_grp, df_ansai


def plot_local_loso_decomposition(df_local_mse: pd.DataFrame, out_dir: Path):
    """Single-column 2x1 vertical layout (7.0 in wide, 16 pt Times New Roman #000000)."""
    smap = df_local_mse[(df_local_mse["scheme"] == "No_RL_All216") & (df_local_mse["model"] == "SMAP")].sort_values("order")
    smap_rl = df_local_mse[(df_local_mse["scheme"] == "LOSO_7fold") & (df_local_mse["model"] == "SMAP-RL")].sort_values("order")
    gv_rl = df_local_mse[(df_local_mse["scheme"] == "LOSO_7fold") & (df_local_mse["model"] == "GRU-ViT-RL")].sort_values("order")

    labels = gv_rl["station_short"].tolist()
    x = np.arange(len(labels))
    w = 0.32
    offset = 0.20

    fig = plt.figure(figsize=(7.0, 10.0))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.0], hspace=0.45)

    ax1 = fig.add_subplot(gs[0, 0])
    scale = 1e3
    s_b2 = smap["Bias2"].to_numpy() * scale
    s_u2 = smap["ubRMSE2"].to_numpy() * scale
    g_b2 = gv_rl["Bias2"].to_numpy() * scale
    g_u2 = gv_rl["ubRMSE2"].to_numpy() * scale

    ax1.axvspan(5.55, 6.58, color="#FFF3E0", alpha=0.70, zorder=0)
    ax1.axvline(5.55, color="#B85D00", linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)

    ax1.bar(x - offset, s_b2, width=w, color="#D6604D", edgecolor="white", linewidth=0.6, label=r"SMAP $\mathrm{Bias}^2$", zorder=3)
    ax1.bar(x - offset, s_u2, width=w, bottom=s_b2, color="#F4A582", edgecolor="white", linewidth=0.6, hatch="///", label=r"SMAP $\mathrm{ubRMSE}^2$", zorder=3)
    ax1.bar(x + offset, g_b2, width=w, color="#2166AC", edgecolor="white", linewidth=0.6, label=r"GRU-ViT-RL $\mathrm{Bias}^2$", zorder=3)
    ax1.bar(x + offset, g_u2, width=w, bottom=g_b2, color="#92C5DE", edgecolor="white", linewidth=0.6, hatch="///", label=r"GRU-ViT-RL $\mathrm{ubRMSE}^2$", zorder=3)

    g_pct = gv_rl["Bias2_Share_Pct"].to_numpy()
    for i, (xi, tot, pct) in enumerate(zip(x, g_b2 + g_u2, g_pct)):
        txt = f"{pct:.0f}%"
        weight = "bold" if pct > 80 else "normal"
        if i == len(x) - 1:
            ax1.text(xi + offset, tot + 0.32, txt, ha="center", va="bottom", fontsize=11.5, fontweight=weight, color="#000000", zorder=5)
        else:
            ax1.text(xi + 0.04, tot + 0.30, txt, ha="left", va="bottom", fontsize=11, fontweight=weight, color="#000000", zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=16, color="#000000")
    ax1.set_xlim(-0.55, 6.58)
    ax1.set_ylabel(r"MSE ($\times 10^{-3}\ \mathrm{m^6/m^6}$)", fontsize=16, color="#000000")
    ax1.set_ylim(0, 17.8)
    ax1.set_yticks([0, 4, 8, 12, 16])
    ax1.set_title("(a) 7-Fold LOSO MSE Decomposition", fontsize=16, fontweight="bold", color="#000000", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="both", labelsize=16, colors="#000000")
    ax1.legend(
        loc="upper left", bbox_to_anchor=(0.0, 1.00), frameon=True, framealpha=0.95,
        ncol=2, fontsize=11.5, columnspacing=0.8, handlelength=1.2, handletextpad=0.35, borderpad=0.32,
    )

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axvspan(5.55, 6.58, color="#FFF3E0", alpha=0.70, zorder=0)
    ax2.axvline(5.55, color="#B85D00", linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)

    w2 = 0.25
    ax2.bar(x - w2, smap["ubRMSE"], width=w2, color="#D6604D", alpha=0.85, label="SMAP ubRMSE", zorder=3)
    ax2.bar(x, smap_rl["ubRMSE"], width=w2, color="#74ADD1", alpha=0.92, label="SMAP-RL ubRMSE", zorder=3)
    ax2.bar(x + w2, gv_rl["ubRMSE"], width=w2, color="#2166AC", alpha=0.95, label="GRU-ViT-RL ubRMSE", zorder=3)
    ax2.axhline(0.040, color="#2A9D8F", linestyle="--", linewidth=1.6, label="SMAP Target (0.040)", zorder=4)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=16, color="#000000")
    ax2.set_xlim(-0.55, 6.58)
    ax2.set_ylabel(r"ubRMSE ($\mathrm{m^3/m^3}$)", fontsize=16, color="#000000")
    ax2.set_ylim(0, 0.094)
    ax2.set_yticks([0.00, 0.02, 0.04, 0.06, 0.08])
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(axis="both", labelsize=16, colors="#000000")

    ax2r = ax2.twinx()
    ax2r.plot(x, smap["R"], "o--", color="#B2182B", markersize=6.5, linewidth=1.8, label="SMAP R", zorder=5)
    ax2r.plot(x, gv_rl["R"], "s-", color="#08306B", markersize=7.0, linewidth=2.2, label="GRU-ViT-RL R", zorder=6)
    ax2r.set_ylabel("R", fontsize=16, color="#000000")
    ax2r.set_ylim(0.0, 1.24)
    ax2r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2r.spines["top"].set_visible(False)
    ax2r.tick_params(axis="y", labelsize=16, colors="#000000")

    ax2.set_title("(b) 7-Fold LOSO ubRMSE and R", fontsize=16, fontweight="bold", color="#000000", pad=10)

    h1, lab1 = ax2.get_legend_handles_labels()
    h2, lab2 = ax2r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2, lab1 + lab2, loc="upper left", bbox_to_anchor=(0.0, 1.00), ncol=2,
        frameon=True, framealpha=0.95, fontsize=11.5, columnspacing=0.7, handlelength=1.2,
        handletextpad=0.35, borderpad=0.30, labelspacing=0.25,
    )

    fig.subplots_adjust(left=0.165, right=0.875, top=0.955, bottom=0.11)
    for ext in ["png", "svg"]:
        fig.savefig(out_dir / f"local_loso_error_decomposition.{ext}", dpi=300)
    plt.close(fig)
    print(f"  Saved local figure: {out_dir / 'local_loso_error_decomposition.png'}")


def run_module_b_external(rl_dir: Path, ext_matched_csv: Path, out_dir: Path):
    print("\n" + "=" * 72)
    print("Module B: External cross-network error decomposition & sub-pixel variability")
    print("=" * 72)

    df_ext_sum = pd.read_csv(rl_dir / "external_10cm_network_summary.csv")
    df_ext_st = pd.read_csv(rl_dir / "external_10cm_by_station.csv")
    df_matched = pd.read_csv(ext_matched_csv)

    core_models = ["SMAP", "GRU-ViT", "SMAP-RL", "GRU-ViT-RL"]
    keep_aggs = ["per_station_mean", "pixel_aggregated_pooled", "all_station_months_pooled"]
    sum_rows = []
    for _, r in df_ext_sum[df_ext_sum["model"].isin(core_models) & df_ext_sum["aggregation"].isin(keep_aggs)].iterrows():
        net = r["network"]
        scope = r["aggregation"]
        mod = r["model"]
        if scope == "per_station_mean":
            sg = df_ext_st[(df_ext_st["network"] == net) & (df_ext_st["model"] == mod)]
            mse = float((sg["RMSE"] ** 2).mean())
            b2 = float((sg["Bias"] ** 2).mean())
            u2 = float((sg["ubRMSE"] ** 2).mean())
            b2_pct = 100.0 * b2 / (b2 + u2)
            u2_pct = 100.0 * u2 / (b2 + u2)
            st_avg_b2_pct = float((100.0 * (sg["Bias"] ** 2) / (sg["Bias"] ** 2 + sg["ubRMSE"] ** 2)).mean())
        else:
            mse, b2, u2, b2_pct, u2_pct = decompose_mse_row(r["RMSE"], r["Bias"], r["ubRMSE"])
            st_avg_b2_pct = b2_pct

        sum_rows.append({
            "network": net,
            "scope": scope,
            "n_units": int(r["n_units"]),
            "model": mod,
            "R": float(r["R"]),
            "R_SD": float(r["R_std"]) if pd.notna(r.get("R_std", np.nan)) else np.nan,
            "RMSE": float(r["RMSE"]),
            "ubRMSE": float(r["ubRMSE"]),
            "Bias": float(r["Bias"]),
            "MSE_Energy": mse,
            "Bias2_Energy": b2,
            "ubRMSE2_Energy": u2,
            "Bias2_Energy_Share_Pct": b2_pct,
            "ubRMSE2_Energy_Share_Pct": u2_pct,
            "StationAvg_Bias2_Share_Pct": st_avg_b2_pct,
        })
    df_ext_mse = pd.DataFrame(sum_rows)
    df_ext_mse.to_csv(out_dir / "part1_external_mse_decomposition.csv", index=False, encoding="utf-8-sig")

    st_sub = df_ext_st[df_ext_st["model"].isin(core_models)].copy()
    st_sub["MSE"] = st_sub["RMSE"] ** 2
    st_sub["Bias2"] = st_sub["Bias"] ** 2
    st_sub["ubRMSE2"] = st_sub["ubRMSE"] ** 2
    st_sub["Bias2_Share_Pct"] = 100.0 * st_sub["Bias2"] / (st_sub["Bias2"] + st_sub["ubRMSE2"])
    st_sub["ubRMSE2_Share_Pct"] = 100.0 * st_sub["ubRMSE2"] / (st_sub["Bias2"] + st_sub["ubRMSE2"])
    st_sub.to_csv(out_dir / "part1_external_by_station_mse_decomposition.csv", index=False, encoding="utf-8-sig")

    print("\n[B1] External network MSE energy decomposition:")
    print(df_ext_mse[["network", "scope", "model", "R", "RMSE", "ubRMSE", "Bias", "Bias2_Energy_Share_Pct", "ubRMSE2_Energy_Share_Pct"]].round(4).to_string(index=False))

    sc = df_matched[df_matched["network"] == "SONTE-China"].copy()
    sc_monthly = sc.groupby("year_month")["soil_moisture"].agg(
        N_Probes="count",
        Pixel_Mean_SM="mean",
        Subpixel_SD="std",
        Subpixel_Min="min",
        Subpixel_Max="max",
    ).reset_index()
    sc_monthly["Subpixel_CV"] = sc_monthly["Subpixel_SD"] / sc_monthly["Pixel_Mean_SM"]
    sc_monthly["Subpixel_Range"] = sc_monthly["Subpixel_Max"] - sc_monthly["Subpixel_Min"]
    sc_monthly.to_csv(out_dir / "part1_external_sonte_subpixel_monthly.csv", index=False, encoding="utf-8-sig")

    r_ms, p_ms = pearsonr(sc_monthly["Pixel_Mean_SM"], sc_monthly["Subpixel_SD"])
    print(f"\n[B2] SONTE-China single-pixel (52,25) 10-probe variability (N={len(sc_monthly)} months):")
    print(
        f"  Mean SM = {sc_monthly['Pixel_Mean_SM'].mean():.4f} m^3/m^3, "
        f"Mean SD = {sc_monthly['Subpixel_SD'].mean():.4f} "
        f"(range {sc_monthly['Subpixel_SD'].min():.4f}-{sc_monthly['Subpixel_SD'].max():.4f})"
    )
    print(
        f"  Mean CV = {sc_monthly['Subpixel_CV'].mean()*100:.1f}% "
        f"(range {sc_monthly['Subpixel_CV'].min()*100:.1f}%-{sc_monthly['Subpixel_CV'].max()*100:.1f}%)"
    )
    print(f"  Corr(pixel mean, sub-pixel SD) = {r_ms:.4f} (p = {p_ms:.3e})")

    sc["pixel_10st_mean"] = sc.groupby("year_month")["soil_moisture"].transform("mean")
    sc["rep_err"] = sc["soil_moisture"] - sc["pixel_10st_mean"]
    rep_rows = []
    for st, g in sc.groupby("station"):
        err = g["rep_err"].to_numpy()
        static_b = float(np.mean(err))
        dyn_sd = float(np.std(err, ddof=0))
        rep_rmse = float(np.sqrt(np.mean(err ** 2)))
        b2_share = 100.0 * (static_b ** 2) / (rep_rmse ** 2) if rep_rmse > 0 else 0.0
        rep_rows.append({
            "station": st,
            "N_Months": len(g),
            "Station_Mean_SM": float(g["soil_moisture"].mean()),
            "Static_Bias_vs_10StMean": static_b,
            "Dynamic_SD_vs_10StMean": dyn_sd,
            "Rep_RMSE_vs_10StMean": rep_rmse,
            "Static_Bias2_Share_Pct": b2_share,
        })
    df_rep = pd.DataFrame(rep_rows)
    df_rep.to_csv(out_dir / "part1_external_sonte_single_station_rep_error.csv", index=False, encoding="utf-8-sig")
    print("\n[B3] SONTE-China single-probe representativeness error vs 10-probe pixel mean:")
    print(df_rep.round(4).to_string(index=False))

    plot_external_decomposition_and_subpixel(df_ext_mse, st_sub, sc_monthly, r_ms, p_ms, out_dir)
    return df_ext_mse, sc_monthly, df_rep, r_ms, p_ms


def plot_external_decomposition_and_subpixel(df_ext_mse, st_sub, sc_monthly, r_ms, p_ms, out_dir: Path):
    del st_sub  # reserved for potential per-station overlays
    fig = plt.figure(figsize=(28.5, 9.6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.30, 1.0, 1.05], wspace=0.30)

    ax1 = fig.add_subplot(gs[0, 0])
    cases = [
        ("MAQU\nSMAP", "MAQU", "per_station_mean", "SMAP"),
        ("MAQU\nSMAP-RL", "MAQU", "per_station_mean", "SMAP-RL"),
        ("MAQU\nGV-RL", "MAQU", "per_station_mean", "GRU-ViT-RL"),
        ("SONTE\nSMAP", "SONTE-China", "pixel_aggregated_pooled", "SMAP"),
        ("SONTE\nSMAP-RL", "SONTE-China", "pixel_aggregated_pooled", "SMAP-RL"),
        ("SONTE\nGV-RL", "SONTE-China", "pixel_aggregated_pooled", "GRU-ViT-RL"),
    ]
    x = np.arange(len(cases))
    b2_pcts, u2_pcts, rmses, ubrmses = [], [], [], []
    for _, net, sc_name, mod in cases:
        row = df_ext_mse[(df_ext_mse["network"] == net) & (df_ext_mse["scope"] == sc_name) & (df_ext_mse["model"] == mod)].iloc[0]
        b2_pcts.append(row["Bias2_Energy_Share_Pct"])
        u2_pcts.append(row["ubRMSE2_Energy_Share_Pct"])
        rmses.append(row["RMSE"])
        ubrmses.append(row["ubRMSE"])

    ax1.axvline(2.5, color="#555555", linestyle="--", linewidth=1.2, alpha=0.8)
    ax1.bar(x, b2_pcts, width=0.58, color="#C94C4C", edgecolor="white", linewidth=0.8, label=r"Static $\mathrm{Bias}^2$ (%)")
    ax1.bar(x, u2_pcts, width=0.58, bottom=b2_pcts, color="#4A90C2", edgecolor="white", linewidth=0.8, hatch="///", label=r"Dynamic $\mathrm{ubRMSE}^2$ (%)")

    for xi, bp, up, rm, ub in zip(x, b2_pcts, u2_pcts, rmses, ubrmses):
        del up
        ax1.text(
            xi, bp / 2, f"{bp:.1f}%", ha="center", va="center", color="#000000", fontsize=16, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=1.8),
        )
        ax1.text(xi, 102.5, f"R:{rm:.3f}\nu:{ub:.3f}", ha="center", va="bottom", fontsize=16, color="#000000", linespacing=1.1)

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cases], fontsize=16, color="#000000")
    ax1.set_ylabel("Share of Total MSE (%)", fontsize=16, color="#000000")
    ax1.set_ylim(0, 130)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.tick_params(axis="both", labelsize=16, colors="#000000")
    ax1.set_title("(a) External MSE Share (R: RMSE, u: ubRMSE)", fontsize=16, fontweight="bold", color="#000000", pad=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=16)

    ax2 = fig.add_subplot(gs[0, 1])
    xm = sc_monthly["Pixel_Mean_SM"].to_numpy()
    ys = sc_monthly["Subpixel_SD"].to_numpy()
    slope, intercept = np.polyfit(xm, ys, 1)
    xfit = np.linspace(xm.min() * 0.95, xm.max() * 1.03, 100)

    ax2.scatter(xm, ys, s=95, color="#2B6CB0", alpha=0.88, edgecolors="white", linewidth=0.8, zorder=3)
    p_str = "p < 0.001" if p_ms < 0.001 else f"p = {p_ms:.3f}"
    ax2.plot(
        xfit, slope * xfit + intercept, color="#C53030", linewidth=2.4, linestyle="-", zorder=4,
        label=f"Linear fit (r = {r_ms:.3f}, {p_str})",
    )
    ax2.set_xlabel(r"10-Probe Pixel-Mean 10-cm SM ($\mathrm{m^3/m^3}$)", fontsize=16, color="#000000")
    ax2.set_ylabel(r"Within-Pixel Spatial SD ($\mathrm{m^3/m^3}$)", fontsize=16, color="#000000")
    ax2.set_title("(b) SONTE-China Sub-Pixel Variability (10 Probes)", fontsize=16, fontweight="bold", color="#000000", pad=12)
    ax2.tick_params(axis="both", labelsize=16, colors="#000000")
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=16)
    ax2.text(
        0.96, 0.06,
        f"Mean SD = {ys.mean():.4f}\nMean CV = {sc_monthly['Subpixel_CV'].mean()*100:.1f}%\nPixel (52, 25)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=16, color="#000000",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7FAFC", edgecolor="#CBD5E0"),
    )

    ax3 = fig.add_subplot(gs[0, 2])
    models_plot = ["SMAP", "GRU-ViT", "SMAP-RL", "GRU-ViT-RL"]
    x3 = np.arange(len(models_plot))
    st_r_mean, st_r_sd, px_r = [], [], []
    st_ub_mean, px_ub = [], []
    for m in models_plot:
        rm = df_ext_mse[(df_ext_mse["network"] == "SONTE-China") & (df_ext_mse["scope"] == "per_station_mean") & (df_ext_mse["model"] == m)].iloc[0]
        rp = df_ext_mse[(df_ext_mse["network"] == "SONTE-China") & (df_ext_mse["scope"] == "pixel_aggregated_pooled") & (df_ext_mse["model"] == m)].iloc[0]
        st_r_mean.append(rm["R"])
        st_r_sd.append(rm["R_SD"])
        px_r.append(rp["R"])
        st_ub_mean.append(rm["ubRMSE"])
        px_ub.append(rp["ubRMSE"])

    w3 = 0.35
    ax3.bar(
        x3 - w3 / 2, st_r_mean, yerr=st_r_sd, capsize=5, width=w3, color="#90CDF4", edgecolor="#2B6CB0",
        linewidth=1.1, error_kw={"elinewidth": 1.3, "ecolor": "#2B6CB0"}, label="Single-Station R (±SD)",
    )
    ax3.bar(x3 + w3 / 2, px_r, width=w3, color="#2B6CB0", edgecolor="white", label="10-Probe Pixel R")

    for xi, pr in zip(x3, px_r):
        ax3.text(xi + w3 / 2, pr + 0.018, f"{pr:.3f}", ha="center", va="bottom", fontsize=16, fontweight="bold", color="#000000")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(models_plot, rotation=16, ha="right", fontsize=16, color="#000000")
    ax3.set_ylabel("R", fontsize=16, color="#000000")
    ax3.set_ylim(0.0, 1.15)
    ax3.tick_params(axis="both", labelsize=16, colors="#000000")
    ax3.grid(axis="y", linestyle=":", alpha=0.5)
    ax3.spines["top"].set_visible(False)

    ax3r = ax3.twinx()
    ax3r.plot(x3 - w3 / 2, st_ub_mean, "o--", color="#C53030", markersize=7.5, linewidth=2.0, label="Single-Station ubRMSE")
    ax3r.plot(x3 + w3 / 2, px_ub, "s-", color="#742A2A", markersize=8.0, linewidth=2.4, label="10-Probe Pixel ubRMSE")
    ax3r.set_ylabel(r"ubRMSE ($\mathrm{m^3/m^3}$)", fontsize=16, color="#000000")
    ax3r.set_ylim(0.0, 0.0165)
    ax3r.tick_params(axis="y", labelsize=16, colors="#000000")
    ax3r.spines["top"].set_visible(False)

    ax3.set_title("(c) SONTE-China: Single-Probe vs. Pixel Mean", fontsize=16, fontweight="bold", color="#000000", pad=12)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3r.get_legend_handles_labels()
    ax3.legend(
        h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.48, -0.35),
        ncol=2, frameon=False, fontsize=16, columnspacing=1.0, handletextpad=0.5,
    )

    fig.subplots_adjust(left=0.045, right=0.955, top=0.91, bottom=0.26)
    for ext in ["png", "svg"]:
        fig.savefig(out_dir / f"external_error_decomposition_subpixel.{ext}", dpi=300)
    plt.close(fig)
    print(f"  Saved external figure: {out_dir / 'external_error_decomposition_subpixel.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute MSE = Bias^2 + ubRMSE^2 error decomposition and station representativeness analysis."
    )
    parser.add_argument("--local-data", type=str, default=str(DEFAULT_LOCAL_DATA))
    parser.add_argument("--rl-dir", type=str, default=str(DEFAULT_RL_DIR), help="Output directory of run_rl_benchmark.py.")
    parser.add_argument("--external-data", type=str, default=str(DEFAULT_EXTERNAL_DATA))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUT_DIR))
    return parser.parse_args()


def _validate_inputs(local_xlsx: Path, rl_dir: Path, ext_csv: Path) -> None:
    required = [
        local_xlsx,
        rl_dir / "local_loso_by_station.csv",
        rl_dir / "external_10cm_network_summary.csv",
        rl_dir / "external_10cm_by_station.csv",
        ext_csv,
    ]
    missing = [p for p in required if not p.is_file()]
    if missing:
        lines = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing required input file(s):\n  - {lines}\n"
            "Run `python scripts/stage2_rl/run_rl_benchmark.py` first or pass valid CLI paths."
        )


def main() -> None:
    args = parse_args()
    local_xlsx = _resolve_path(args.local_data)
    rl_dir = _resolve_path(args.rl_dir)
    ext_csv = _resolve_path(args.external_data)
    out_dir = _resolve_path(args.output_dir)

    _validate_inputs(local_xlsx, rl_dir, ext_csv)
    os.makedirs(out_dir, exist_ok=True)

    run_module_a_local(local_xlsx, rl_dir, out_dir)
    run_module_b_external(rl_dir, ext_csv, out_dir)
    print(f"\nError decomposition complete. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
