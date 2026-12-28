# -*- coding: utf-8 -*-
"""
2x2 combined publication figure for local 7-fold LOSO error decomposition and
Loess Plateau feature-envelope extrapolation / weighted DI-AOA diagnostics.

Reads outputs produced by `analyze_error_decomposition.py` and
`analyze_plateau_extrapolation_aoa.py` (read-only; zero recomputation) and renders:
  - Panel (a): 7-Fold LOSO MSE Decomposition (SMAP vs. GRU-ViT-RL)
  - Panel (b): 7-Fold LOSO ubRMSE and R (SMAP vs. GRU-ViT-RL, with 0.040 target line)
  - Panel (c): Feature-Envelope Extrapolation (2021-2023 dominant risk zones)
  - Panel (d): Weighted DI & AOA (2021-2023 mean DI and Tukey threshold)

Uniform 16 pt Times New Roman (#000000) across a 16.0 in canvas (7.0 pt printed at
IEEE GRSL double-column 7.0 in width), exported as PNG, SVG, and PDF.
"""

from __future__ import annotations

import argparse
import os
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_DATA = PROJECT_ROOT / "data" / "stage2_rl" / "local_station_pairs.xlsx"
DEFAULT_REP_DIR = PROJECT_ROOT / "outputs" / "stage2_rl" / "representativeness"
DEFAULT_OUT_STEM = "Fig_loso_and_plateau_aoa_2x2"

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


def set_lonlat_ticks(ax, crs, bounds):
    """Set integer degree WGS84 tick labels on EPSG:3857 map axes."""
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
    ax.set_xticklabels(xlabels, fontsize=16, color="#000000")
    ax.set_yticks(ys)
    ax.set_yticklabels(ylabels, fontsize=16, color="#000000")


def load_all_inputs(local_xlsx: Path, rep_dir: Path):
    """Read upstream LOSO tables, plateau GeoTIFFs, summary CSVs, and station coordinates."""
    local_mse_csv = rep_dir / "part1_local_loso_mse_decomposition.csv"
    zone_class_tif = rep_dir / "plateau_2021_2023_extrapolation_zone_class.tif"
    mean_di_tif = rep_dir / "plateau_2021_2023_mean_DI.tif"
    zone_summary_csv = rep_dir / "part2_plateau_spatial_zone_summary.csv"
    env_aoa_summary_csv = rep_dir / "part2_plateau_envelope_aoa_summary.csv"

    required_files = [
        local_mse_csv,
        zone_class_tif,
        mean_di_tif,
        zone_summary_csv,
        env_aoa_summary_csv,
        local_xlsx,
    ]
    missing = [p for p in required_files if not p.is_file()]
    if missing:
        lines = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing required upstream file(s):\n  - {lines}\n"
            "Run `analyze_error_decomposition.py` and `analyze_plateau_extrapolation_aoa.py` first."
        )

    df_local_mse = pd.read_csv(local_mse_csv)

    with rasterio.open(zone_class_tif) as src:
        zone_class = src.read(1).astype(np.float32)
        crs = src.crs
        bounds = src.bounds

    with rasterio.open(mean_di_tif) as src:
        di_mean = src.read(1).astype(np.float32)

    df_zone = pd.read_csv(zone_summary_csv)
    zone_2123 = df_zone[df_zone["Period"] == "2021-2023 (36m)"].iloc[0].to_dict()

    df_env = pd.read_csv(env_aoa_summary_csv)
    aoa_row = df_env[
        (df_env["Period"] == "2021-2023 (36m)")
        & (df_env["Metric"].astype(str).str.startswith("Outside_AOA"))
    ].iloc[0]
    di_thr = float(aoa_row["Train_Max"])
    in_aoa_pct = 100.0 - float(aoa_row["Total_Outside_Pct"])

    df_loc = pd.read_excel(local_xlsx)
    df_loc["站点"] = df_loc["站点"].astype(str).str.strip()

    return df_local_mse, zone_class, di_mean, crs, bounds, zone_2123, di_thr, in_aoa_pct, df_loc


def plot_combined_2x2(
    df_local_mse: pd.DataFrame,
    zone_class: np.ndarray,
    di_mean: np.ndarray,
    crs,
    bounds,
    zone_2123: dict,
    di_thr: float,
    in_aoa_pct: float,
    df_loc: pd.DataFrame,
    out_dir: Path,
    out_stem: str,
):
    to_merc = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

    valid_rc = np.argwhere(np.isfinite(di_mean))
    rmin, cmin = valid_rc.min(axis=0)
    rmax, cmax = valid_rc.max(axis=0)
    pad = 5
    H, W = di_mean.shape
    dx = (bounds.right - bounds.left) / W
    dy = (bounds.top - bounds.bottom) / H
    xlim_map = (bounds.left + max(cmin - pad, 0) * dx, bounds.left + min(cmax + pad + 1, W) * dx)
    ylim_map = (bounds.top - min(rmax + pad + 1, H) * dy, bounds.top - max(rmin - pad, 0) * dy)

    st_xy = {}
    for st, g in df_loc.groupby("站点"):
        sx, sy = to_merc.transform(g["经度"].iloc[0], g["纬度"].iloc[0])
        st_xy[st] = (sx, sy)

    fig_w = 16.0
    left_in = 0.88
    gap_mid_in = 1.22
    right_in = 0.82
    ax_w_in = (fig_w - left_in - gap_mid_in - right_in) / 2.0

    aspect_hw = (ylim_map[1] - ylim_map[0]) / (xlim_map[1] - xlim_map[0])
    h_bot_in = ax_w_in * aspect_hw
    h_top_in = 4.50

    bottom_bar_in = 0.72
    cbar_h_in = 0.22
    gap_cbar_ax_in = 0.44
    gap_row_in = 1.42
    top_margin_in = 0.44

    y_bot_in = bottom_bar_in + cbar_h_in + gap_cbar_ax_in
    y_top_in = y_bot_in + h_bot_in + gap_row_in
    fig_h = y_top_in + h_top_in + top_margin_in

    x_col1 = left_in / fig_w
    x_col2 = (left_in + ax_w_in + gap_mid_in) / fig_w
    w_ax = ax_w_in / fig_w
    y_top = y_top_in / fig_h
    h_top = h_top_in / fig_h
    y_bot = y_bot_in / fig_h
    h_bot = h_bot_in / fig_h

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax_a = fig.add_axes([x_col1, y_top, w_ax, h_top])
    ax_b = fig.add_axes([x_col2, y_top, w_ax, h_top])
    ax_c = fig.add_axes([x_col1, y_bot, w_ax, h_bot])
    ax_d = fig.add_axes([x_col2, y_bot, w_ax, h_bot])

    smap = df_local_mse[
        (df_local_mse["scheme"] == "No_RL_All216") & (df_local_mse["model"] == "SMAP")
    ].sort_values("order")
    gv_rl = df_local_mse[
        (df_local_mse["scheme"] == "LOSO_7fold") & (df_local_mse["model"] == "GRU-ViT-RL")
    ].sort_values("order")

    labels = gv_rl["station_short"].tolist()
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.14])
    split_x = 5.55
    xlim_lo, xlim_hi = -0.58, 6.72
    w_bar = 0.32
    offset = 0.20

    # Panel (a): 7-Fold LOSO MSE Decomposition
    scale = 1e3
    s_b2 = smap["Bias2"].to_numpy() * scale
    s_u2 = smap["ubRMSE2"].to_numpy() * scale
    g_b2 = gv_rl["Bias2"].to_numpy() * scale
    g_u2 = gv_rl["ubRMSE2"].to_numpy() * scale

    ax_a.axvspan(split_x, xlim_hi, color="#FFF3E0", alpha=0.70, zorder=0)
    ax_a.axvline(split_x, color="#B85D00", linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
    ax_a.bar(x - offset, s_b2, width=w_bar, color="#D6604D", edgecolor="white", linewidth=0.6, label=r"SMAP $\mathrm{Bias}^2$", zorder=3)
    ax_a.bar(x - offset, s_u2, width=w_bar, bottom=s_b2, color="#F4A582", edgecolor="white", linewidth=0.6, hatch="///", label=r"SMAP $\mathrm{ubRMSE}^2$", zorder=3)
    ax_a.bar(x + offset, g_b2, width=w_bar, color="#2166AC", edgecolor="white", linewidth=0.6, label=r"GRU-ViT-RL $\mathrm{Bias}^2$", zorder=3)
    ax_a.bar(x + offset, g_u2, width=w_bar, bottom=g_b2, color="#92C5DE", edgecolor="white", linewidth=0.6, hatch="///", label=r"GRU-ViT-RL $\mathrm{ubRMSE}^2$", zorder=3)

    s_pct = smap["Bias2_Share_Pct"].to_numpy()
    g_pct = gv_rl["Bias2_Share_Pct"].to_numpy()
    s_tot = s_b2 + s_u2
    g_tot = g_b2 + g_u2

    for i, xi in enumerate(x):
        stxt = f"{s_pct[i]:.0f}%"
        if i == len(x) - 1:
            sx_pos = (split_x + (xi + offset - w_bar / 2.0)) / 2.0
            ax_a.text(sx_pos, s_tot[i] + 0.30, stxt, ha="center", va="bottom", fontsize=16, color="#000000", zorder=5)
        else:
            ax_a.text(xi - offset, s_tot[i] + 0.30, stxt, ha="center", va="bottom", fontsize=16, color="#000000", zorder=5)

        gtxt = f"{g_pct[i]:.0f}%"
        g_weight = "bold" if g_pct[i] > 80 else "normal"
        if i == len(x) - 1:
            ax_a.text(xi + offset, g_tot[i] + 0.32, gtxt, ha="center", va="bottom", fontsize=16, fontweight=g_weight, color="#000000", zorder=5)
        else:
            ax_a.text(xi + 0.02, g_tot[i] + 0.30, gtxt, ha="left", va="bottom", fontsize=16, fontweight=g_weight, color="#000000", zorder=5)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, rotation=28, ha="right", fontsize=16, color="#000000")
    ax_a.set_xlim(xlim_lo, xlim_hi)
    ax_a.set_ylabel(r"MSE ($\times 10^{-3}\ \mathrm{m^6/m^6}$)", fontsize=16, color="#000000")
    ax_a.set_ylim(0, 19.4)
    ax_a.set_yticks([0, 4, 8, 12, 16])
    ax_a.set_title("(a) 7-Fold LOSO MSE Decomposition", fontsize=16, fontweight="bold", color="#000000", pad=9)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.tick_params(axis="both", labelsize=16, colors="#000000")
    ax_a.legend(
        loc="upper left", bbox_to_anchor=(0.0, 1.00), frameon=True, framealpha=0.95,
        ncol=2, fontsize=16, columnspacing=0.65, handlelength=1.1, handletextpad=0.30,
        borderpad=0.28, labelcolor="#000000",
    )

    # Panel (b): 7-Fold LOSO ubRMSE and R
    ax_b.axvspan(split_x, xlim_hi, color="#FFF3E0", alpha=0.70, zorder=0)
    ax_b.axvline(split_x, color="#B85D00", linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
    b_s_ub = ax_b.bar(x - offset, smap["ubRMSE"], width=w_bar, color="#D6604D", edgecolor="white", linewidth=0.6, alpha=0.90, label="SMAP ubRMSE", zorder=3)
    b_g_ub = ax_b.bar(x + offset, gv_rl["ubRMSE"], width=w_bar, color="#2166AC", edgecolor="white", linewidth=0.6, alpha=0.95, label="GRU-ViT-RL ubRMSE", zorder=3)
    l_tgt = ax_b.axhline(0.040, color="#2A9D8F", linestyle="--", linewidth=1.6, label="SMAP ubRMSE Target (0.040)", zorder=4)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, rotation=28, ha="right", fontsize=16, color="#000000")
    ax_b.set_xlim(xlim_lo, xlim_hi)
    ax_b.set_ylabel(r"ubRMSE ($\mathrm{m^3/m^3}$)", fontsize=16, color="#000000")
    ax_b.set_ylim(0, 0.104)
    ax_b.set_yticks([0.00, 0.02, 0.04, 0.06, 0.08])
    ax_b.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.tick_params(axis="both", labelsize=16, colors="#000000")

    ax_br = ax_b.twinx()
    l_sr, = ax_br.plot(x, smap["R"], "o--", color="#B2182B", markersize=6.5, linewidth=1.8, label="SMAP R", zorder=5)
    l_gr, = ax_br.plot(x, gv_rl["R"], "s-", color="#08306B", markersize=7.0, linewidth=2.2, label="GRU-ViT-RL R", zorder=6)
    ax_br.set_ylabel("R", fontsize=16, color="#000000")
    ax_br.set_ylim(0.0, 1.36)
    ax_br.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_br.spines["top"].set_visible(False)
    ax_br.tick_params(axis="y", labelsize=16, colors="#000000")

    ax_b.set_title("(b) 7-Fold LOSO ubRMSE and R", fontsize=16, fontweight="bold", color="#000000", pad=9)
    handles_b = [b_s_ub, b_g_ub, l_tgt, l_sr, l_gr]
    ax_b.legend(
        handles_b, [h.get_label() for h in handles_b], loc="upper left", bbox_to_anchor=(0.0, 1.00),
        ncol=2, frameon=True, framealpha=0.95, fontsize=16, columnspacing=0.45, handlelength=1.05,
        handletextpad=0.28, borderpad=0.24, borderaxespad=0.25, labelspacing=0.22, labelcolor="#000000",
    )

    # Panel (c): Feature-Envelope Extrapolation
    cmap_zone = ListedColormap(["#DCEEFB", "#E67E22", "#1B4F72", "#9B59B6"])
    norm_zone = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_zone.N)
    ax_c.imshow(zone_class, extent=extent, origin="upper", cmap=cmap_zone, norm=norm_zone, interpolation="nearest")
    ax_c.set_xlim(xlim_map)
    ax_c.set_ylim(ylim_map)
    set_lonlat_ticks(ax_c, crs, bounds)
    ax_c.tick_params(axis="both", labelsize=16, colors="#000000")

    for st, (sx, sy) in st_xy.items():
        if st == "长武":
            ax_c.scatter(sx, sy, s=160, marker="*", c="#D62728", edgecolors="white", linewidths=0.8, zorder=6)
        else:
            ax_c.scatter(sx, sy, s=62, marker="o", c="#111111", edgecolors="white", linewidths=0.8, zorder=5)

    ax_c.set_title("(c) Feature-Envelope Extrapolation", fontsize=16, fontweight="bold", color="#000000", pad=9)
    ax_c.grid(linestyle=":", alpha=0.35)

    legend_handles_c = [
        Patch(facecolor="#DCEEFB", edgecolor="#555555", linewidth=0.7, label=f"Within Range ({zone_2123['Within_Envelope_Pixels_Pct']:.1f}%)"),
        Patch(facecolor="#9B59B6", edgecolor="#555555", linewidth=0.7, label=f"PET / Mixed ({zone_2123['PET_Mixed_Risk_Pixels_Pct']:.1f}%)"),
        Patch(facecolor="#E67E22", edgecolor="#555555", linewidth=0.7, label=f"Drier Zone ({zone_2123['Dry_End_Risk_Pixels_Pct']:.1f}%)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#111111", markersize=7.5, label="Other 6 Sites"),
        Patch(facecolor="#1B4F72", edgecolor="#555555", linewidth=0.7, label=f"Wetter Zone ({zone_2123['Wet_End_Risk_Pixels_Pct']:.1f}%)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#D62728", markersize=10.5, label="Changwu Site"),
    ]
    leg_c_y = -0.50 / h_bot_in
    leg_c = ax_c.legend(
        handles=legend_handles_c, loc="upper center", bbox_to_anchor=(0.50, leg_c_y),
        frameon=False, ncol=3, fontsize=16, columnspacing=0.34, handlelength=0.82,
        handletextpad=0.18, labelspacing=0.28, borderaxespad=0.0, labelcolor="#000000",
    )

    # Panel (d): Weighted DI & AOA
    vmax_di = 0.75
    im = ax_d.imshow(di_mean, extent=extent, origin="upper", cmap="YlOrRd", vmin=0.0, vmax=vmax_di, interpolation="nearest")

    for st, (sx, sy) in st_xy.items():
        if st == "长武":
            ax_d.scatter(sx, sy, s=160, marker="*", c="#00E5FF", edgecolors="#111111", linewidths=0.8, zorder=6)
        else:
            ax_d.scatter(sx, sy, s=62, marker="o", c="#FFFFFF", edgecolors="#111111", linewidths=0.9, zorder=5)

    ax_d.set_xlim(xlim_map)
    ax_d.set_ylim(ylim_map)
    set_lonlat_ticks(ax_d, crs, bounds)
    ax_d.tick_params(axis="both", labelsize=16, colors="#000000")
    ax_d.grid(linestyle=":", alpha=0.35)
    ax_d.set_title(f"(d) Weighted DI & AOA (thr = {di_thr:.2f})", fontsize=16, fontweight="bold", color="#000000", pad=9)

    ax_d.text(
        0.02, 0.96,
        f"Pixel-months in AOA: {in_aoa_pct:.1f}%",
        transform=ax_d.transAxes, ha="left", va="top", fontsize=16, color="#000000",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#888888", alpha=0.92),
    )

    cax = fig.add_axes([x_col2, bottom_bar_in / fig_h, w_ax, cbar_h_in / fig_h])
    cbar = fig.colorbar(
        im, cax=cax, orientation="horizontal", extend="max",
        ticks=[0.0, 0.15, 0.30, 0.45, 0.60, 0.75],
    )
    cbar.set_label("Mean Weighted DI", fontsize=16, color="#000000", labelpad=4)
    cbar.ax.tick_params(labelsize=16, colors="#000000")
    cbar.ax.axvline(di_thr, color="#000000", linestyle="--", linewidth=1.8)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    print(f"Canvas size: {fig_w:.2f} x {fig_h:.2f} in | panel width: {ax_w_in:.2f} in")
    print(f"At IEEE 7.0 in double-column width: 7.00 x {fig_h * 7.0 / fig_w:.2f} in | 16 pt -> {16.0 * 7.0 / fig_w:.2f} pt printed")
    leg_bb = leg_c.get_window_extent(renderer)
    axc_bb = ax_c.get_window_extent(renderer)
    print(f"Panel (c) legend width: {leg_bb.width / dpi:.2f} in (map width: {axc_bb.width / dpi:.2f} in)")

    os.makedirs(out_dir, exist_ok=True)
    saved_paths = []
    for ext in ["png", "svg", "pdf"]:
        out_path = out_dir / f"{out_stem}.{ext}"
        fig.savefig(out_path, dpi=300)
        saved_paths.append(out_path)

    plt.close(fig)
    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 2x2 combined LOSO error decomposition and Loess Plateau DI/AOA figure."
    )
    parser.add_argument("--local-data", type=str, default=str(DEFAULT_LOCAL_DATA))
    parser.add_argument("--rep-dir", type=str, default=str(DEFAULT_REP_DIR), help="Directory with error decomposition & AOA outputs.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to --rep-dir).")
    parser.add_argument("--out-stem", type=str, default=DEFAULT_OUT_STEM)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    local_xlsx = _resolve_path(args.local_data)
    rep_dir = _resolve_path(args.rep_dir)
    out_dir = _resolve_path(args.output_dir) if args.output_dir else rep_dir

    inputs = load_all_inputs(local_xlsx, rep_dir)
    saved_paths = plot_combined_2x2(*inputs, out_dir=out_dir, out_stem=args.out_stem)
    print("\nSaved 2x2 combined figure:")
    for p in saved_paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
