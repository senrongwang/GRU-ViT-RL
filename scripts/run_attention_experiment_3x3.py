"""3 x 3 layout variant of Fig. 3 (and compact 2 x 3 diagnostic panels) for the full-season attention experiment.

Derived from `scripts/run_attention_experiment.py` (the original script, figures and files are NOT modified).
All heavy computation / helpers are reused from the original module; this script only re-renders figures
from the cached 383-day arrays and writes them to a NEW output directory.

Fig3_attention_seasonal_3x3 (rows & columns strictly aligned, every colorbar placed BELOW its map):
    Row 1 (DJF):  (a) DJF Precipitation | (b) DJF Attention | (c) DJF dMAE
    Row 2 (JJA):  (d) JJA Precipitation | (e) JJA Attention | (f) JJA dMAE
    Row 3 (383d): (g) Attention vs. Distance | (h) Patch10 Daily R | (i) Patch10 Daily RMSE
attention_diagnostic_panels_2x3:
    Row 1: (a) MAM Attention | (b) SON Attention | (c) All-Year dMAE
    Row 2: (d) MAM dMAE      | (e) SON dMAE      | (f) Layer-Wise Attention Distance

Usage:
    python scripts/run_attention_experiment_3x3.py
    (requires outputs/attention_experiment/_plot_cache.npz & attention_experiment_summary.json produced by
     `python scripts/run_attention_experiment.py`)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_attention_experiment as base  # noqa: E402

FONT_PT = base.FONT_PT
SEASON_ORDER = base.SEASON_ORDER
SEASON_SHORT = base.SEASON_SHORT
SEASON_COLORS = base.SEASON_COLORS
SEASON_MARKERS = base.SEASON_MARKERS
SEASON_LINESTYLES = base.SEASON_LINESTYLES
CNN_FACE, CNN_EDGE = "#F2C6C2", "#C0392B"
VIT_FACE, VIT_EDGE = "#8FB4DC", "#1F5A99"
LON_TICKS = [109.0, 110.0, 111.0]
LAT_TICKS = [38.0, 38.8, 39.6]
DMAE_LIM = 0.025


class InchLayout:
    """Place axes in absolute inches (origin bottom-left) for exact row/column alignment."""

    def __init__(self, fig: plt.Figure) -> None:
        self.fig = fig
        self.w, self.h = fig.get_size_inches()

    def add(self, x: float, y: float, w: float, h: float) -> plt.Axes:
        return self.fig.add_axes([x / self.w, y / self.h, w / self.w, h / self.h])


def draw_map(
    ax: plt.Axes,
    data: np.ndarray,
    extent: Sequence[float],
    cmap: str,
    norm: Normalize,
    title: str,
    show_ylabels: bool,
    patch_grid: bool = False,
):
    im = ax.imshow(data, cmap=cmap, norm=norm, extent=extent, origin="upper", interpolation="nearest", aspect="auto")
    lon_min, lon_max, lat_min, lat_max = extent
    if patch_grid:
        for xe in np.linspace(lon_min, lon_max, 9)[1:-1]:
            ax.axvline(xe, color="#000000", linewidth=0.75, alpha=0.55)
        for ye in np.linspace(lat_min, lat_max, 9)[1:-1]:
            ax.axhline(ye, color="#000000", linewidth=0.75, alpha=0.55)
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_xticks(LON_TICKS)
    ax.set_yticks(LAT_TICKS)
    ax.set_xticklabels([f"{x:.0f}°E" for x in LON_TICKS], fontsize=FONT_PT, color="#000000")
    if show_ylabels:
        ax.set_yticklabels([f"{y:.1f}°N" for y in LAT_TICKS], fontsize=FONT_PT, color="#000000")
    else:
        ax.set_yticklabels([])
    ax.tick_params(pad=4)
    ax.set_title(title, fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)
    return im


def add_hcbar(fig, cax, im, ticks, ticklabels, label, extend) -> None:
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend=extend)
    cb.set_ticks(ticks)
    cb.set_ticklabels(ticklabels)
    cb.ax.tick_params(labelsize=FONT_PT, color="#000000", labelcolor="#000000", pad=3, length=4.5, width=1.1)
    cb.outline.set_edgecolor("#000000")
    cb.outline.set_linewidth(1.1)
    cb.set_label(label, fontsize=FONT_PT, color="#000000", labelpad=4)


def season_dmae(cnn, vit, smap, mask) -> np.ndarray:
    return np.abs(cnn[mask] - smap[mask]).mean(axis=0) - np.abs(vit[mask] - smap[mask]).mean(axis=0)


def draw_attention_distance(ax, dist_bins_info: List[Dict[str, object]], title: str) -> None:
    ax.axvspan(0.0, 45.0, color="#DCDCDC", alpha=0.70, zorder=1)
    ax.axvline(45.0, color="#000000", linestyle="--", linewidth=1.4, zorder=2)
    ax.axhline(1.0 / 64.0, color="#555555", linestyle="-.", linewidth=1.2, zorder=2)
    centers = np.array([b["center_km"] for b in dist_bins_info], dtype=np.float64)
    for sname in SEASON_ORDER:
        means = np.array([b[f"{SEASON_SHORT[sname]}_mean"] for b in dist_bins_info], dtype=np.float64)
        sds = np.array([b[f"{SEASON_SHORT[sname]}_sd"] for b in dist_bins_info], dtype=np.float64)
        col = SEASON_COLORS[sname]
        ax.plot(centers, means, color=col, linestyle=SEASON_LINESTYLES[sname], marker=SEASON_MARKERS[sname],
                markersize=6.5, linewidth=2.2, label=SEASON_SHORT[sname], zorder=4)
        ax.fill_between(centers, means - sds, means + sds, color=col, alpha=0.11, linewidth=0.0, zorder=3)
    ax.text(22.5, 0.0124, "CNN\nRF", ha="center", va="bottom", fontsize=FONT_PT, fontweight="bold",
            color="#000000", linespacing=0.95, zorder=6)
    ax.set_xlim(-6.0, 330.0)
    ax.set_ylim(0.0110, 0.0258)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_yticks([0.012, 0.018, 0.024])
    ax.set_yticklabels(["0.012", "0.018", "0.024"], fontsize=FONT_PT, color="#000000")
    ax.tick_params(axis="both", labelsize=FONT_PT, pad=4)
    ax.set_xlabel("Distance (km)", fontsize=FONT_PT, color="#000000", labelpad=5)
    ax.set_ylabel("Attention Weight", fontsize=FONT_PT, color="#000000", labelpad=6)
    ax.set_title(title, fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)
    ax.grid(True, linestyle=":", linewidth=0.8, color="#AAAAAA", alpha=0.7)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.16, 0.99), ncol=2, frameon=True, facecolor="#FFFFFF",
                    edgecolor="#000000", framealpha=0.92, fontsize=FONT_PT, handlelength=1.4,
                    columnspacing=0.6, handletextpad=0.35, borderpad=0.25)
    leg.get_frame().set_linewidth(0.9)


def draw_seasonal_bars(ax, rows, metric: str, ylabel: str, title: str, legend: bool) -> None:
    """Grouped bars (Mean ± SD of daily metric) per season for CNN-5x5 vs. GRU-ViT on Patch10."""
    x = np.arange(len(SEASON_ORDER), dtype=np.float64)
    w = 0.34
    tops, bots = [], []
    for s_i, sname in enumerate(SEASON_ORDER):
        r = base._lookup(rows, "Patch10", sname)
        for off, key, face, edge in [(-w / 2, "cnn", CNN_FACE, CNN_EDGE), (w / 2, "vit", VIT_FACE, VIT_EDGE)]:
            m = float(r[f"daily_{key}_{metric}_mean"])
            sd = float(r[f"daily_{key}_{metric}_std"])
            ax.bar(x[s_i] + off, m, width=w, color=face, edgecolor=edge, linewidth=1.4, zorder=2)
            ax.errorbar(x[s_i] + off, m, yerr=sd, fmt="none", ecolor=edge, elinewidth=1.6, capsize=3.5,
                        capthick=1.4, zorder=3)
            tops.append(m + sd)
            bots.append(m - sd)
    if metric == "R":
        lo = max(0.0, np.floor((min(bots) - 0.05) * 10) / 10)
        ax.set_ylim(lo, max(tops) + (max(tops) - lo) * 0.32)
    else:
        ax.set_ylim(0.0, max(tops) * 1.35)
    ax.set_xlim(-0.55, len(SEASON_ORDER) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([SEASON_SHORT[s] for s in SEASON_ORDER], fontsize=FONT_PT, color="#000000")
    ax.tick_params(axis="both", labelsize=FONT_PT, pad=4)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.set_xlabel("Season (2022–2023)", fontsize=FONT_PT, color="#000000", labelpad=5)
    ax.set_ylabel(ylabel, fontsize=FONT_PT, color="#000000", labelpad=6)
    ax.set_title(title, fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8, color="#AAAAAA", alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    if legend:
        leg = ax.legend(
            handles=[
                Patch(facecolor=CNN_FACE, edgecolor=CNN_EDGE, linewidth=1.4, label="CNN-5×5"),
                Patch(facecolor=VIT_FACE, edgecolor=VIT_EDGE, linewidth=1.4, label="GRU-ViT"),
            ],
            loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, frameon=True, facecolor="#FFFFFF",
            edgecolor="#000000", framealpha=0.92, fontsize=FONT_PT, handlelength=1.1, columnspacing=0.8,
            handletextpad=0.35, borderpad=0.22,
        )
        leg.get_frame().set_linewidth(0.9)


def save_fig(fig, save_stem: Path, tag: str) -> None:
    save_stem.parent.mkdir(parents=True, exist_ok=True)
    for suf in (".png", ".pdf"):
        fig.savefig(save_stem.with_suffix(suf), dpi=600, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {tag} -> {save_stem.with_suffix('.png')} & .pdf")


# Common inch grid (3 columns): map width 4.0 in, column gap leaves room for row-3 y-labels
COL_X = [1.15, 6.40, 11.65]
MAP_W, MAP_H = 4.0, 3.3
CB_H = 0.17
CB_DROP = 0.62   # distance from map bottom to colorbar bottom (room for lon tick labels)
ROW_GAP = 1.08   # distance from colorbar bottom to next row's axes top (cb ticks + label + title)


def render_fig3_3x3(precip_15, p2p_rollout_15, cnn_p10_15, vit_p10_15, smap_p10_15, seasons_15,
                    bounds_wgs84, seasonal_rows_15, dist_bins_info, save_stem: Path) -> None:
    base.configure_grsl_style()
    extent = [bounds_wgs84["lon_min"], bounds_wgs84["lon_max"], bounds_wgs84["lat_min"], bounds_wgs84["lat_max"]]

    row3_h = 3.0
    y_row3 = 0.40
    y_row2 = y_row3 + row3_h + ROW_GAP + CB_DROP
    y_row1 = y_row2 + MAP_H + ROW_GAP + CB_DROP
    fig_h = y_row1 + MAP_H + 0.55
    fig = plt.figure(figsize=(15.9, fig_h), dpi=300)
    L = InchLayout(fig)

    a8 = p2p_rollout_15.mean(axis=1).reshape(-1, 8, 8)
    attn_norm = Normalize(0.0, 0.095)
    dmae_norm = TwoSlopeNorm(vmin=-DMAE_LIM, vcenter=0.0, vmax=DMAE_LIM)
    letters = iter("abcdef")

    for season, short, y_map, p_max, p_ticks, p_lbls in [
        ("Winter (DJF)", "DJF", y_row1, 0.5, [0.0, 0.25, 0.5], ["0", "0.25", "0.5"]),
        ("Summer (JJA)", "JJA", y_row2, 3.0, [0, 1, 2, 3], ["0", "1", "2", "3"]),
    ]:
        sm = seasons_15 == season
        nd = int(sm.sum())
        ax_p, ax_a, ax_d = (L.add(x, y_map, MAP_W, MAP_H) for x in COL_X)
        im_p = draw_map(ax_p, precip_15[sm].mean(axis=0), extent, "Blues", Normalize(0.0, p_max),
                        f"({next(letters)}) {short} Precipitation ({nd} d)", show_ylabels=True)
        im_a = draw_map(ax_a, a8[sm].mean(axis=0), extent, "YlOrRd", attn_norm,
                        f"({next(letters)}) {short} Attention ({nd} d)", show_ylabels=False, patch_grid=True)
        im_d = draw_map(ax_d, season_dmae(cnn_p10_15, vit_p10_15, smap_p10_15, sm), extent, "RdBu", dmae_norm,
                        rf"({next(letters)}) {short} $\Delta\mathrm{{MAE}}$ ({nd} d)", show_ylabels=False)

        y_cb = y_map - CB_DROP
        add_hcbar(fig, L.add(COL_X[0], y_cb, MAP_W, CB_H), im_p, p_ticks, p_lbls, "Precipitation (mm/d)", "max")
        add_hcbar(fig, L.add(COL_X[1], y_cb, MAP_W, CB_H), im_a, [0.00, 0.03, 0.06, 0.09],
                  ["0.00", "0.03", "0.06", "0.09"], "Attention Rollout Weight", "max")
        add_hcbar(fig, L.add(COL_X[2], y_cb, MAP_W, CB_H), im_d, [-0.02, 0.0, 0.02], ["-0.02", "0", "+0.02"],
                  r"$\Delta\mathrm{MAE}$ (m$^3$/m$^3$)", "both")

    n_all = len(seasons_15)
    # Row 3 plot axes keep the same column x-positions/widths as the maps for perfect alignment
    ax_g = L.add(COL_X[0], y_row3, MAP_W, row3_h)
    draw_attention_distance(ax_g, dist_bins_info, f"(g) Attention Distance Profile ({n_all} d)")
    ax_h = L.add(COL_X[1], y_row3, MAP_W, row3_h)
    draw_seasonal_bars(ax_h, seasonal_rows_15, "R", "Daily R", f"(h) Patch10 Daily R ({n_all} d)", legend=True)
    ax_i = L.add(COL_X[2], y_row3, MAP_W, row3_h)
    draw_seasonal_bars(ax_i, seasonal_rows_15, "RMSE", "Daily RMSE (m³/m³)",
                       f"(i) Patch10 Daily RMSE ({n_all} d)", legend=True)

    save_fig(fig, save_stem, "Fig. 3 (3x3)")


def render_diagnostics_2x3(p2p_rollout_15, layer_dist_km, cnn_p10_15, vit_p10_15, smap_p10_15, seasons_15,
                     bounds_wgs84, save_stem: Path) -> None:
    base.configure_grsl_style()
    extent = [bounds_wgs84["lon_min"], bounds_wgs84["lon_max"], bounds_wgs84["lat_min"], bounds_wgs84["lat_max"]]

    y_row2 = 0.40 + CB_DROP
    y_row1 = y_row2 + MAP_H + ROW_GAP + CB_DROP
    fig_h = y_row1 + MAP_H + 0.55
    fig = plt.figure(figsize=(15.9, fig_h), dpi=300)
    L = InchLayout(fig)

    a8 = p2p_rollout_15.mean(axis=1).reshape(-1, 8, 8)
    attn_norm = Normalize(0.0, 0.095)
    dmae_norm = TwoSlopeNorm(vmin=-DMAE_LIM, vcenter=0.0, vmax=DMAE_LIM)
    sm_mam = seasons_15 == "Spring (MAM)"
    sm_son = seasons_15 == "Autumn (SON)"
    sm_all = np.ones(len(seasons_15), dtype=bool)
    n_mam, n_son, n_all = int(sm_mam.sum()), int(sm_son.sum()), len(seasons_15)
    dmae_ticks, dmae_lbls = [-0.02, 0.0, 0.02], ["-0.02", "0", "+0.02"]
    dmae_label = r"$\Delta\mathrm{MAE}$ (m$^3$/m$^3$)"

    # Row 1: MAM Attention | SON Attention | All-Year dMAE
    ax_a, ax_b, ax_c = (L.add(x, y_row1, MAP_W, MAP_H) for x in COL_X)
    im_a = draw_map(ax_a, a8[sm_mam].mean(axis=0), extent, "YlOrRd", attn_norm,
                    f"(a) MAM Attention ({n_mam} d)", show_ylabels=True, patch_grid=True)
    im_b = draw_map(ax_b, a8[sm_son].mean(axis=0), extent, "YlOrRd", attn_norm,
                    f"(b) SON Attention ({n_son} d)", show_ylabels=False, patch_grid=True)
    im_c = draw_map(ax_c, season_dmae(cnn_p10_15, vit_p10_15, smap_p10_15, sm_all), extent, "RdBu", dmae_norm,
                    rf"(c) All-Year $\Delta\mathrm{{MAE}}$ ({n_all} d)", show_ylabels=False)
    y_cb = y_row1 - CB_DROP
    for x, im in [(COL_X[0], im_a), (COL_X[1], im_b)]:
        add_hcbar(fig, L.add(x, y_cb, MAP_W, CB_H), im, [0.00, 0.03, 0.06, 0.09],
                  ["0.00", "0.03", "0.06", "0.09"], "Attention Rollout Weight", "max")
    add_hcbar(fig, L.add(COL_X[2], y_cb, MAP_W, CB_H), im_c, dmae_ticks, dmae_lbls, dmae_label, "both")

    # Row 2: MAM dMAE | SON dMAE | Layer-wise attention distance
    ax_d = L.add(COL_X[0], y_row2, MAP_W, MAP_H)
    ax_e = L.add(COL_X[1], y_row2, MAP_W, MAP_H)
    im_d = draw_map(ax_d, season_dmae(cnn_p10_15, vit_p10_15, smap_p10_15, sm_mam), extent, "RdBu", dmae_norm,
                    rf"(d) MAM $\Delta\mathrm{{MAE}}$ ({n_mam} d)", show_ylabels=True)
    im_e = draw_map(ax_e, season_dmae(cnn_p10_15, vit_p10_15, smap_p10_15, sm_son), extent, "RdBu", dmae_norm,
                    rf"(e) SON $\Delta\mathrm{{MAE}}$ ({n_son} d)", show_ylabels=False)
    y_cb2 = y_row2 - CB_DROP
    for x, im in [(COL_X[0], im_d), (COL_X[1], im_e)]:
        add_hcbar(fig, L.add(x, y_cb2, MAP_W, CB_H), im, dmae_ticks, dmae_lbls, dmae_label, "both")

    # (f) spans map + colorbar height so its x-label sits at the colorbar-label level
    ax_f = L.add(COL_X[2], y_row2, MAP_W, MAP_H)
    layers_x = np.arange(1, layer_dist_km.shape[1] + 1)
    ax_f.axhspan(0.0, 45.0, color="#DCDCDC", alpha=0.70, zorder=1)
    ax_f.axhline(45.0, color="#000000", linestyle="--", linewidth=1.4, zorder=2)
    ax_f.axhline(148.9, color="#555555", linestyle="-.", linewidth=1.2, zorder=2)
    for sname in SEASON_ORDER:
        sm = seasons_15 == sname
        m_l = layer_dist_km[sm].mean(axis=0)
        sd_l = layer_dist_km[sm].std(axis=0)
        col = SEASON_COLORS[sname]
        ax_f.plot(layers_x, m_l, color=col, linestyle=SEASON_LINESTYLES[sname], marker=SEASON_MARKERS[sname],
                  ms=6.5, lw=2.2, label=SEASON_SHORT[sname], zorder=4)
        ax_f.fill_between(layers_x, m_l - sd_l, m_l + sd_l, color=col, alpha=0.11, lw=0.0, zorder=3)
    ax_f.text(6.5, 22.5, "CNN RF (≤45 km)", ha="center", va="center", fontsize=FONT_PT, fontweight="bold",
              color="#000000")
    ax_f.text(12.3, 156.0, "Uniform", ha="right", va="bottom", fontsize=FONT_PT, color="#000000")
    ax_f.set_xlim(0.5, 12.5)
    ax_f.set_ylim(0.0, 200.0)
    ax_f.set_xticks([1, 3, 5, 7, 9, 11])
    ax_f.set_yticks([0, 45, 90, 135, 180])
    ax_f.tick_params(labelsize=FONT_PT, pad=4)
    ax_f.set_xlabel("ViT Encoder Layer", fontsize=FONT_PT, color="#000000", labelpad=5)
    ax_f.set_ylabel("Attention Distance (km)", fontsize=FONT_PT, color="#000000", labelpad=6)
    ax_f.set_title(f"(f) Layer-Wise Distance ({n_all} d)", fontsize=FONT_PT, fontweight="bold", color="#000000", pad=8)
    ax_f.grid(True, linestyle=":", linewidth=0.8, color="#AAAAAA", alpha=0.7)
    leg = ax_f.legend(loc="center left", bbox_to_anchor=(0.02, 0.52), ncol=2, frameon=True, facecolor="#FFFFFF",
                      edgecolor="#000000", fontsize=FONT_PT, handlelength=1.4, columnspacing=0.6,
                      handletextpad=0.35, borderpad=0.25)
    leg.get_frame().set_linewidth(0.9)

    save_fig(fig, save_stem, "Diagnostic panels (2x3)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3x3 Fig. 3 and 2x3 diagnostic panels from cached attention results.")
    parser.add_argument("--cache-dir", type=str, default="outputs/attention_experiment",
                        help="Directory holding _plot_cache.npz & attention_experiment_summary.json (read-only).")
    parser.add_argument("--output-dir", type=str, default="outputs/attention_experiment_3x3")
    args = parser.parse_args()

    cache_dir = (base.PROJECT_ROOT / args.cache_dir).resolve()
    out_dir = (base.PROJECT_ROOT / args.output_dir).resolve()
    if out_dir == cache_dir:
        raise SystemExit("--output-dir must differ from --cache-dir to avoid overwriting original figures.")
    cache_npz = cache_dir / "_plot_cache.npz"
    summary_json = cache_dir / "attention_experiment_summary.json"
    if not (cache_npz.exists() and summary_json.exists()):
        raise SystemExit(f"Cache not found in {cache_dir}; run scripts/run_attention_experiment.py first.")

    c = np.load(cache_npz, allow_pickle=True)
    meta = json.loads(summary_json.read_text(encoding="utf-8"))
    bounds = meta["patch10_cross_validation"]["outer_bounds_wgs84"]

    render_fig3_3x3(
        precip_15=c["precip_15"], p2p_rollout_15=c["p2p_15"], cnn_p10_15=c["cnn_p10_15"],
        vit_p10_15=c["vit_p10_15"], smap_p10_15=c["smap_p10_15"], seasons_15=c["seasons_15"],
        bounds_wgs84=bounds, seasonal_rows_15=meta["seasonal_metrics_last15"],
        dist_bins_info=meta["attention_distance_profile_by_bin"],
        save_stem=out_dir / "Fig3_attention_seasonal_3x3",
    )
    render_diagnostics_2x3(
        p2p_rollout_15=c["p2p_15"], layer_dist_km=c["layer_dist_9km"], cnn_p10_15=c["cnn_p10_15"],
        vit_p10_15=c["vit_p10_15"], smap_p10_15=c["smap_p10_15"], seasons_15=c["seasons_15"],
        bounds_wgs84=bounds, save_stem=out_dir / "attention_diagnostic_panels_2x3",
    )


if __name__ == "__main__":
    main()
