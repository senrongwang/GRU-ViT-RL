"""训练曲线、逐日 R² 分布直方图与单日/多日土壤湿度空间对比绘图工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def _get_pyplot(show: bool):
    import matplotlib

    if not show:
        matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def _to_float_list(values: Sequence[object]) -> List[float]:
    return [float(v.cpu().item()) if hasattr(v, "cpu") else float(v) for v in values]


def plot_training_history(
    history: Dict[str, Sequence[float]],
    save_path: Optional[str | Path] = None,
    show: bool = False,
    model_name: str = "ViT-GRU",
) -> Optional[Path]:
    """绘制双纵轴训练/验证损失与验证 MAE / R² 曲线。"""
    plt = _get_pyplot(show)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    color_loss = "black"
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (MSE)", color=color_loss)
    ax1.plot(_to_float_list(history.get("train_loss", [])), color=color_loss, linestyle="-", label="Train Loss")
    ax1.plot(_to_float_list(history.get("val_loss", [])), color=color_loss, linestyle="--", label="Val Loss (MSE)")
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    color_metric = "tab:blue"
    ax2.set_ylabel("Metrics", color=color_metric)
    ax2.plot(_to_float_list(history.get("val_mae", [])), color=color_metric, linestyle=":", label="Val MAE")
    ax2.plot(_to_float_list(history.get("val_r2", [])), color=color_metric, linestyle="-.", label="Val R²")
    ax2.tick_params(axis="y", labelcolor=color_metric)
    ax2.legend(loc="upper right")

    plt.title(f"Training History ({model_name})")
    fig.tight_layout()

    saved: Optional[Path] = None
    if save_path is not None:
        saved = Path(save_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=150)
        print(f"训练历史曲线已保存至: {saved}")

    if show:
        plt.show()
    plt.close(fig)
    return saved


def plot_daily_r2_histogram(
    df_r2: pd.DataFrame,
    split_name: str = "test",
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """绘制指定数据集划分的逐日 R² 分布直方图。"""
    valid_r2s = df_r2["r2_score"].dropna() if "r2_score" in df_r2 else pd.Series(dtype=float)
    if valid_r2s.empty:
        print(f"警告: {split_name} 集没有有效的逐日 R² 数据，跳过绘图。")
        return None

    plt = _get_pyplot(show)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(valid_r2s, bins=20, edgecolor="black", alpha=0.75, color="skyblue")
    ax.axvline(
        valid_r2s.mean(),
        color="red",
        linestyle="--",
        label=f"Mean R² = {valid_r2s.mean():.4f}",
    )
    ax.set_xlabel("R² score")
    ax.set_ylabel(f"Number of {split_name} days")
    ax.set_title(f"R² Distribution Across {split_name.capitalize()} Days")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    saved: Optional[Path] = None
    if save_path is not None:
        saved = Path(save_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=150)
        print(f"逐日 R² 直方图已保存至: {saved}")

    if show:
        plt.show()
    plt.close(fig)
    return saved


def plot_single_day_comparison(
    pred_map: np.ndarray,
    true_map: np.ndarray,
    title_suffix: str,
    save_path: Optional[str | Path] = None,
    vmin: float = 0.0,
    vmax: float = 0.5,
    show: bool = False,
) -> Optional[Path]:
    """绘制单日预测与真实土壤湿度空间分布并排对比图。"""
    plt = _get_pyplot(show)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="grey")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    im1 = axes[0].imshow(pred_map, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    axes[0].set_title(f"Predicted SM ({title_suffix})")
    axes[0].axis("off")
    fig.colorbar(im1, ax=axes[0], label="Soil Moisture")

    im2 = axes[1].imshow(true_map, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    axes[1].set_title(f"Ground Truth SM ({title_suffix})")
    axes[1].axis("off")
    fig.colorbar(im2, ax=axes[1], label="Soil Moisture")

    fig.tight_layout()
    saved: Optional[Path] = None
    if save_path is not None:
        saved = Path(save_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=150)
        print(f"单日对比图已保存至: {saved}")

    if show:
        plt.show()
    plt.close(fig)
    return saved


def plot_multi_date_comparison(
    pred_maps: Sequence[np.ndarray],
    true_maps: Sequence[np.ndarray],
    date_strings: Sequence[str],
    metrics_list: Sequence[Dict[str, float]],
    save_path: Optional[str | Path] = None,
    vmin: float = 0.0,
    vmax: float = 0.5,
    show: bool = False,
) -> Optional[Path]:
    """绘制多个指定日期的土壤湿度预测值与真实值并排空间对比图。"""
    n_dates = len(pred_maps)
    if n_dates == 0:
        print("警告: 没有可供绘图的指定日期预测结果。")
        return None

    plt = _get_pyplot(show)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="grey", alpha=0.8)

    fig, axes = plt.subplots(
        nrows=n_dates,
        ncols=2,
        figsize=(13, n_dates * 4.8),
        constrained_layout=True,
    )
    if n_dates == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n_dates):
        ax1, ax2 = axes[i, 0], axes[i, 1]
        rmse = metrics_list[i].get("rmse", float("nan"))
        r2 = metrics_list[i].get("r2", float("nan"))
        rmse_str = f"RMSE={rmse:.4f}" if not np.isnan(rmse) else "RMSE=N/A"
        r2_str = f"R²={r2:.4f}" if not np.isnan(r2) else "R²=N/A"

        im1 = ax1.imshow(pred_maps[i], cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax1.set_title(f"Predicted SM ({date_strings[i]})\n{rmse_str}, {r2_str}")
        ax1.axis("off")

        ax2.imshow(true_maps[i], cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax2.set_title(f"Ground Truth SM ({date_strings[i]})")
        ax2.axis("off")

        fig.colorbar(im1, ax=[ax1, ax2], label="Soil Moisture (m³/m³)", fraction=0.025, pad=0.02)

    saved: Optional[Path] = None
    if save_path is not None:
        saved = Path(save_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=150)
        print(f"多日期对比图已保存至: {saved}")

    if show:
        plt.show()
    plt.close(fig)
    return saved
