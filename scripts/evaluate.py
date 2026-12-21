"""评估入口脚本：整体指标评估（缩放 + 物理尺度）与逐日空间 R² 统计及直方图绘制。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gru_vit_sm.config import load_config
from gru_vit_sm.data import DataPreprocessor, build_dataloaders, prepare_data
from gru_vit_sm.evaluation import evaluate_daily_r2, evaluate_loader
from gru_vit_sm.models import build_model, load_model_weights
from gru_vit_sm.utils import find_best_checkpoint, get_device, save_json
from gru_vit_sm.visualization import plot_daily_r2_histogram


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估土壤湿度模拟模型（支持 ViT-GRU、5×5 CNN、独立 GRU 与独立 ViT）")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="YAML/JSON 配置文件路径",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="模型权重 .pth 路径（默认自动定位最佳权重）")
    parser.add_argument(
        "--preprocessor",
        type=str,
        default=None,
        help="预处理器 preprocessor.pkl 路径（若不提供则尝试自动加载或按训练集重新拟合）",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        choices=["train", "val", "test"],
        help="需要评估的数据集划分列表",
    )
    parser.add_argument("--daily-r2", action="store_true", help="是否计算并导出逐日空间 R² CSV 与直方图")
    parser.add_argument("--device", type=str, default=None, help="计算设备: auto / cuda / cpu")
    parser.add_argument("--no-plot", action="store_true", help="不绘制逐日 R² 直方图")
    parser.add_argument("--show", action="store_true", help="弹窗展示图像")
    return parser.parse_args()


def _load_optional_preprocessor(cfg, explicit_path: str | None) -> DataPreprocessor | None:
    if explicit_path is not None:
        return DataPreprocessor.load(explicit_path)
    default_path = Path(cfg.output.checkpoint_dir) / "preprocessor.pkl"
    if default_path.exists():
        print(f"自动加载已保存的预处理器: {default_path}")
        return DataPreprocessor.load(default_path)
    print(f"提示: 未找到 {default_path}，将基于训练集重新拟合预处理器。")
    return None


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.device is not None:
        cfg.train.device = args.device
    cfg.validate()

    device = get_device(cfg.train.device)
    ckpt_path = find_best_checkpoint(cfg.output.checkpoint_dir, args.checkpoint)
    preprocessor = _load_optional_preprocessor(cfg, args.preprocessor)

    prepared = prepare_data(cfg, preprocessor=preprocessor)
    loaders = build_dataloaders(prepared, cfg, device=device, splits=args.splits)

    model = build_model(cfg, device)
    load_model_weights(model, ckpt_path, device)

    eval_dir = Path(cfg.output.evaluation_dir)
    fig_dir = Path(cfg.output.figure_dir)
    split_indices_map = {
        "train": prepared.train_indices,
        "val": prepared.val_indices,
        "test": prepared.test_indices,
    }

    summary = {}
    for split in args.splits:
        loader = loaders.get(split)
        if loader is None:
            print(f"警告: {split} DataLoader 为空，跳过评估。")
            continue

        metrics = evaluate_loader(
            model=model,
            dataloader=loader,
            device=device,
            preprocessor=prepared.preprocessor,
            split_name=split,
        )
        summary[split] = metrics

        if args.daily_r2:
            csv_path = eval_dir / f"r2_per_{split}_day.csv"
            df_r2 = evaluate_daily_r2(
                model=model,
                all_inputs_scaled=prepared.all_inputs_scaled,
                sm_target_raw=prepared.sm_target_raw,
                split_indices=split_indices_map[split],
                sequence_length=cfg.model.sequence_length,
                prediction_horizon=cfg.model.prediction_horizon,
                crop_size=cfg.model.crop_size,
                stride=cfg.model.stride,
                batch_size=cfg.train.batch_size,
                preprocessor=prepared.preprocessor,
                device=device,
                split_name=split,
                save_csv_path=csv_path,
                use_sliding_window=cfg.use_sliding_window,
            )
            if not args.no_plot:
                plot_daily_r2_histogram(
                    df_r2=df_r2,
                    split_name=split,
                    save_path=fig_dir / f"r2_histogram_{split}.png",
                    show=args.show,
                )

    summary_path = eval_dir / "evaluation_summary.json"
    save_json(summary, summary_path)
    print(f"\n评估汇总已保存至: {summary_path}")


if __name__ == "__main__":
    main()
