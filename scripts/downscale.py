"""1km 空间降尺度推理入口脚本（支持单切片或整目录批量推理）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gru_vit_sm.config import load_config
from gru_vit_sm.data import DataPreprocessor, prepare_data
from gru_vit_sm.inference import downscale_directory, downscale_tile
from gru_vit_sm.models import build_model, load_model_weights
from gru_vit_sm.utils import find_best_checkpoint, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用训练好的土壤湿度模型（ViT-GRU 或 5×5 CNN）对 1km 切片进行降尺度")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="YAML/JSON 配置文件路径",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="模型权重 .pth 路径")
    parser.add_argument("--preprocessor", type=str, default=None, help="训练集保存的 preprocessor.pkl 路径")
    parser.add_argument(
        "--fit-preprocessor-from-train",
        action="store_true",
        help="若尚未保存 preprocessor.pkl，可临时加载 9km 训练集拟合预处理器",
    )
    parser.add_argument("--tile-dir", type=str, default=None, help="1km 切片根目录（覆盖配置 downscale.tile_dir）")
    parser.add_argument("--tile-name", type=str, default=None, help="单个切片文件名（例如 tile_5_4.tif）")
    parser.add_argument("--all-tiles", action="store_true", help="批量处理目录下所有切片")
    parser.add_argument("--output-dir", type=str, default=None, help="降尺度输出目录")
    parser.add_argument("--device", type=str, default=None, help="计算设备: auto / cuda / cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.device is not None:
        cfg.train.device = args.device
    cfg.validate()

    device = get_device(cfg.train.device)
    ckpt_path = find_best_checkpoint(cfg.output.checkpoint_dir, args.checkpoint)

    preprocessor_path = (
        Path(args.preprocessor)
        if args.preprocessor is not None
        else Path(cfg.output.checkpoint_dir) / "preprocessor.pkl"
    )
    if preprocessor_path.exists():
        preprocessor = DataPreprocessor.load(preprocessor_path)
    elif args.fit_preprocessor_from_train:
        print("未找到已保存的预处理器，正在从 9km 训练集拟合...")
        prepared = prepare_data(cfg)
        preprocessor = prepared.preprocessor
        preprocessor.save(preprocessor_path)
    else:
        raise FileNotFoundError(
            f"未找到预处理器文件: {preprocessor_path}。"
            "请先运行 scripts/train.py，或通过 --preprocessor 指定路径，或附加 --fit-preprocessor-from-train。"
        )

    model = build_model(cfg, device)
    load_model_weights(model, ckpt_path, device)

    if args.all_tiles:
        downscale_directory(
            model=model,
            preprocessor=preprocessor,
            cfg=cfg,
            device=device,
            tile_dir=args.tile_dir,
            output_dir=args.output_dir,
        )
    else:
        out_path = None
        if args.output_dir is not None:
            tile_stem = Path(args.tile_name or cfg.downscale.tile_name).stem
            out_path = Path(args.output_dir) / f"predicted_sm_{tile_stem}.tif"
        downscale_tile(
            model=model,
            preprocessor=preprocessor,
            cfg=cfg,
            device=device,
            tile_name=args.tile_name,
            tile_dir=args.tile_dir,
            output_path=out_path,
        )


if __name__ == "__main__":
    main()
