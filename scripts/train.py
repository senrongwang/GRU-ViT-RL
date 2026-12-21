"""训练入口脚本：加载数据、拟合预处理器、训练模型（ViT-GRU / CNN / GRU / ViT）并保存权重与训练曲线。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gru_vit_sm.config import load_config
from gru_vit_sm.data import build_dataloaders, prepare_data
from gru_vit_sm.models import build_model
from gru_vit_sm.training import Trainer
from gru_vit_sm.utils import get_device, set_seed
from gru_vit_sm.visualization import plot_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练土壤湿度时空模拟模型（支持 ViT-GRU、5×5 CNN、独立 GRU 与独立 ViT）")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="YAML/JSON 配置文件路径",
    )
    parser.add_argument("--arch", type=str, default=None, choices=["vit_gru", "cnn", "gru", "vit"], help="覆盖模型架构")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖最大训练轮数")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖 Batch Size")
    parser.add_argument("--lr", type=float, default=None, help="覆盖学习率")
    parser.add_argument("--seq-len", type=int, default=None, help="覆盖时间序列长度")
    parser.add_argument("--horizon", type=int, default=None, help="覆盖预测步长 (0=序列末日模拟, >=1=提前预测)")
    parser.add_argument("--crop-size", type=int, default=None, help="覆盖第一级滑窗子窗口尺寸（默认 32）")
    parser.add_argument("--stride", type=int, default=None, help="覆盖第一级滑窗步长（默认 16）")
    parser.add_argument("--patch-size", type=int, default=None, help="覆盖第二级 ViT 内部 Patch 尺寸（默认 4）")
    parser.add_argument("--device", type=str, default=None, help="计算设备: auto / cuda / cpu")
    parser.add_argument("--no-plot", action="store_true", help="训练结束后不绘制训练历史曲线")
    parser.add_argument("--show", action="store_true", help="弹窗展示图像")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.arch is not None:
        cfg.model.arch = args.arch
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.learning_rate = args.lr
    if args.seq_len is not None:
        cfg.model.sequence_length = args.seq_len
    if args.horizon is not None:
        cfg.model.prediction_horizon = args.horizon
    if args.crop_size is not None:
        cfg.model.crop_size = args.crop_size
    if args.stride is not None:
        cfg.model.stride = args.stride
    if args.patch_size is not None:
        cfg.model.patch_size = args.patch_size
    if args.device is not None:
        cfg.train.device = args.device
    cfg.validate()

    set_seed(cfg.train.seed)
    device = get_device(cfg.train.device)
    print(f"模型架构: {cfg.model_display_name} ({cfg.model.arch}) | 空间模式: {'sliding_window' if cfg.use_sliding_window else 'full_frame'}")
    print(f"原始图像尺寸: ({cfg.data.orig_img_h}, {cfg.data.orig_img_w}) -> 填充后尺寸: ({cfg.padded_h}, {cfg.padded_w})")
    if cfg.model.arch.lower() == "vit_gru":
        print(
            f"第一级滑窗: {cfg.model.crop_size}×{cfg.model.crop_size} (stride={cfg.model.stride}) | "
            f"第二级 ViT Patch: {cfg.model.patch_size}×{cfg.model.patch_size}"
        )
    elif cfg.model.arch.lower() == "cnn":
        rf = cfg.model.cnn_receptive_field
        print(
            f"CNN 感受野: {rf}×{rf} | 通道配置: {cfg.model.cnn_channels} | "
            f"边界填充: {cfg.model.cnn_padding_mode}"
        )
    elif cfg.model.arch.lower() == "gru":
        print(
            f"独立 GRU: hidden_dim={cfg.model.gru_hidden_dim} | "
            f"num_layers={cfg.model.gru_num_layers} | dropout={cfg.model.dropout_rate}"
        )
    elif cfg.model.arch.lower() == "vit":
        print(
            f"独立 ViT: patch_size={cfg.model.patch_size} | embed_dim={cfg.model.vit_dim} | "
            f"heads={cfg.model.vit_heads} | layers={cfg.model.vit_depth} | "
            f"mlp_dim={cfg.model.vit_mlp_dim} | dropout={cfg.model.dropout_rate}"
        )
    print(
        f"输入通道 ({cfg.num_channels} 通道，不含 SM): {cfg.feature_names} | "
        f"序列长度: {cfg.model.sequence_length} | 预测步长: {cfg.model.prediction_horizon}"
    )

    prepared = prepare_data(cfg)
    loaders = build_dataloaders(prepared, cfg, device=device, splits=("train", "val"))

    # 保存预处理器与解析后的配置，供 evaluate / predict 复用
    ckpt_dir = Path(cfg.output.checkpoint_dir)
    prepared.preprocessor.save(ckpt_dir / "preprocessor.pkl")
    cfg.save_json(ckpt_dir / "resolved_config.json")

    model = build_model(cfg, device)
    trainer = Trainer(model=model, cfg=cfg, device=device)
    result = trainer.fit(loaders["train"], loaders["val"])

    if not args.no_plot:
        fig_path = Path(cfg.output.figure_dir) / "training_history.png"
        plot_training_history(
            result.history,
            save_path=fig_path,
            show=args.show,
            model_name=cfg.model_display_name,
        )


if __name__ == "__main__":
    main()
