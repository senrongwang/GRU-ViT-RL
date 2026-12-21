"""推理入口脚本：整段划分 GeoTIFF 导出、单日对比可视化与指定日期多波段 GeoTIFF 导出。"""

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
from gru_vit_sm.inference import (
    generate_prediction_tif,
    predict_single_day,
    predict_specific_dates,
)
from gru_vit_sm.models import build_model, load_model_weights
from gru_vit_sm.utils import find_best_checkpoint, get_device
from gru_vit_sm.visualization import (
    plot_multi_date_comparison,
    plot_single_day_comparison,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行土壤湿度预测并导出 GeoTIFF 与对比图（支持 ViT-GRU、5×5 CNN、独立 GRU 与独立 ViT）")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="YAML/JSON 配置文件路径",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="模型权重 .pth 路径")
    parser.add_argument("--preprocessor", type=str, default=None, help="预处理器 preprocessor.pkl 路径")
    parser.add_argument(
        "--splits",
        nargs="*",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="需要生成整段预测 GeoTIFF 的划分列表（传入空值可跳过）",
    )
    parser.add_argument(
        "--dates",
        nargs="*",
        default=None,
        help="指定预测日期列表，格式 YYYY-MM-DD（默认读取配置文件中的 predict.specific_dates）",
    )
    parser.add_argument("--skip-specific-dates", action="store_true", help="跳过指定日期预测与导出")
    parser.add_argument(
        "--sample-val-day",
        type=int,
        default=None,
        help="可选：可视化验证集内某一天索引（例如 50）的预测与真实值对比图",
    )
    parser.add_argument("--device", type=str, default=None, help="计算设备: auto / cuda / cpu")
    parser.add_argument("--no-plot", action="store_true", help="不生成对比图")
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

    model = build_model(cfg, device)
    load_model_weights(model, ckpt_path, device)

    pred_dir = Path(cfg.output.prediction_dir)
    fig_dir = Path(cfg.output.figure_dir)

    # 1. 生成 Train / Val / Test 整段预测 GeoTIFF（滑窗裁剪 + 重叠平均拼接）
    split_indices_map = {
        "train": (prepared.train_indices, "Prediction_Train_SM.tif"),
        "val": (prepared.val_indices, "Prediction_Validation_SM.tif"),
        "test": (prepared.test_indices, "Prediction_Test_SM.tif"),
    }
    for split in args.splits:
        indices, filename = split_indices_map[split]
        generate_prediction_tif(
            model=model,
            all_inputs_scaled=prepared.all_inputs_scaled,
            target_indices=indices,
            output_path=pred_dir / filename,
            ref_tif_path=prepared.ref_tif_path,
            preprocessor=prepared.preprocessor,
            sequence_length=cfg.model.sequence_length,
            prediction_horizon=cfg.model.prediction_horizon,
            crop_size=cfg.model.crop_size,
            stride=cfg.model.stride,
            batch_size=cfg.train.batch_size,
            device=device,
            nodata_value=cfg.predict.nodata_value,
            use_sliding_window=cfg.use_sliding_window,
        )

    # 2. 可选：单日验证集预测对比可视化
    if args.sample_val_day is not None:
        val_idx = args.sample_val_day
        if 0 <= val_idx < len(prepared.val_indices):
            overall_idx = int(prepared.val_indices[val_idx])
            pred_map, true_map, day_metrics = predict_single_day(
                model=model,
                all_inputs_scaled=prepared.all_inputs_scaled,
                sm_target_raw=prepared.sm_target_raw,
                overall_day_index=overall_idx,
                sequence_length=cfg.model.sequence_length,
                prediction_horizon=cfg.model.prediction_horizon,
                crop_size=cfg.model.crop_size,
                stride=cfg.model.stride,
                batch_size=cfg.train.batch_size,
                preprocessor=prepared.preprocessor,
                device=device,
                use_sliding_window=cfg.use_sliding_window,
            )
            print(
                f"\n验证集第 {val_idx} 天 (全局索引 {overall_idx}): "
                f"RMSE={day_metrics['rmse']:.4f}, R²={day_metrics['r2']:.4f}"
            )
            if not args.no_plot:
                plot_single_day_comparison(
                    pred_map=pred_map,
                    true_map=true_map,
                    title_suffix=f"Overall Day {overall_idx}",
                    save_path=fig_dir / f"val_day_{overall_idx}_comparison.png",
                    vmin=cfg.predict.vmin,
                    vmax=cfg.predict.vmax,
                    show=args.show,
                )
        else:
            print(
                f"警告: --sample-val-day={val_idx} 超出验证集范围 [0, {len(prepared.val_indices) - 1}]，跳过。"
            )

    # 3. 指定日期预测、多波段 GeoTIFF 导出与空间对比图
    if not args.skip_specific_dates:
        specific_tif = pred_dir / "predicted_sm_specific_dates.tif"
        result = predict_specific_dates(
            model=model,
            prepared=prepared,
            cfg=cfg,
            device=device,
            dates=args.dates,
            output_tif_path=specific_tif,
        )
        if not args.no_plot and result.predicted_maps:
            plot_multi_date_comparison(
                pred_maps=result.predicted_maps,
                true_maps=result.ground_truth_maps,
                date_strings=result.dates,
                metrics_list=result.metrics,
                save_path=fig_dir / "specific_dates_comparison.png",
                vmin=cfg.predict.vmin,
                vmax=cfg.predict.vmax,
                show=args.show,
            )


if __name__ == "__main__":
    main()
