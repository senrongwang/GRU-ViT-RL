"""多模型统一构建工厂、参数统计与权重加载工具。"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ..config import ProjectConfig
from .cnn import CNN_SM_Regressor
from .gru import GRU_SM_Regressor
from .vit import ViT_SM_Regressor


def count_trainable_parameters(model: nn.Module) -> int:
    """统计模型可训练参数总量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(cfg: ProjectConfig, device: torch.device) -> nn.Module:
    """根据 ProjectConfig.model.arch 实例化对应模型并迁移至指定设备。"""
    cfg.validate()
    mcfg = cfg.model
    arch = mcfg.arch.lower()

    if arch == "vit_gru":
        from .vit_gru import ViT_GRU_Regressor

        model: nn.Module = ViT_GRU_Regressor(
            crop_height=mcfg.crop_size,
            crop_width=mcfg.crop_size,
            patch_size=mcfg.patch_size,
            num_channels=cfg.num_channels,
            vit_dim=mcfg.vit_dim,
            vit_depth=mcfg.vit_depth,
            vit_heads=mcfg.vit_heads,
            vit_mlp_dim=mcfg.vit_mlp_dim,
            gru_hidden_dim=mcfg.gru_hidden_dim,
            gru_num_layers=mcfg.gru_num_layers,
            output_channels=mcfg.output_channels,
            dropout_rate=mcfg.dropout_rate,
        ).to(device)
        num_patches = (mcfg.crop_size // mcfg.patch_size) ** 2
        print(
            f"\n模型已构建: ViT_GRU_Regressor | 子窗口: {mcfg.crop_size}×{mcfg.crop_size} | "
            f"ViT Patch: {mcfg.patch_size}×{mcfg.patch_size} ({num_patches} patches) | "
            f"输入通道: {cfg.num_channels}（不含 SM）| 可训练参数量: {count_trainable_parameters(model):,}"
        )
        return model

    if arch == "cnn":
        model = CNN_SM_Regressor(
            num_channels=cfg.num_channels,
            sequence_length=mcfg.sequence_length,
            channels=mcfg.cnn_channels,
            receptive_field=mcfg.cnn_receptive_field,
            output_channels=mcfg.output_channels,
            dropout_rate=mcfg.dropout_rate,
            padding_mode=mcfg.cnn_padding_mode,
        ).to(device)
        rf_h, rf_w = model.compute_receptive_field()
        spatial_desc = (
            f"滑窗 {mcfg.crop_size}×{mcfg.crop_size} (stride={mcfg.stride})"
            if cfg.use_sliding_window
            else f"全幅 {cfg.data.orig_img_h}×{cfg.data.orig_img_w}"
        )
        print(
            f"\n模型已构建: CNN_SM_Regressor | 感受野: {rf_h}×{rf_w} | 通道: {list(mcfg.cnn_channels)} | "
            f"序列长度: {mcfg.sequence_length} | 输入通道: {cfg.num_channels}（不含 SM）| "
            f"空间模式: {spatial_desc} | 可训练参数量: {count_trainable_parameters(model):,}"
        )
        return model

    if arch == "gru":
        model = GRU_SM_Regressor(
            num_channels=cfg.num_channels,
            sequence_length=mcfg.sequence_length,
            hidden_dim=mcfg.gru_hidden_dim,
            num_layers=mcfg.gru_num_layers,
            output_channels=mcfg.output_channels,
            dropout_rate=mcfg.dropout_rate,
        ).to(device)
        spatial_desc = (
            f"滑窗 {mcfg.crop_size}×{mcfg.crop_size} (stride={mcfg.stride})"
            if cfg.use_sliding_window
            else f"全幅 {cfg.data.orig_img_h}×{cfg.data.orig_img_w}"
        )
        print(
            f"\n模型已构建: GRU_SM_Regressor | hidden_dim: {mcfg.gru_hidden_dim} | "
            f"num_layers: {mcfg.gru_num_layers} | 序列长度: {mcfg.sequence_length} | "
            f"输入通道: {cfg.num_channels}（不含 SM）| 空间模式: {spatial_desc} | "
            f"可训练参数量: {count_trainable_parameters(model):,}"
        )
        return model

    if arch == "vit":
        img_h, img_w = (
            (mcfg.crop_size, mcfg.crop_size)
            if cfg.use_sliding_window
            else (cfg.padded_h, cfg.padded_w)
        )
        model = ViT_SM_Regressor(
            img_size=(img_h, img_w),
            patch_size=mcfg.patch_size,
            num_channels=cfg.num_channels,
            sequence_length=mcfg.sequence_length,
            embed_dim=mcfg.vit_dim,
            num_heads=mcfg.vit_heads,
            num_layers=mcfg.vit_depth,
            mlp_dim=mcfg.vit_mlp_dim,
            output_channels=mcfg.output_channels,
            dropout_rate=mcfg.dropout_rate,
        ).to(device)
        spatial_desc = (
            f"滑窗 {mcfg.crop_size}×{mcfg.crop_size} (stride={mcfg.stride})"
            if cfg.use_sliding_window
            else f"全幅填充 {img_h}×{img_w}"
        )
        print(
            f"\n模型已构建: ViT_SM_Regressor | Patch: {mcfg.patch_size}×{mcfg.patch_size} "
            f"({model.num_patches} patches) | embed_dim: {mcfg.vit_dim} | heads: {mcfg.vit_heads} | "
            f"layers: {mcfg.vit_depth} | mlp_dim: {mcfg.vit_mlp_dim} | "
            f"序列长度: {mcfg.sequence_length} | 输入通道: {cfg.num_channels}（不含 SM）| "
            f"空间模式: {spatial_desc} | 可训练参数量: {count_trainable_parameters(model):,}"
        )
        return model

    raise ValueError(f"不支持的模型架构: {mcfg.arch}")


def load_model_weights(
    model: nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> nn.Module:
    """加载模型权重，兼容直接保存的 state_dict 或包含 model_state_dict 键的字典格式。"""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"模型权重文件不存在: {ckpt_path}")

    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location=device)

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    model.load_state_dict(state)
    model.eval()
    print(f"已成功加载模型权重: {ckpt_path}")
    return model
