"""独立 Vision Transformer (ViT) 空间土壤湿度回归模型（不含目标 SM 作为输入）。"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class ViT_SM_Regressor(nn.Module):
    """
    独立 Vision Transformer (ViT) 空间土壤湿度回归模型：

    - 核心结构：
      1) `patch_embed`: `Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)`；
      2) `pos_embed`: 可学习位置编码 `(1, num_patches, embed_dim)`；
      3) `transformer_encoder`: `nn.TransformerEncoder`（默认 `mlp_dim=2048`, `dropout=0.1`, `activation='relu'`）；
      4) `decoder_head`: `log2(patch_size)` 级 `(Conv2d(embed_dim, embed_dim * 4, 1) + PixelShuffle(2))`
         上采样回原分辨率，末端接 `Conv2d(embed_dim, output_channels, 3, padding=1)`。
    - 支持任意正的 2 的幂 `patch_size`（如 `configs/vit.yaml` 采用 `sliding_window` `32×32` 子窗口
      与 `patch_size=8`，共 `4×4=16` patches 及 3 级 `PixelShuffle(2)`；也兼容全幅模式如
      `img_size=(144, 176), patch_size=16` 共 `9×11=99` patches 及 4 级上采样）。
    - 支持 5D `(B, S, C, H, W)`（展平时间与通道为 `S*C`）或 4D `(B, S*C, H, W)` 输入，
      输出形状统一为 `(B, output_channels, H, W)`。
    """

    def __init__(
        self,
        img_size: Tuple[int, int] = (144, 176),
        patch_size: int = 16,
        num_channels: int = 11,
        sequence_length: int = 1,
        embed_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        mlp_dim: int = 2048,
        output_channels: int = 1,
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__()
        img_h, img_w = int(img_size[0]), int(img_size[1])
        if img_h <= 0 or img_w <= 0:
            raise ValueError(f"img_size 必须为正整数二元组，收到: {img_size}")
        if patch_size <= 0 or (patch_size & (patch_size - 1)) != 0:
            raise ValueError(
                f"PixelShuffle(2) 解码器要求 patch_size 为正的 2 的幂（如 4、8、16、32），收到: {patch_size}"
            )
        if img_h % patch_size != 0 or img_w % patch_size != 0:
            raise ValueError(
                f"img_size ({img_h}, {img_w}) 必须能被 patch_size ({patch_size}) 整除。"
            )
        if num_channels <= 0 or sequence_length <= 0 or output_channels <= 0:
            raise ValueError(
                f"num_channels ({num_channels})、sequence_length ({sequence_length}) 与 "
                f"output_channels ({output_channels}) 必须为正整数。"
            )
        if embed_dim <= 0 or num_heads <= 0 or num_layers <= 0 or mlp_dim <= 0:
            raise ValueError(
                f"embed_dim ({embed_dim})、num_heads ({num_heads})、num_layers ({num_layers}) 与 "
                f"mlp_dim ({mlp_dim}) 必须为正整数。"
            )
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) 必须能被 num_heads ({num_heads}) 整除。"
            )
        if not (0.0 <= dropout_rate < 1.0):
            raise ValueError(f"dropout_rate 必须在 [0, 1) 之间，收到: {dropout_rate}")

        self.img_height = img_h
        self.img_width = img_w
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.sequence_length = sequence_length
        self.in_channels = num_channels * sequence_length
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.mlp_dim = mlp_dim
        self.output_channels = output_channels
        self.dropout_rate = dropout_rate

        self.grid_h = img_h // patch_size
        self.grid_w = img_w // patch_size
        self.num_patches = self.grid_h * self.grid_w

        # 1. Patch Embedding
        self.patch_embed = nn.Conv2d(
            self.in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        # 2. Positional Embedding
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim))

        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout_rate,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 4. Decoder Head（log2(patch_size) 次 2× PixelShuffle 上采样；patch_size=16 时为 4 次）
        num_upsamples = int(math.log2(patch_size))
        decoder_layers: list[nn.Module] = []
        for _ in range(num_upsamples):
            decoder_layers.append(nn.Conv2d(embed_dim, embed_dim * 4, kernel_size=1))
            decoder_layers.append(nn.PixelShuffle(2))
        decoder_layers.append(nn.Conv2d(embed_dim, output_channels, kernel_size=3, padding=1))
        self.decoder_head = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 5D `(B, S, C, H, W)` 或 4D `(B, S*C, H, W)` 的纯协变量张量（不含 SM）。
        Returns:
            形状 `(B, output_channels, H, W)` 的单日土壤湿度预测图。
        """
        if x.ndim == 5:
            batch_size, seq_len, channels, height, width = x.shape
            if seq_len != self.sequence_length or channels != self.num_channels:
                raise ValueError(
                    f"输入张量形状 {tuple(x.shape)} 与模型期望 (B, {self.sequence_length}, "
                    f"{self.num_channels}, {self.img_height}, {self.img_width}) 不匹配。"
                )
            x_2d = x.reshape(batch_size, seq_len * channels, height, width)
        elif x.ndim == 4:
            batch_size, in_ch, height, width = x.shape
            if in_ch != self.in_channels:
                raise ValueError(
                    f"输入 4D 张量通道数 ({in_ch}) 与模型期望 ({self.in_channels}) 不匹配。"
                )
            x_2d = x
        else:
            raise ValueError(f"ViT_SM_Regressor 期望 4D 或 5D 输入张量，收到维度: {x.ndim}")

        if height != self.img_height or width != self.img_width:
            raise ValueError(
                f"输入空间尺寸 ({height}, {width}) 与模型初始化 img_size "
                f"({self.img_height}, {self.img_width}) 不匹配。"
            )

        patches = self.patch_embed(x_2d)  # (B, embed_dim, grid_h, grid_w)
        patches = patches.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        x_tok = patches + self.pos_embed
        x_tok = self.transformer_encoder(x_tok)
        x_map = x_tok.transpose(1, 2).reshape(batch_size, self.embed_dim, self.grid_h, self.grid_w)
        return self.decoder_head(x_map)
