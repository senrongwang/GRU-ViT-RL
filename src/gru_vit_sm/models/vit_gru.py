"""ViT-GRU 时空土壤湿度回归模型定义（32×32 子窗口 + 4×4 ViT Patch + 单步空间重建）与权重加载工具。"""

from __future__ import annotations

import torch
import torch.nn as nn
from vit_pytorch.vit import ViT


class ViT_GRU_Regressor(nn.Module):
    """
    两级空间 ViT-GRU 时空土壤湿度回归模型：
    - 输入: (B, S, C, crop_h, crop_w)，默认 crop_h = crop_w = 32, C = 10（不含 SM）
    - ViT 空间编码器: 在子窗口内按 patch_size × patch_size (默认 4×4) 切分 patch，聚合为 CLS 特征
    - GRU 时序编码器: 建模 S 个时间步的动态演变，取末步隐状态 (B, gru_hidden_dim)
    - MLP 空间解码器: 重建同位置单日土壤湿度块 (B, output_channels, crop_h, crop_w) = (B, 1, 32, 32)
    """

    def __init__(
        self,
        crop_height: int = 32,
        crop_width: int = 32,
        patch_size: int = 4,
        num_channels: int = 10,
        vit_dim: int = 384,
        vit_depth: int = 12,
        vit_heads: int = 6,
        vit_mlp_dim: int = 512,
        gru_hidden_dim: int = 256,
        gru_num_layers: int = 2,
        output_channels: int = 1,
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__()
        if crop_height % patch_size != 0 or crop_width % patch_size != 0:
            raise ValueError(
                f"子窗口尺寸 ({crop_height}, {crop_width}) 必须能被 patch_size ({patch_size}) 整除。"
            )

        self.crop_height = crop_height
        self.crop_width = crop_width
        self.patch_size = patch_size
        self.output_channels = output_channels
        self.vit_dim = vit_dim
        self.gru_hidden_dim = gru_hidden_dim

        # 1. 第二级：ViT 内部 4×4 patch 空间特征编码器（使用 CLS token 聚合子窗口空间特征）
        self.vit_encoder = ViT(
            image_size=(crop_height, crop_width),
            patch_size=patch_size,
            num_classes=vit_dim,
            dim=vit_dim,
            depth=vit_depth,
            heads=vit_heads,
            mlp_dim=vit_mlp_dim,
            channels=num_channels,
            pool="cls",
        )
        self.vit_encoder.mlp_head = nn.Identity()
        self.dropout_vit = nn.Dropout(dropout_rate)

        # 2. GRU 时序动态建模
        self.gru = nn.GRU(
            input_size=vit_dim,
            hidden_size=gru_hidden_dim,
            num_layers=gru_num_layers,
            batch_first=True,
            dropout=dropout_rate if gru_num_layers > 1 else 0.0,
        )
        self.dropout_gru = nn.Dropout(dropout_rate)

        # 3. 空间重建解码器 (Many-to-One: 末步隐状态 -> (output_C, crop_h, crop_w))
        output_flat_dim = output_channels * crop_height * crop_width
        self.decoder_fc = nn.Sequential(
            nn.Linear(gru_hidden_dim, gru_hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(gru_hidden_dim * 2, output_flat_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 形状 (B, S, C, crop_h, crop_w) 的子窗口时空特征序列。
        Returns:
            形状 (B, output_channels, crop_h, crop_w) 的对应单日土壤湿度预测块。
        """
        batch_size, seq_len, channels, height, width = x.shape

        # (B*S, C, crop_h, crop_w) -> (B*S, vit_dim)
        x_reshaped = x.reshape(batch_size * seq_len, channels, height, width)
        spatial_features = self.vit_encoder(x_reshaped)
        spatial_features = self.dropout_vit(spatial_features)

        # (B, S, vit_dim) -> (B, S, gru_hidden_dim) -> 取末步 (B, gru_hidden_dim)
        gru_input = spatial_features.reshape(batch_size, seq_len, self.vit_dim)
        gru_output, _ = self.gru(gru_input)
        last_hidden = self.dropout_gru(gru_output[:, -1, :])

        # (B, gru_hidden_dim) -> (B, output_C, crop_h, crop_w)
        flat_output = self.decoder_fc(last_hidden)
        output = flat_output.reshape(
            batch_size, self.output_channels, self.crop_height, self.crop_width
        )
        return output


from .factory import build_model, count_trainable_parameters, load_model_weights
