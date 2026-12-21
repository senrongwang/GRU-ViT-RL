"""单独的像元级 GRU 时序土壤湿度回归模型（抽离自原始 Notebook GRUModel，不含目标 SM 作为输入）。"""

from __future__ import annotations

import torch
import torch.nn as nn


class GRU_SM_Regressor(nn.Module):
    """
    独立像元级 GRU 土壤湿度回归模型：

    - 结构严格对应原始 Notebook 中的 `GRUModel`：`nn.GRU` + `nn.Linear(hidden_dim, output_channels)`；
    - 支持两种输入形状：
      1) 5D 全幅/滑窗时空张量 `(B, S, C, H, W)`：逐像元展开为 `(B*H*W, S, C)` 独立经过 GRU，
         取末步隐状态经线性层映射后还原为 `(B, output_channels, H, W)`，
         与原始逐像元 `PixelWiseSequenceDataset` 训练在数学上完全等价；
         结合项目 `Trainer` 的掩码 MSE 损失，自动忽略海洋/无效像元与填充区域；
      2) 3D 像元序列张量 `(N, S, C)`：直接输出 `(N, output_channels)`（兼容逐像元调用）。
    """

    def __init__(
        self,
        num_channels: int = 11,
        sequence_length: int = 10,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_channels: int = 1,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        if num_channels <= 0 or sequence_length <= 0:
            raise ValueError(
                f"num_channels ({num_channels}) 与 sequence_length ({sequence_length}) 必须为正整数。"
            )
        if hidden_dim <= 0 or num_layers <= 0 or output_channels <= 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim})、num_layers ({num_layers}) 和 "
                f"output_channels ({output_channels}) 必须为正整数。"
            )
        if not (0.0 <= dropout_rate < 1.0):
            raise ValueError(f"dropout_rate 必须在 [0, 1) 之间，收到: {dropout_rate}")

        self.num_channels = num_channels
        self.sequence_length = sequence_length
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_channels = output_channels
        self.dropout_rate = dropout_rate

        self.gru = nn.GRU(
            input_size=num_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, output_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 5D `(B, S, C, H, W)` 或 3D `(N, S, C)` 的纯协变量时序张量（不含 SM）。
        Returns:
            对应 5D 输入返回 `(B, output_channels, H, W)`；对应 3D 输入返回 `(N, output_channels)`。
        """
        if x.ndim == 5:
            batch_size, seq_len, channels, height, width = x.shape
            if seq_len <= 0:
                raise ValueError(f"输入序列长度必须大于 0，收到形状: {tuple(x.shape)}")
            if channels != self.num_channels:
                raise ValueError(
                    f"输入通道数 ({channels}) 与模型期望 ({self.num_channels}) 不匹配。"
                )
            # (B, S, C, H, W) -> (B, H, W, S, C) -> (B*H*W, S, C)
            x_seq = x.permute(0, 3, 4, 1, 2).reshape(batch_size * height * width, seq_len, channels)
            gru_out, _ = self.gru(x_seq)
            last_out = gru_out[:, -1, :]
            out = self.fc(last_out)
            # (B*H*W, output_channels) -> (B, output_channels, H, W)
            return out.reshape(batch_size, height, width, self.output_channels).permute(0, 3, 1, 2)

        if x.ndim == 3:
            _, seq_len, channels = x.shape
            if seq_len <= 0:
                raise ValueError(f"输入序列长度必须大于 0，收到形状: {tuple(x.shape)}")
            if channels != self.num_channels:
                raise ValueError(
                    f"输入通道数 ({channels}) 与模型期望 ({self.num_channels}) 不匹配。"
                )
            gru_out, _ = self.gru(x)
            return self.fc(gru_out[:, -1, :])

        raise ValueError(f"GRU_SM_Regressor 期望 3D 或 5D 输入张量，收到维度: {x.ndim}")
