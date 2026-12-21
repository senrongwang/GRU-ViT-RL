"""严格 5×5 空间感受野的像元级 2D CNN 土壤湿度回归模型（不含目标 SM 作为输入自变量）。"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SafeSpatialPad2d(nn.Module):
    """兼容 PyTorch 2.1 CUDA BF16 的 2D replicate/reflect 边界填充层。"""

    def __init__(self, pad: int, mode: str) -> None:
        super().__init__()
        self.pad = pad
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.pad
        if p == 0:
            return x
        if self.mode == "replicate":
            left = x[..., :1].expand(*x.shape[:-1], p)
            right = x[..., -1:].expand(*x.shape[:-1], p)
            x = torch.cat([left, x, right], dim=-1)
            top = x[..., :1, :].expand(*x.shape[:-2], p, x.shape[-1])
            bottom = x[..., -1:, :].expand(*x.shape[:-2], p, x.shape[-1])
            return torch.cat([top, x, bottom], dim=-2)
        if x.dtype == torch.bfloat16:
            return F.pad(x.float(), (p, p, p, p), mode=self.mode).to(x.dtype)
        return F.pad(x, (p, p, p, p), mode=self.mode)


class CNN_SM_Regressor(nn.Module):
    """
    严格固定空间感受野（默认 5×5）的全卷积土壤湿度回归网络：

    - 通道容量继承自 Benchmark_models/cnn_model.py 的四阶段设计（默认 64 -> 128 -> 256 -> 512 -> 1）
      与 Conv2d + BatchNorm2d + ReLU 范式；
    - 移除了原代码破坏空间分辨率的 MaxPool2d(2, 2) 与全局平均池化 AdaptiveAvgPool2d(1, 1)，
      改为保持原始空间分辨率的逐像元回归输出；
    - 感受野严格控制为 receptive_field × receptive_field（默认 5×5）：
      前 n_3x3 = (RF - 1) // 2 层采用 kernel_size=3, stride=1, padding=1（RF=5 时恰好为前 2 层，
      累计感受野 = 1 + 2 * (3 - 1) = 5），后续通道映射层与回归头全部采用 kernel_size=1，
      因此任意输出像元 (r, c) 严格只依赖其 5×5 局部空间邻域 [r-2:r+3, c-2:c+3]；
    - 输入为纯协变量张量（严禁包含 SM）：
      支持 5D (B, S, C, H, W)（将时间步 S 与通道 C 展平为 S*C）或 4D (B, S*C, H, W)，
      默认 S=1（纯当日空间基线），输出形状统一为 (B, output_channels, H, W)。
    """

    def __init__(
        self,
        num_channels: int = 11,
        sequence_length: int = 1,
        channels: Sequence[int] = (64, 128, 256, 512),
        receptive_field: int = 5,
        output_channels: int = 1,
        dropout_rate: float = 0.1,
        padding_mode: str = "replicate",
    ) -> None:
        super().__init__()
        if num_channels <= 0 or sequence_length <= 0:
            raise ValueError(
                f"num_channels ({num_channels}) 与 sequence_length ({sequence_length}) 必须为正整数。"
            )
        if receptive_field <= 0 or receptive_field % 2 == 0:
            raise ValueError(f"receptive_field 必须为正奇数（如 3、5、7），收到: {receptive_field}")
        channel_list = [int(c) for c in channels]
        if not channel_list or any(c <= 0 for c in channel_list):
            raise ValueError(f"channels 必须为非空正整数序列，收到: {channels}")

        num_3x3_layers = (receptive_field - 1) // 2
        if len(channel_list) < num_3x3_layers:
            raise ValueError(
                f"receptive_field={receptive_field} 至少需要 {num_3x3_layers} 层 3×3 卷积，"
                f"但 channels 仅提供了 {len(channel_list)} 层。"
            )

        self.num_channels = num_channels
        self.sequence_length = sequence_length
        self.in_channels = num_channels * sequence_length
        self.channels = tuple(channel_list)
        self.receptive_field = receptive_field
        self.output_channels = output_channels
        self.dropout_rate = dropout_rate
        self.padding_mode = padding_mode

        blocks: list[nn.Module] = []
        in_ch = self.in_channels
        for idx, out_ch in enumerate(channel_list):
            layers: list[nn.Module] = []
            if idx < num_3x3_layers:
                if padding_mode == "zeros":
                    conv = nn.Conv2d(
                        in_ch,
                        out_ch,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        bias=False,
                    )
                else:
                    layers.append(_SafeSpatialPad2d(pad=1, mode=padding_mode))
                    conv = nn.Conv2d(
                        in_ch,
                        out_ch,
                        kernel_size=3,
                        stride=1,
                        padding=0,
                        bias=False,
                    )
            else:
                conv = nn.Conv2d(
                    in_ch,
                    out_ch,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False,
                )
            layers.extend(
                [
                    conv,
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            # 仅在 1×1 逐像元映射阶段施加 Dropout，保持空间邻域提取稳定且不扩大感受野
            if idx >= num_3x3_layers and dropout_rate > 0.0:
                layers.append(nn.Dropout(p=dropout_rate))
            blocks.append(nn.Sequential(*layers))
            in_ch = out_ch

        self.features = nn.Sequential(*blocks)
        self.head = nn.Conv2d(in_ch, output_channels, kernel_size=1, stride=1, padding=0)

    def compute_receptive_field(self) -> Tuple[int, int]:
        """按网络中全部 Conv2d 的 kernel_size/stride/dilation 解析计算理论空间感受野 (rf_h, rf_w)。"""
        rf_h, rf_w = 1, 1
        jump_h, jump_w = 1, 1
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                kh, kw = module.kernel_size
                sh, sw = module.stride
                dh, dw = module.dilation
                eff_kh = (kh - 1) * dh + 1
                eff_kw = (kw - 1) * dw + 1
                rf_h += (eff_kh - 1) * jump_h
                rf_w += (eff_kw - 1) * jump_w
                jump_h *= sh
                jump_w *= sw
        return rf_h, rf_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 形状 (B, S, C, H, W) 或 (B, S*C, H, W) 的纯协变量张量（不含 SM）。
        Returns:
            形状 (B, output_channels, H, W) 的单日土壤湿度预测图。
        """
        if x.ndim == 5:
            batch_size, seq_len, channels, height, width = x.shape
            if seq_len != self.sequence_length or channels != self.num_channels:
                raise ValueError(
                    f"输入张量形状 {tuple(x.shape)} 与模型期望 (B, {self.sequence_length}, "
                    f"{self.num_channels}, H, W) 不匹配。"
                )
            x_2d = x.reshape(batch_size, seq_len * channels, height, width)
        elif x.ndim == 4:
            if x.shape[1] != self.in_channels:
                raise ValueError(
                    f"输入 4D 张量通道数 ({x.shape[1]}) 与模型期望 ({self.in_channels}) 不匹配。"
                )
            x_2d = x
        else:
            raise ValueError(f"CNN_SM_Regressor 期望 4D 或 5D 输入张量，收到维度: {x.ndim}")

        feat = self.features(x_2d)
        return self.head(feat)
