"""随机种子固定与计算设备选择。"""

from __future__ import annotations

import random


def set_seed(seed: int = 42) -> None:
    """固定 Python、NumPy 与 PyTorch 随机种子以提高实验可复现性。"""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(device_pref: str = "auto"):
    """根据配置返回 PyTorch 计算设备。"""
    import torch

    pref = device_pref.lower()
    if pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif pref in {"cuda", "cpu"} or pref.startswith("cuda:"):
        device = torch.device(pref)
    else:
        raise ValueError(f"不支持的设备配置: {device_pref}")
    print(f"使用的计算设备: {device}")
    return device
