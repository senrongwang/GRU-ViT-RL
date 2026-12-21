"""检查点定位与 JSON 元数据读写工具。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional


def _extract_epoch(path: Path) -> int:
    match = re.search(r"epoch_(\d+)", path.name)
    return int(match.group(1)) if match else -1


def find_best_checkpoint(
    checkpoint_dir: str | Path,
    explicit_path: Optional[str | Path] = None,
) -> Path:
    """
    优先返回显式指定的权重路径；否则在 checkpoint_dir 中按以下优先级定位最佳权重：
    1) best_model.pth
    2) epoch 编号最大的 *epoch_*.pth
    3) 最近修改的 *.pth
    """
    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"指定的模型权重文件不存在: {path}")
        return path

    ckpt_dir = Path(checkpoint_dir)
    canonical = ckpt_dir / "best_model.pth"
    if canonical.exists():
        return canonical

    candidates = list(ckpt_dir.glob("*.pth"))
    if not candidates:
        raise FileNotFoundError(
            f"在目录 {ckpt_dir} 中未找到任何 .pth 模型权重文件，请先运行训练或使用 --checkpoint 指定。"
        )

    epoch_candidates = [p for p in candidates if _extract_epoch(p) >= 0]
    if epoch_candidates:
        return max(epoch_candidates, key=_extract_epoch)

    return max(candidates, key=lambda p: p.stat().st_mtime)


def save_json(data: Any, path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out_path


def load_json(path: str | Path) -> Any:
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        return json.load(f)
