"""模型评估模块：整体指标评估与逐日 R² 评估。"""

from .evaluator import evaluate_daily_r2, evaluate_loader

__all__ = ["evaluate_daily_r2", "evaluate_loader"]
