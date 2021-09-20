"""学习率调度：线性预热 + 余弦退火。

只依赖标准库与简单算术，返回给定步数的学习率标量，torch / numpy 训练循环都能用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class WarmupCosine:
    """先在 ``warmup_steps`` 内从 0 线性升到 ``base_lr``，之后余弦退火到 ``min_lr``。"""

    base_lr: float
    total_steps: int
    warmup_steps: int = 0
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        if self.total_steps <= 0:
            raise ValueError("total_steps 必须为正")
        if self.warmup_steps < 0 or self.warmup_steps >= self.total_steps:
            raise ValueError("warmup_steps 需满足 0 <= warmup < total")

    def __call__(self, step: int) -> float:
        step = max(0, min(step, self.total_steps))
        if step < self.warmup_steps:
            return self.base_lr * (step + 1) / max(self.warmup_steps, 1)
        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine
