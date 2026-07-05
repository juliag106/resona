"""token 序列的池化算子（torch）。

把变长的 token 序列 ``(B, N, D)`` 压成片段级向量 ``(B, D)``。目前提供均值与最大+均值两种，
对比模型与线性探针都会用到。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from resona.models.backend import require_torch

torch = require_torch()
if TYPE_CHECKING:
    from torch import nn
else:
    nn = torch.nn


def mean_pool(tokens):
    """对 token 维求平均。"""
    return tokens.mean(dim=1)


def mean_max_pool(tokens):
    """均值与最大值拼接，保留更多分布信息（维度翻倍）。"""
    return torch.cat([tokens.mean(dim=1), tokens.max(dim=1).values], dim=-1)


class MeanPool(nn.Module):
    """把 :func:`mean_pool` 包成 Module，便于放进 Sequential。"""

    def forward(self, tokens):
        return mean_pool(tokens)
