"""投影头与下游线性探针（torch）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from resona.models.backend import require_torch

torch = require_torch()
if TYPE_CHECKING:
    from torch import nn
else:
    nn = torch.nn


class ProjectionHead(nn.Module):
    """对比学习用的两层 MLP 投影头。"""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class LinearProbe(nn.Module):
    """冻结主干上的线性分类探针，用于评估表示质量。"""

    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.fc(x)
