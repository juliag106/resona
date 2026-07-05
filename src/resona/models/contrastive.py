"""对比声学模型。

编码器 + 时间维平均池化 + 投影头。两个增强视图各过一遍，用 InfoNCE 拉近正样本对。
池化把变长的 token 序列压成固定维度的片段级表示，方便直接算相似度。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from resona.models.backend import require_torch
from resona.models.encoder import AcousticTransformer
from resona.models.heads import ProjectionHead
from resona.models.pooling import mean_pool

torch = require_torch()
if TYPE_CHECKING:
    from torch import nn
else:
    nn = torch.nn


class ContrastiveAcousticModel(nn.Module):
    """自监督对比预训练模型。"""

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 192,
        depth: int = 4,
        num_heads: int = 3,
        proj_dim: int = 128,
        patch_freq: int = 16,
        patch_time: int = 16,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.encoder = AcousticTransformer(
            in_channels=in_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            patch_freq=patch_freq,
            patch_time=patch_time,
            mlp_ratio=mlp_ratio,
        )
        self.head = ProjectionHead(embed_dim, embed_dim * 2, proj_dim)

    def encode(self, x):
        """得到片段级表示（对 token 序列做平均池化）。"""
        tokens = self.encoder(x)
        return mean_pool(tokens)

    def forward(self, view_a, view_b):
        z_a = self.head(self.encode(view_a))
        z_b = self.head(self.encode(view_b))
        return z_a, z_b
