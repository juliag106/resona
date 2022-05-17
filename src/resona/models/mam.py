"""掩码声学建模（MAM）。

MAE 风格：编码器只处理可见块，解码器接收编码结果与掩码占位符，重建被遮住的块。
这里的解码器很轻，重建目标是块级的原始谱值（可选按块归一化，见损失函数）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from resona.models.backend import require_torch
from resona.models.blocks import TransformerBlock
from resona.models.encoder import AcousticTransformer

torch = require_torch()
if TYPE_CHECKING:
    from torch import nn
else:
    nn = torch.nn


class MaskedAcousticModel(nn.Module):
    """编码可见块 + 轻量解码器重建被遮块。"""

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 192,
        depth: int = 4,
        num_heads: int = 3,
        decoder_dim: int = 96,
        decoder_depth: int = 2,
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
        self.patch_dim = in_channels * patch_freq * patch_time
        self.decoder_embed = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder_blocks = nn.ModuleList(
            [
                TransformerBlock(decoder_dim, max(decoder_dim // 32, 1), mlp_ratio)
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        self.decoder_pred = nn.Linear(decoder_dim, self.patch_dim)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, x, keep_indices, restore_indices):
        """``keep_indices`` 为可见块下标，``restore_indices`` 把序列还原回原始块顺序。"""
        latent = self.encoder(x, keep_indices=keep_indices)
        latent = self.decoder_embed(latent)

        b, n_keep, d = latent.shape
        n_total = restore_indices.shape[1]
        mask_tokens = self.mask_token.expand(b, n_total - n_keep, d)
        full = torch.cat([latent, mask_tokens], dim=1)
        idx = restore_indices.unsqueeze(-1).expand(-1, -1, d)
        full = torch.gather(full, 1, idx)

        for block in self.decoder_blocks:
            full = block(full)
        full = self.decoder_norm(full)
        return self.decoder_pred(full)  # (B, n_patches, patch_dim)
