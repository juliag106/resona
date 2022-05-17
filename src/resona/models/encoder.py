"""声学 Transformer 编码器（torch）。

把统一前端输出的 ``(B, C, n_mels, n_frames)`` 谱图编码成 token 序列表示。位置编码用
:mod:`resona.models.positional` 的 2D sincos，注册为 buffer（不参与训练）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from resona.models.backend import require_torch
from resona.models.blocks import TransformerBlock
from resona.models.patch_embed import PatchEmbed
from resona.models.positional import sincos_2d

torch = require_torch()
if TYPE_CHECKING:
    from torch import nn
else:
    nn = torch.nn


class AcousticTransformer(nn.Module):
    """谱图 -> token 序列的编码器主干。"""

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 192,
        depth: int = 4,
        num_heads: int = 3,
        patch_freq: int = 16,
        patch_time: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_freq_patches: int = 16,
        max_time_patches: int = 128,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(in_channels, patch_freq, patch_time, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        pos = sincos_2d(embed_dim, max_freq_patches, max_time_patches)
        self.register_buffer(
            "pos_table",
            torch.tensor(pos, dtype=torch.float32).reshape(
                max_freq_patches, max_time_patches, embed_dim
            ),
            persistent=False,
        )
        self._max_freq = max_freq_patches
        self._max_time = max_time_patches

    def _pos_for(self, n_freq: int, n_time: int):
        if n_freq > self._max_freq or n_time > self._max_time:
            raise ValueError("输入块数超出位置编码表容量")
        table = self.get_buffer("pos_table")
        return table[:n_freq, :n_time].reshape(n_freq * n_time, self.embed_dim)

    def forward(self, x, *, keep_indices=None):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        n_freq, n_time = self.patch_embed.grid_size(x.shape[-2], x.shape[-1])
        tokens = self.patch_embed(x)
        tokens = tokens + self._pos_for(n_freq, n_time).unsqueeze(0)
        if keep_indices is not None:
            # 仅保留可见 token（掩码建模的编码器只看到未遮住的块）。
            idx = keep_indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
            tokens = torch.gather(tokens, 1, idx)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)
