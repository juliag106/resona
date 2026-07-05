"""谱图块嵌入（torch）。

把 ``(B, C, n_mels, n_frames)`` 的谱图切成不重叠的时频块，用一个卷积投影到 ``embed_dim``，
并展平成 token 序列 ``(B, n_patches, embed_dim)``。卷积核 = 步长 = 块尺寸，等价于线性 patchify。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from resona.models.backend import require_torch

torch = require_torch()
if TYPE_CHECKING:
    from torch import nn
else:
    nn = torch.nn


class PatchEmbed(nn.Module):
    """时频块 -> token 的线性嵌入。"""

    def __init__(
        self,
        in_channels: int = 1,
        patch_freq: int = 16,
        patch_time: int = 16,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        self.patch_freq = patch_freq
        self.patch_time = patch_time
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=(patch_freq, patch_time),
            stride=(patch_freq, patch_time),
        )

    def grid_size(self, n_mels: int, n_frames: int) -> tuple[int, int]:
        return n_mels // self.patch_freq, n_frames // self.patch_time

    def forward(self, x):
        if x.dim() == 3:  # (B, n_mels, n_frames) -> 补上通道维
            x = x.unsqueeze(1)
        x = self.proj(x)  # (B, embed_dim, n_freq, n_time)
        b, d, hf, wt = x.shape
        return x.reshape(b, d, hf * wt).transpose(1, 2)  # (B, n_patches, embed_dim)
