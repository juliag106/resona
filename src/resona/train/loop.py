"""预训练循环（torch）。

两个目标共用编码器：

- :func:`pretrain_mam` 掩码声学建模，重建被遮住的时频块；
- :func:`pretrain_contrastive` 对比学习，拉近同一段的两个增强视图。

循环刻意写得很小、可在 CPU 上跑几步，既是参考实现，也方便单测。真正的大规模训练可以
在此基础上接入 ``DataLoader`` 与分布式。
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from resona.models.backend import require_torch


def make_mask_indices(
    batch: int,
    n_patches: int,
    mask_ratio: float,
    *,
    generator: Any | None = None,
    device: Any | None = None,
) -> tuple[Any, Any, Any]:
    """MAE 式随机掩码。

    返回 ``(keep_indices, restore_indices, mask)``：``keep_indices`` 是可见块下标，
    ``restore_indices`` 把打乱的序列还原回原始块顺序，``mask`` 是原始顺序下的布尔掩码
    （True 表示被遮住）。
    """
    torch = require_torch()
    n_keep = max(1, int(round((1.0 - mask_ratio) * n_patches)))
    noise = torch.rand(batch, n_patches, generator=generator, device=device)
    shuffle = torch.argsort(noise, dim=1)
    restore = torch.argsort(shuffle, dim=1)
    keep = shuffle[:, :n_keep]
    mask = torch.ones(batch, n_patches, device=device)
    mask[:, :n_keep] = 0.0
    mask = torch.gather(mask, 1, restore)
    return keep, restore, mask.bool()


def _patchify(x: Any, patch_freq: int, patch_time: int) -> Any:
    torch = require_torch()  # noqa: F841 - 仅确保 torch 可用
    if x.dim() == 3:
        x = x.unsqueeze(1)
    b, c, f, t = x.shape
    nf, nt = f // patch_freq, t // patch_time
    x = x[:, :, : nf * patch_freq, : nt * patch_time]
    x = x.reshape(b, c, nf, patch_freq, nt, patch_time)
    x = x.permute(0, 2, 4, 1, 3, 5).reshape(b, nf * nt, c * patch_freq * patch_time)
    return x


def _as_batch(x: Any) -> Any:
    torch = require_torch()
    t = torch.as_tensor(x, dtype=torch.float32)
    return t.unsqueeze(1) if t.dim() == 3 else t


def pretrain_mam(
    model: Any,
    batches: Iterable[Any],
    *,
    epochs: int = 1,
    lr: float = 3e-4,
    mask_ratio: float = 0.6,
    patch_freq: int = 16,
    patch_time: int = 16,
) -> list[float]:
    """跑若干轮掩码建模，返回每步的损失。"""
    torch = require_torch()
    data = [_as_batch(x) for x in batches]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    history: list[float] = []
    for _ in range(epochs):
        for x in data:
            b, _, f, t = x.shape
            n_patches = (f // patch_freq) * (t // patch_time)
            keep, restore, mask = make_mask_indices(b, n_patches, mask_ratio)
            pred = model(x, keep, restore)
            target = _patchify(x, patch_freq, patch_time)
            per_patch = ((pred - target) ** 2).mean(dim=-1)
            loss = (per_patch * mask).sum() / mask.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(float(loss.detach()))
    return history


def _two_views(x: Any) -> tuple[Any, Any]:
    torch = require_torch()

    def aug(t: Any) -> Any:
        shift = int(torch.randint(-8, 9, (1,)).item())
        t = torch.roll(t, shifts=shift, dims=-1)
        return t + 0.05 * torch.randn_like(t)

    return aug(x), aug(x)


def _info_nce_torch(z_a: Any, z_b: Any, temperature: float) -> Any:
    torch = require_torch()
    nn_f = torch.nn.functional
    z_a = nn_f.normalize(z_a, dim=-1)
    z_b = nn_f.normalize(z_b, dim=-1)
    logits = z_a @ z_b.t() / temperature
    labels = torch.arange(z_a.shape[0], device=z_a.device)
    return 0.5 * (nn_f.cross_entropy(logits, labels) + nn_f.cross_entropy(logits.t(), labels))


def pretrain_contrastive(
    model: Any,
    batches: Iterable[Any],
    *,
    epochs: int = 1,
    lr: float = 3e-4,
    temperature: float = 0.2,
) -> list[float]:
    """跑若干轮对比学习，返回每步的损失。"""
    torch = require_torch()
    data = [_as_batch(x) for x in batches]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    history: list[float] = []
    for _ in range(epochs):
        for x in data:
            view_a, view_b = _two_views(x)
            z_a, z_b = model(view_a, view_b)
            loss = _info_nce_torch(z_a, z_b, temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(float(loss.detach()))
    return history
