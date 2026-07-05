"""模型注册表与工厂。

用短名字（``mam`` / ``contrastive`` / ``encoder``）构造 torch 模型，方便 CLI 和配置驱动。
构造时才真正导入 torch 相关模块，保证纯特征场景零 torch 依赖。
"""

from __future__ import annotations

from typing import Any

from resona.config import ModelConfig
from resona.models.backend import require_torch

_ALIASES = {
    "mam": "masked",
    "masked": "masked",
    "contrastive": "contrastive",
    "encoder": "encoder",
}


def available_models() -> list[str]:
    """可用的模型短名。"""
    return ["mam", "contrastive", "encoder"]


def build_model(name: str, config: ModelConfig | None = None, *, in_channels: int = 1) -> Any:
    """按短名构造模型实例。"""
    require_torch()
    cfg = config or ModelConfig()
    key = _ALIASES.get(name.lower())
    if key is None:
        raise ValueError(f"未知模型 {name!r}，可选：{', '.join(available_models())}")

    if key == "masked":
        from resona.models.mam import MaskedAcousticModel

        return MaskedAcousticModel(
            in_channels=in_channels,
            embed_dim=cfg.embed_dim,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            decoder_dim=cfg.decoder_dim,
            decoder_depth=cfg.decoder_depth,
        )
    if key == "contrastive":
        from resona.models.contrastive import ContrastiveAcousticModel

        return ContrastiveAcousticModel(
            in_channels=in_channels,
            embed_dim=cfg.embed_dim,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            proj_dim=cfg.proj_dim,
        )

    from resona.models.encoder import AcousticTransformer

    return AcousticTransformer(
        in_channels=in_channels,
        embed_dim=cfg.embed_dim,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
    )
