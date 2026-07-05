"""torch 后端的模型。

torch 是可选依赖，因此本包用惰性导入：只有访问具体的模型类时才会真正加载 torch。
纯特征 / 掩码 / 损失参考实现不需要 torch。
"""

from __future__ import annotations

from typing import Any

from resona.models.backend import torch_available

__all__ = [
    "AcousticTransformer",
    "ContrastiveAcousticModel",
    "LinearProbe",
    "MaskedAcousticModel",
    "ProjectionHead",
    "torch_available",
]

_LAZY = {
    "AcousticTransformer": ("resona.models.encoder", "AcousticTransformer"),
    "MaskedAcousticModel": ("resona.models.mam", "MaskedAcousticModel"),
    "ContrastiveAcousticModel": ("resona.models.contrastive", "ContrastiveAcousticModel"),
    "ProjectionHead": ("resona.models.heads", "ProjectionHead"),
    "LinearProbe": ("resona.models.heads", "LinearProbe"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        module_name, attr = _LAZY[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
