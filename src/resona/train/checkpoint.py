"""检查点保存与加载（torch）。

只存必要的东西：模型 state_dict、可选优化器状态、步数与配置字典，方便断点续训。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from resona.models.backend import require_torch


def save_checkpoint(
    path: str | Path,
    model: Any,
    *,
    optimizer: Any | None = None,
    step: int = 0,
    config: dict[str, Any] | None = None,
) -> None:
    torch = require_torch()
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "step": step,
        "config": config or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, str(path))


def load_checkpoint(
    path: str | Path, model: Any, *, optimizer: Any | None = None
) -> dict[str, Any]:
    torch = require_torch()
    payload = torch.load(str(path), map_location="cpu")
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload
