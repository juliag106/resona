"""torch 后端的导入守卫。

模型部分把 torch 设为可选依赖。没有安装 torch 时，导入 ``resona.models`` 不应报错，
只有真正去构造模型才提示安装。这样纯特征 / 离线场景可以只装 numpy。
"""

from __future__ import annotations

from typing import Any


def torch_available() -> bool:
    """当前环境是否可用 torch。"""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def require_torch() -> Any:
    """返回 torch 模块；缺失时给出可执行的安装提示。"""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise ImportError(
            "该功能需要 PyTorch。请安装可选依赖：pip install 'resona[torch]'"
        ) from exc
    return torch
