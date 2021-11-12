"""torch 后端的模型。

torch 是可选依赖，因此本包用惰性导入：只有访问具体的模型类时才会真正加载 torch。
纯特征 / 掩码 / 损失参考实现不需要 torch。
"""

from __future__ import annotations

from resona.models._torch import torch_available

__all__ = ["torch_available"]
