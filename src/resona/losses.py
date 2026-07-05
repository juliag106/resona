"""损失函数的 numpy 参考实现。

torch 模型里会用等价的张量算子，但这里保留一份纯 numpy 版本作为“真值”，既能在没有
torch 时使用，也方便在单测里对拍，确保数值实现没写错。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _l2_normalize(x: NDArray[np.float64], eps: float = 1e-8) -> NDArray[np.float64]:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (norm + eps)


def info_nce(
    z_a: NDArray[np.float64],
    z_b: NDArray[np.float64],
    *,
    temperature: float = 0.2,
) -> float:
    """对称 InfoNCE / NT-Xent 损失。

    ``z_a`` 与 ``z_b`` 是同一批样本的两个视图的投影，形状均为 ``(batch, dim)``，一一对应
    为正样本对。返回两个方向 softmax 交叉熵的平均值。
    """
    if z_a.shape != z_b.shape:
        raise ValueError("两个视图的形状必须一致")
    if temperature <= 0:
        raise ValueError("temperature 必须为正")

    a = _l2_normalize(np.asarray(z_a, dtype=np.float64))
    b = _l2_normalize(np.asarray(z_b, dtype=np.float64))
    batch = a.shape[0]

    logits = (a @ b.T) / temperature  # (batch, batch)
    labels = np.arange(batch)

    def _ce(mat: NDArray[np.float64]) -> float:
        shifted = mat - mat.max(axis=1, keepdims=True)
        logsumexp = np.log(np.exp(shifted).sum(axis=1))
        log_prob = shifted[labels, labels] - logsumexp
        return float(-log_prob.mean())

    return 0.5 * (_ce(logits) + _ce(logits.T))
