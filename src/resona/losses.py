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


def masked_reconstruction_loss(
    prediction: NDArray[np.float64],
    target: NDArray[np.float64],
    mask: NDArray[np.bool_],
    *,
    norm_pix: bool = False,
    eps: float = 1e-6,
) -> float:
    """只在被遮住位置上计算的 MSE 重建损失。

    ``mask`` 为 True 的位置参与损失。``norm_pix=True`` 时按 MAE 的做法，对每个时频块
    先做去均值 / 除标准差再算误差，能让重建更关注纹理而非绝对能量。
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if not (prediction.shape == target.shape == mask.shape):
        raise ValueError("prediction / target / mask 形状必须一致")
    if mask.sum() == 0:
        return 0.0

    if norm_pix:
        mean = target.mean()
        std = target.std()
        target = (target - mean) / (std + eps)
        prediction = (prediction - mean) / (std + eps)

    diff = (prediction - target) ** 2
    return float(diff[mask].mean())

