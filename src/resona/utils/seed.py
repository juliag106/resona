"""随机种子控制。

同时照顾 numpy、Python ``random`` 以及可选的 torch，让实验尽量可复现。
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 0, *, deterministic: bool = False) -> int:
    """设置各随机源的种子，返回所用的种子值。

    只有在成功导入 torch 时才会去设 torch 的种子，因此在纯 numpy 环境下也能用。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - CI 上通常没有 GPU
        torch.cuda.manual_seed_all(seed)
    if deterministic:  # pragma: no cover - 依赖具体后端
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed
