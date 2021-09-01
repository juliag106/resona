import numpy as np
import pytest

from resona.losses import info_nce, masked_reconstruction_loss


def test_info_nce_perfect_alignment_is_low():
    z = np.eye(4) * 3.0
    loss = info_nce(z, z.copy(), temperature=0.1)
    assert loss < 0.05


def test_info_nce_matches_manual_two_samples():
    z_a = np.array([[1.0, 0.0], [0.0, 1.0]])
    z_b = np.array([[1.0, 0.0], [0.0, 1.0]])
    # 归一化后相似度矩阵为单位阵，温度 1.0
    # 每个方向的交叉熵为 -log(e^1 / (e^1 + e^0)) = log(1 + e^-1)
    expected = np.log(1 + np.exp(-1.0))
    loss = info_nce(z_a, z_b, temperature=1.0)
    assert np.isclose(loss, expected, atol=1e-6)


def test_info_nce_rejects_bad_temperature():
    z = np.random.randn(3, 5)
    with pytest.raises(ValueError):
        info_nce(z, z, temperature=0.0)


def test_reconstruction_zero_when_equal():
    x = np.random.randn(8, 8)
    mask = np.ones_like(x, dtype=bool)
    assert masked_reconstruction_loss(x, x, mask) == 0.0


def test_reconstruction_only_counts_masked():
    pred = np.zeros((2, 2))
    target = np.array([[0.0, 10.0], [0.0, 0.0]])
    mask = np.array([[True, False], [True, True]])
    # 被遮住位置的误差都是 0 -> loss = 0，尽管 (0,1) 差得很大
    assert masked_reconstruction_loss(pred, target, mask) == 0.0


def test_reconstruction_mean_value():
    pred = np.zeros((1, 2))
    target = np.array([[3.0, 4.0]])
    mask = np.array([[True, True]])
    assert np.isclose(masked_reconstruction_loss(pred, target, mask), (9 + 16) / 2)


def test_reconstruction_empty_mask_is_zero():
    x = np.random.randn(4, 4)
    mask = np.zeros_like(x, dtype=bool)
    assert masked_reconstruction_loss(x, np.random.randn(4, 4), mask) == 0.0
