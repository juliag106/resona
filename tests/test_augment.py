import numpy as np

from resona.augment import (
    add_noise,
    log_mixup,
    random_gain,
    spec_augment,
    time_shift,
    two_views,
)


def test_specaugment_preserves_shape():
    x = np.random.randn(64, 100)
    out = spec_augment(x, rng=np.random.default_rng(0))
    assert out.shape == x.shape


def test_random_gain_is_constant_offset():
    x = np.zeros((8, 8))
    out = random_gain(x, rng=np.random.default_rng(1))
    assert np.allclose(out, out.flat[0])


def test_add_noise_changes_values():
    x = np.zeros((16, 16))
    out = add_noise(x, std=0.5, rng=np.random.default_rng(2))
    assert not np.allclose(out, x)


def test_time_shift_is_circular():
    x = np.tile(np.arange(10.0), (4, 1))
    out = time_shift(x, max_shift=3, rng=np.random.default_rng(3))
    assert np.isclose(sorted(out[0]), sorted(x[0])).all()


def test_mixup_convex_combination():
    a = np.ones((4, 4))
    b = np.zeros((4, 4))
    out = log_mixup(a, b, alpha=0.0)
    assert np.all((out >= 0.0) & (out <= 1.0))


def test_two_views_differ_but_same_shape():
    x = np.random.randn(64, 80)
    v1, v2 = two_views(x, rng=np.random.default_rng(7))
    assert v1.shape == x.shape == v2.shape
    assert not np.allclose(v1, v2)
