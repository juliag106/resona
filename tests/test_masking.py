import numpy as np
import pytest

from resona.config import MaskConfig
from resona.masking import build_masker, patch_grid


def test_patch_grid_counts():
    grid = patch_grid((64, 96), patch_freq=16, patch_time=16)
    assert grid.n_freq == 4
    assert grid.n_time == 6
    assert grid.n_patches == 24


def test_expand_matches_bins():
    grid = patch_grid((32, 32), patch_freq=8, patch_time=8)
    pm = np.zeros((grid.n_freq, grid.n_time), dtype=bool)
    pm[0, 0] = True
    full = grid.expand(pm)
    assert full.shape == (32, 32)
    assert full[:8, :8].all()
    assert not full[8:, :].any()


@pytest.mark.parametrize("strategy", ["random", "block", "time", "freq", "timefreq"])
def test_ratio_in_range(strategy):
    cfg = MaskConfig(strategy=strategy, mask_ratio=0.5, patch_freq=8, patch_time=8, seed=1)
    masker = build_masker(cfg)
    res = masker((64, 96))
    assert 0.0 < res.mask_ratio <= 1.0
    assert res.num_masked == len(res.masked_indices)


def test_random_ratio_is_close():
    cfg = MaskConfig(strategy="random", mask_ratio=0.6, patch_freq=8, patch_time=8, seed=0)
    res = build_masker(cfg)((64, 128))
    assert abs(res.mask_ratio - 0.6) < 0.05


def test_seed_is_reproducible():
    cfg = MaskConfig(strategy="random", seed=42, patch_freq=8, patch_time=8)
    a = build_masker(cfg)((64, 96)).patch_mask
    b = build_masker(cfg)((64, 96)).patch_mask
    assert np.array_equal(a, b)


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        build_masker(MaskConfig(strategy="nope"))
