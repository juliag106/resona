import numpy as np
import pytest

from resona.schedule import WarmupCosine


def test_warmup_rises_from_zero():
    sched = WarmupCosine(base_lr=1.0, total_steps=100, warmup_steps=10)
    assert sched(0) < sched(5) < sched(9)
    assert np.isclose(sched(9), 1.0)


def test_peaks_at_end_of_warmup():
    sched = WarmupCosine(base_lr=0.5, total_steps=100, warmup_steps=10)
    assert np.isclose(sched(9), 0.5)


def test_decays_to_min_lr():
    sched = WarmupCosine(base_lr=1.0, total_steps=50, warmup_steps=5, min_lr=0.01)
    assert np.isclose(sched(50), 0.01, atol=1e-6)


def test_monotonic_decay_after_warmup():
    sched = WarmupCosine(base_lr=1.0, total_steps=100, warmup_steps=10)
    vals = [sched(s) for s in range(10, 101)]
    assert all(a >= b - 1e-9 for a, b in zip(vals, vals[1:]))


def test_rejects_bad_warmup():
    with pytest.raises(ValueError):
        WarmupCosine(base_lr=1.0, total_steps=10, warmup_steps=10)
