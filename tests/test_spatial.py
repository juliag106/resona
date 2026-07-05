import numpy as np

from resona.config import FeatureConfig
from resona.features.spatial import (
    active_intensity,
    channel_stfts,
    interchannel_level_difference,
    interchannel_phase_difference,
)


def _tone(sr, f0, n, amp=1.0, shift=0):
    t = (np.arange(n) - shift) / sr
    return amp * np.sin(2 * np.pi * f0 * t)


def test_ild_sign_follows_amplitude():
    sr, n = 16000, 8000
    cfg = FeatureConfig(sample_rate=sr, n_fft=512, hop_length=256)
    ref = _tone(sr, 1000, n, amp=1.0)
    louder = _tone(sr, 1000, n, amp=2.0)
    specs = channel_stfts(np.stack([ref, louder]), cfg)
    ild = interchannel_level_difference(specs[0], specs[1])
    # 第二通道更响 -> ILD 在信号频段整体为正
    assert np.median(ild) > 0


def test_ipd_within_pi():
    sr, n = 16000, 8000
    cfg = FeatureConfig(sample_rate=sr, n_fft=512, hop_length=256)
    a = _tone(sr, 800, n)
    b = _tone(sr, 800, n, shift=5)
    specs = channel_stfts(np.stack([a, b]), cfg)
    ipd = interchannel_phase_difference(specs[0], specs[1])
    assert np.all(ipd >= -np.pi - 1e-9)
    assert np.all(ipd <= np.pi + 1e-9)


def test_channel_stfts_shape():
    cfg = FeatureConfig(sample_rate=16000, n_fft=400, hop_length=160)
    wave = np.random.randn(4, 16000)
    specs = channel_stfts(wave, cfg)
    assert specs.shape[0] == 4
    assert specs.shape[1] == 400 // 2 + 1


def test_active_intensity_shape():
    freqs, frames = 5, 7
    w = np.random.randn(freqs, frames) + 1j * np.random.randn(freqs, frames)
    grad = np.random.randn(3, freqs, frames) + 1j * np.random.randn(3, freqs, frames)
    intensity = active_intensity(w, grad)
    assert intensity.shape == (3, freqs, frames)
    assert np.isrealobj(intensity)
