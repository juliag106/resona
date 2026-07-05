import numpy as np

from resona.features.stft import (
    frame_signal,
    hann_window,
    magnitude_spectrogram,
    stft,
)


def test_hann_window_periodic_endpoints():
    w = hann_window(8, periodic=True)
    assert w[0] == 0.0
    assert np.all(w >= 0.0)
    assert len(w) == 8


def test_frame_shapes():
    x = np.arange(1000, dtype=float)
    frames = frame_signal(x, frame_length=100, hop_length=50, center=False)
    assert frames.shape[1] == 100
    assert frames.shape[0] == 1 + (1000 - 100) // 50


def test_stft_shape():
    x = np.random.randn(2000)
    spec = stft(x, n_fft=256, hop_length=128)
    assert spec.shape[0] == 256 // 2 + 1
    assert np.iscomplexobj(spec)


def test_magnitude_nonnegative():
    x = np.random.randn(4000)
    mag = magnitude_spectrogram(x, n_fft=400, hop_length=160)
    assert np.all(mag >= 0.0)


def test_short_signal_produces_one_frame():
    x = np.ones(10)
    spec = stft(x, n_fft=256, hop_length=128, center=False)
    assert spec.shape[1] >= 1


def test_centered_short_signal_does_not_crash():
    # 信号远短于窗长时，中心填充不能用 reflect，应退化为常数填充。
    x = np.ones(5)
    spec = stft(x, n_fft=512, hop_length=256, center=True)
    assert spec.shape[0] == 512 // 2 + 1
    assert np.all(np.isfinite(np.abs(spec)))


def test_sine_peaks_at_expected_bin():
    sr, f0, n_fft = 16000, 1000.0, 1024
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * f0 * t)
    mag = magnitude_spectrogram(x, n_fft=n_fft, hop_length=256)
    avg = mag.mean(axis=1)
    peak_bin = int(np.argmax(avg))
    expected_bin = round(f0 / sr * n_fft)
    assert abs(peak_bin - expected_bin) <= 1
