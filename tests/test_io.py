import numpy as np

from resona.utils.io import read_wav, write_wav


def test_mono_roundtrip(tmp_path):
    sr = 16000
    x = np.sin(2 * np.pi * 440 * np.arange(sr) / sr) * 0.5
    path = tmp_path / "mono.wav"
    write_wav(path, x, sr)
    y, sr_read = read_wav(path)
    assert sr_read == sr
    assert y.ndim == 1
    assert np.max(np.abs(y - x)) < 1e-3


def test_multichannel_roundtrip(tmp_path):
    sr = 24000
    x = np.stack(
        [
            np.sin(2 * np.pi * 220 * np.arange(sr) / sr) * 0.4,
            np.sin(2 * np.pi * 330 * np.arange(sr) / sr) * 0.4,
        ]
    )
    path = tmp_path / "stereo.wav"
    write_wav(path, x, sr)
    y, _ = read_wav(path)
    assert y.shape == x.shape
    assert np.max(np.abs(y - x)) < 1e-3


def test_clipping_is_bounded(tmp_path):
    x = np.array([2.0, -2.0, 0.0])
    path = tmp_path / "clip.wav"
    write_wav(path, x, 8000)
    y, _ = read_wav(path)
    assert np.all(np.abs(y) <= 1.0)
