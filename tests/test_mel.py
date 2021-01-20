import numpy as np

from resona.features import hz_to_mel, mel_to_hz


def test_zero_maps_to_zero():
    assert hz_to_mel(0.0) == 0.0
    assert mel_to_hz(0.0) == 0.0


def test_roundtrip_scalar():
    for f in [100.0, 440.0, 1000.0, 8000.0]:
        assert np.isclose(mel_to_hz(hz_to_mel(f)), f)


def test_roundtrip_vector():
    freqs = np.linspace(0, 16000, 65)
    assert np.allclose(mel_to_hz(hz_to_mel(freqs)), freqs)


def test_monotonic():
    freqs = np.linspace(0, 16000, 200)
    mels = hz_to_mel(freqs)
    assert np.all(np.diff(mels) > 0)
