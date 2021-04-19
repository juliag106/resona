import numpy as np

from resona.config import FeatureConfig
from resona.features import LogMelSpectrogram


def test_output_shape():
    cfg = FeatureConfig(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64)
    extractor = LogMelSpectrogram(cfg)
    x = np.random.randn(16000)
    feat = extractor(x)
    assert feat.shape[0] == 64
    assert feat.shape[1] > 0


def test_filterbank_cached():
    extractor = LogMelSpectrogram(FeatureConfig(n_mels=40))
    assert extractor.filterbank.shape[0] == 40
    assert extractor.filterbank is extractor.filterbank


def test_rejects_multichannel_input():
    extractor = LogMelSpectrogram()
    try:
        extractor(np.zeros((2, 16000)))
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("多通道输入应当报错")


def test_silence_hits_log_floor():
    cfg = FeatureConfig(log_offset=1e-6)
    extractor = LogMelSpectrogram(cfg)
    feat = extractor(np.zeros(8000))
    assert np.allclose(feat, np.log(1e-6))


def test_louder_signal_has_higher_energy():
    extractor = LogMelSpectrogram(FeatureConfig())
    rng = np.random.default_rng(0)
    base = rng.standard_normal(16000)
    quiet = extractor(0.1 * base).mean()
    loud = extractor(1.0 * base).mean()
    assert loud > quiet
