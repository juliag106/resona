import numpy as np

from resona.config import FeatureConfig
from resona.domains import Domain
from resona.features import UnifiedFrontend


def test_speech_domain_single_plane():
    cfg = FeatureConfig.for_domain(Domain.SPEECH)
    fe = UnifiedFrontend(cfg, domain=Domain.SPEECH)
    out = fe(np.random.randn(16000))
    assert out.ndim == 3
    assert out.shape[0] == 1
    assert out.shape[1] == cfg.n_mels


def test_multichannel_downmix_for_non_field():
    cfg = FeatureConfig.for_domain(Domain.AMBIENT)
    fe = UnifiedFrontend(cfg, domain=Domain.AMBIENT)
    out = fe(np.random.randn(2, 32000))
    assert out.shape[0] == 1


def test_field_domain_stacks_spatial_planes():
    cfg = FeatureConfig.for_domain(Domain.FIELD)
    fe = UnifiedFrontend(cfg, domain=Domain.FIELD)
    n_channels = 4
    out = fe(np.random.randn(n_channels, 24000))
    assert out.shape[0] == fe.n_planes(n_channels)
    assert out.shape[0] == 1 + 2 * (n_channels - 1)
    assert out.shape[1] == cfg.n_mels


def test_field_requires_two_channels():
    cfg = FeatureConfig.for_domain(Domain.FIELD)
    fe = UnifiedFrontend(cfg, domain=Domain.FIELD)
    try:
        fe(np.random.randn(1, 24000))
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("单通道声场输入应报错")


def test_all_planes_same_time_dim():
    cfg = FeatureConfig.for_domain(Domain.FIELD)
    fe = UnifiedFrontend(cfg, domain="field")
    out = fe(np.random.randn(3, 24000))
    assert out.shape[1:] == (cfg.n_mels, out.shape[2])
