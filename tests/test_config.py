import pytest

from resona.config import FeatureConfig, ResonaConfig
from resona.domains import Domain


def test_default_config_json_roundtrip():
    cfg = ResonaConfig()
    restored = ResonaConfig.from_json(cfg.to_json())
    assert restored == cfg


def test_feature_config_for_domain():
    speech = FeatureConfig.for_domain(Domain.SPEECH)
    field = FeatureConfig.for_domain("field")
    assert speech.sample_rate == 16000
    assert field.multichannel is True
    assert field.n_mels == 96


def test_feature_config_override():
    cfg = FeatureConfig.for_domain(Domain.AMBIENT, n_mels=40)
    assert cfg.n_mels == 40
    assert cfg.sample_rate == 32000


def test_win_length_defaults_to_n_fft():
    cfg = FeatureConfig(n_fft=512)
    assert cfg.win_length == 512


def test_rejects_fmax_above_nyquist():
    with pytest.raises(ValueError):
        FeatureConfig(sample_rate=16000, f_max=9000.0)


def test_from_dict_ignores_unknown_keys():
    cfg = ResonaConfig.from_dict({"domain": "ambient", "bogus": 1})
    assert cfg.domain == "ambient"
