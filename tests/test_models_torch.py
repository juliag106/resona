import numpy as np
import pytest

torch = pytest.importorskip("torch")

from resona.config import ModelConfig  # noqa: E402
from resona.registry import available_models, build_model  # noqa: E402


@pytest.fixture
def small_cfg():
    return ModelConfig(
        embed_dim=32,
        depth=2,
        num_heads=2,
        decoder_dim=16,
        decoder_depth=1,
        proj_dim=16,
    )


def test_available_models_listed():
    assert set(available_models()) == {"mam", "contrastive", "encoder"}


def test_encoder_forward_shape(small_cfg):
    model = build_model("encoder", small_cfg)
    x = torch.randn(2, 1, 64, 96)
    out = model(x)
    n_patches = (64 // 16) * (96 // 16)
    assert out.shape == (2, n_patches, small_cfg.embed_dim)


def test_contrastive_forward_shapes(small_cfg):
    model = build_model("contrastive", small_cfg)
    a = torch.randn(3, 1, 64, 96)
    b = torch.randn(3, 1, 64, 96)
    z_a, z_b = model(a, b)
    assert z_a.shape == (3, small_cfg.proj_dim)
    assert z_b.shape == z_a.shape


def test_mam_reconstructs_all_patches(small_cfg):
    model = build_model("mam", small_cfg)
    b, n_freq, n_time = 2, 4, 6
    n_patches = n_freq * n_time
    n_keep = n_patches // 2
    x = torch.randn(b, 1, 64, 96)

    # 随机可见块 + 还原顺序（这里用同一套 batch 索引，验证形状即可）。
    perm = np.stack([np.random.permutation(n_patches) for _ in range(b)])
    keep = torch.tensor(perm[:, :n_keep], dtype=torch.long)
    restore = torch.argsort(torch.tensor(perm, dtype=torch.long), dim=1)

    pred = model(x, keep, restore)
    assert pred.shape == (b, n_patches, model.patch_dim)


def test_unknown_model_raises(small_cfg):
    with pytest.raises(ValueError):
        build_model("nope", small_cfg)
