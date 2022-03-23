import json

import numpy as np

from resona.cli import main
from resona.utils.io import write_wav


def test_info_runs(capsys):
    rc = main(["info"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "resona" in out


def test_mask_demo_outputs_json(capsys):
    rc = main(["mask-demo", "--strategy", "random", "--ratio", "0.5"])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["strategy"] == "random"
    assert 0.0 < payload["mask_ratio"] <= 1.0


def test_features_writes_npy(tmp_path, capsys):
    sr = 16000
    wav = tmp_path / "in.wav"
    write_wav(wav, np.random.randn(sr) * 0.1, sr)
    out = tmp_path / "feat.npy"
    rc = main(["features", str(wav), str(out), "--domain", "speech"])
    assert rc == 0
    feat = np.load(out)
    assert feat.ndim == 3
    assert feat.shape[0] == 1
