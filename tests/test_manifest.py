from resona.data.manifest import ManifestEntry, read_manifest, write_manifest


def test_manifest_roundtrip(tmp_path):
    entries = [
        ManifestEntry(path="a.wav", sample_rate=16000, num_channels=1, label="speech"),
        ManifestEntry(path="b.wav", sample_rate=24000, num_channels=4, duration=2.5),
    ]
    out = tmp_path / "m.jsonl"
    n = write_manifest(entries, out)
    assert n == 2
    loaded = list(read_manifest(out))
    assert loaded == entries


def test_manifest_extra_fields_preserved(tmp_path):
    entry = ManifestEntry(path="x.wav", sample_rate=16000, extra={"room": "office"})
    out = tmp_path / "e.jsonl"
    write_manifest([entry], out)
    loaded = list(read_manifest(out))[0]
    assert loaded.extra["room"] == "office"


def test_manifest_skips_blank_lines(tmp_path):
    out = tmp_path / "blanks.jsonl"
    out.write_text(
        '{"path": "a.wav", "sample_rate": 16000}\n\n'
        '{"path": "b.wav", "sample_rate": 16000}\n',
        encoding="utf-8",
    )
    assert len(list(read_manifest(out))) == 2
