import json

import pytest

from bench.log_result import log_result

GOOD = dict(experiment="unit test", model="m", dtype="fp16", batch_size=1,
            sequence_lengths={"prompt": 1}, engine="e", engine_version="1", metrics={"x": 1.0})


def test_writes_all_required_fields(tmp_path):
    record = json.loads(log_result(**GOOD, results_dir=tmp_path).read_text())
    for field in ("timestamp", "git_commit", "hardware", "model", "dtype", "batch_size",
                  "sequence_lengths", "engine", "metrics"):
        assert field in record
    assert {"gpu_name", "vram_mb"} <= record["hardware"].keys()


def test_never_overwrites(tmp_path):
    assert log_result(**GOOD, results_dir=tmp_path) != log_result(**GOOD, results_dir=tmp_path)


@pytest.mark.parametrize("bad", [{"model": ""}, {"metrics": {}}, {"metrics": {"x": float("nan")}}])
def test_rejects_bad_records(tmp_path, bad):
    with pytest.raises(ValueError):
        log_result(**{**GOOD, **bad}, results_dir=tmp_path)
    assert not list(tmp_path.iterdir())
