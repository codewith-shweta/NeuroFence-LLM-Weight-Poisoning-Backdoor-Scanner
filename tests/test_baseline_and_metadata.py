import json

import numpy as np
import pytest

from neurofence.sandbox.metadata import describe_model
from neurofence.tracker.baseline import layer_summary, load_matrix


def test_load_matrix(tmp_path):
    data = {"layers": {
        "layer0": {"mean": [1, 2, 3], "std": [0, 0, 0], "max": [4, 5, 6]},
        "layer1": {"mean": [7, 8, 9], "std": [0, 0, 0], "max": [1, 1, 1]},
    }}
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps(data))
    names, m = load_matrix(p, "mean")
    assert names == ["layer0", "layer1"]
    assert m.shape == (2, 3)
    assert m[1, 2] == 9


def test_load_matrix_rejects_wrong_file(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"model_type": "llama"}))
    with pytest.raises(ValueError):
        load_matrix(p, "mean")


def test_describe_model_flags_pickle(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (tmp_path / "model.safetensors").write_bytes(b"x")
    (tmp_path / "bad.bin").write_bytes(b"x")
    text = describe_model(tmp_path)
    assert "model_type: llama" in text
    assert "UNSAFE" in text


def test_describe_model_warns_without_safetensors(tmp_path):
    (tmp_path / "other.txt").write_text("x")
    assert "WARNING" in describe_model(tmp_path)


def test_layer_summary():
    m = np.array([[1.0, 2.0, 3.0], [10.0, 0.0, 5.0]], dtype=np.float32)
    s = layer_summary(m, 1, top_k=2)
    assert s["neurons"] == 3
    assert s["max"] == 10.0
    assert s["top"] == [(0, 10.0), (2, 5.0)]