import json

import pytest

from neurofence.detector.report import build_report, load_report, save_report


def test_load_report_roundtrip(tmp_path):
    flags = [{"layer": "model.layers.6.mlp.down_proj", "neuron": 1757,
              "probe_max": 97.7, "baseline_max": 0.054, "z": 900.0}]
    r = build_report("models/x", {"a": "h"}, flags, 100, 200, {"min_z": 20.0})
    path = save_report(r, tmp_path)
    loaded = load_report(path)
    assert loaded["verdict"] == "SUSPECTED BACKDOOR"
    assert loaded["flags"][0]["neuron"] == 1757


def test_load_report_rejects_other_json(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"model_type": "llama"}))
    with pytest.raises(ValueError):
        load_report(p)