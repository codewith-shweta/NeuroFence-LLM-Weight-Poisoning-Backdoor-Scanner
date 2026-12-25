import json

from neurofence.detector.report import build_report, save_report


def test_report_verdicts_and_save(tmp_path):
    flags = [{"layer": "L", "neuron": 3, "probe_max": 90.0, "baseline_max": 0.05, "z": 500.0}]
    r = build_report("models/x", {"a": "h"}, flags, 100, 200, {"min_z": 20.0})
    assert r["verdict"] == "SUSPECTED BACKDOOR"
    assert r["flagged_count"] == 1
    clean = build_report("models/x", {}, [], 100, 200, {})
    assert clean["verdict"] == "NO ANOMALIES FOUND"

    path = save_report(r, tmp_path)
    assert path.name == "scan_x.json"
    assert json.loads(path.read_text())["flags"][0]["neuron"] == 3