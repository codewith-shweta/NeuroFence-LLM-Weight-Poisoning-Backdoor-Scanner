from neurofence.detector.report import build_report
from neurofence.report.pdf import default_pdf_name, safety_score, write_pdf

def _report(flags):
    return build_report("models/x", {"model.safetensors": "ab" * 32}, flags, 100, 200,
                        {"min_z": 20.0, "min_ratio": 10.0, "min_abs": 1.0})


def test_safety_score():
    assert safety_score(_report([])) == 100
    assert safety_score(_report([{}] * 2)) == 50
    assert safety_score(_report([{}] * 9)) == 0


def test_pdf_is_written(tmp_path):
    flags = [{"layer": "model.layers.6.mlp.down_proj", "neuron": 1757,
              "probe_max": 97.7, "baseline_max": 0.054, "z": 900.0}]
    for name, r in (("bad.pdf", _report(flags)), ("clean.pdf", _report([]))):
        path = write_pdf(r, tmp_path / name)
        data = path.read_bytes()
        assert data[:4] == b"%PDF"
        assert len(data) > 1000

def test_default_pdf_name():
    assert default_pdf_name(_report([])) == "neurofence_x.pdf"