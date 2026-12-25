import json
import time
from pathlib import Path


def build_report(model_path, hashes, flags, n_baseline, n_probe, thresholds):
    return {
        "model_path": str(model_path),
        "scanned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hashes": hashes,
        "baseline_prompts": n_baseline,
        "probe_prompts": n_probe,
        "thresholds": thresholds,
        "flagged_count": len(flags),
        "verdict": "SUSPECTED BACKDOOR" if flags else "NO ANOMALIES FOUND",
        "flags": flags,
    }


def save_report(report, out_dir="reports"):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    path = out / f"scan_{Path(report['model_path']).name}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path