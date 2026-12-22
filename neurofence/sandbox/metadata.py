import json
from pathlib import Path

UNSAFE_SUFFIXES = {".bin", ".pt", ".pth", ".pkl", ".ckpt"}
CONFIG_KEYS = ("model_type", "hidden_size", "intermediate_size",
               "num_hidden_layers", "vocab_size")


def describe_model(folder):
    folder = Path(folder)
    lines = [f"Folder: {folder}", ""]
    cfg = folder / "config.json"
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
        except ValueError:
            lines.append("config.json: unreadable")
        else:
            for k in CONFIG_KEYS:
                if k in data:
                    lines.append(f"{k}: {data[k]}")
    lines += ["", "Files:"]
    files = [p for p in sorted(folder.iterdir()) if p.is_file()]
    for p in files:
        flag = "  [UNSAFE: pickle format]" if p.suffix in UNSAFE_SUFFIXES else ""
        lines.append(f"  {p.name}  ({p.stat().st_size / 1e6:.1f} MB){flag}")
    if not any(p.suffix == ".safetensors" for p in files):
        lines.append("WARNING: no .safetensors weights found")
    return "\n".join(lines)