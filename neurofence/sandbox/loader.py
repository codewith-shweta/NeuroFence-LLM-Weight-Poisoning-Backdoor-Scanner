import hashlib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

UNSAFE_SUFFIXES = {".bin", ".pt", ".pth", ".pkl", ".ckpt"}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_model(model_dir: str):
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    weights = sorted(model_dir.glob("*.safetensors"))
    if not weights:
        raise ValueError("No .safetensors files found. Refusing to load.")

    unsafe = [p.name for p in model_dir.iterdir() if p.suffix in UNSAFE_SUFFIXES]
    if unsafe:
        raise ValueError(f"Pickle-based weight files present, refusing: {unsafe}")

    hashes = {p.name: sha256_file(p) for p in weights}

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=False, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=False,   # never run code shipped with the model
        use_safetensors=True,      # tensors only, no pickle
        local_files_only=True,     # no network access
        dtype=torch.float32,
    )
    model.eval()
    return model, tokenizer, hashes