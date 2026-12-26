# NeuroFence

Offline LLM weight-poisoning and backdoor scanner. It loads a downloaded open-source
model in a restricted local sandbox, measures how its internal neurons behave on
normal inputs, then probes it with candidate trigger words and flags neurons that
spike far outside their own normal range. No internet or cloud API is needed once
the model files are on disk.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Download a small model once, then everything runs offline:

```powershell
hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir models\tinyllama
```

## Usage

| Task | Command |
|---|---|
| Build the baseline activation profile | `python run_week2.py 500` |
| Create a backdoored test model (ground truth for testing) | `python make_backdoor.py` |
| Scan a model | `python scan_model.py models\tinyllama-backdoored` |
| Open the desktop app (metadata and heatmap) | `python -m app.main` |
| Run the tests | `python -m pytest -q` |

Scan results are saved as JSON in `reports\`. Models, `baseline.json` and
`reports\` are git-ignored.

## Safety measures in the loader

- Only `.safetensors` weights are loaded. Folders containing pickle-based files
  (`.bin`, `.pt`, `.pkl`, ...) are refused.
- `trust_remote_code=False`, so code shipped with a model is never executed.
- `local_files_only=True`, so nothing is fetched from the network at load time.

## Project layout

```
neurofence/
  sandbox/     safe model loading, model metadata
  fuzzer/      prompt generators, fuzz runner, trigger-word probes
  tracker/     PyTorch hooks, running per-neuron statistics, baseline loader
  detector/    anomaly detection, scan report
  synthetic/   backdoor injection for testing the detector
app/           PyQt6 desktop application
tests/         pytest suite
docs/          architecture notes
```

## Status

Weeks 1 and 2 (sandbox, hooks, fuzzer, baseline, desktop heatmap, hooking audit)
and the Week 3 backdoor injection and detector are working. The PDF security
report and the detection panels in the desktop app are in progress.