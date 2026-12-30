import json

import numpy as np

METRICS = ("mean", "std", "max")


def load_matrix(path, metric="mean"):
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    layers = data["layers"]
    names = list(layers)
    matrix = np.array([layers[n][metric] for n in names], dtype=np.float32)
    return names, matrix
def layer_summary(matrix, row, top_k=10):
    vals = matrix[row]
    top = np.argsort(vals)[::-1][:top_k]
    return {
        "neurons": int(vals.size),
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "p99": float(np.percentile(vals, 99)),
        "max": float(vals.max()),
        "top": [(int(i), float(vals[i])) for i in top],
    }