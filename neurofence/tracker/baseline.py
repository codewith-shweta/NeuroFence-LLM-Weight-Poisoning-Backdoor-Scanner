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