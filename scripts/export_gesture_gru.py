"""Export the trained AirDraft gesture GRU for CPU inference in the browser."""

import argparse
import json
from pathlib import Path

import torch

WINDOW_MS = 720
FRAMES = 24
FEATURES = 66


def export(checkpoint_path, output_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = checkpoint["state_dict"]
    labels = checkpoint["labels"]
    hidden = weights["motion.weight_hh_l0"].shape[1]

    def layer(weight_key, bias_key, rows, columns):
        matrix, bias = weights[weight_key], weights[bias_key]
        if matrix.shape != (rows, columns) or bias.shape != (rows,):
            raise ValueError(f"Unexpected dimensions for {weight_key}")
        return {"weights": matrix.flatten().tolist(), "bias": bias.tolist()}

    payload = {
        "format": "airdraft-gesture-gru-v1",
        "windowMs": WINDOW_MS,
        "frames": FRAMES,
        "features": FEATURES,
        "labels": labels,
        "hiddenSize": hidden,
        "inputGates": layer("motion.weight_ih_l0", "motion.bias_ih_l0", 3 * hidden, FEATURES),
        "recurrentGates": layer("motion.weight_hh_l0", "motion.bias_hh_l0", 3 * hidden, hidden),
        "output": layer("head.1.weight", "head.1.bias", len(labels), 2 * hidden),
    }
    output_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
