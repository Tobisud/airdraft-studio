"""The gesture features and small CPU model used by AirDraft Studio."""

import numpy as np
import torch
from torch import nn

WINDOW_MS = 720
FRAME_COUNT = 24
FEATURE_COUNT = 66
MAX_GAP_MS = 160
CLASSES_REQUIRED = {"background", "clear", "snap"}


def gesture_features(times, points, end_time):
    """Resample a timed hand window and keep pose and palm translation."""
    target = np.linspace(end_time - WINDOW_MS, end_time, FRAME_COUNT)
    if len(times) < 2 or target[0] < times[0] or target[-1] > times[-1]:
        return None
    right = np.clip(np.searchsorted(times, target), 1, len(times) - 1)
    left = right - 1
    gap = times[right] - times[left]
    if np.any(gap > MAX_GAP_MS):
        return None
    mix = ((target - times[left]) / gap)[:, None, None]
    hands = points[left] + mix * (points[right] - points[left])
    wrist = hands[:, :1]
    palm = np.linalg.norm(hands[:, 9, :2] - wrist[:, 0, :2], axis=1)
    if np.any(palm <= .015):
        return None
    pose = ((hands - wrist) / palm[:, None, None]).reshape(FRAME_COUNT, 63)
    travel = (wrist[:, 0, :2] - wrist[0, 0, :2]) / palm[0]
    depth_hint = np.log(palm / palm[0])[:, None]
    return np.concatenate((pose, travel, depth_hint), axis=1).astype(np.float32)


class GestureMLP(nn.Sequential):
    def __init__(self, classes):
        super().__init__(
            nn.Flatten(),
            nn.Linear(FRAME_COUNT * FEATURE_COUNT, 32),
            nn.ReLU(),
            nn.Dropout(.15),
            nn.Linear(32, 24),
            nn.ReLU(),
            nn.Linear(24, classes),
        )

    def browser_model(self, labels):
        layers = [
            {
                "weights": layer.weight.detach().flatten().numpy().astype(float).round(6).tolist(),
                "bias": layer.bias.detach().numpy().astype(float).round(6).tolist(),
            }
            for layer in self if isinstance(layer, nn.Linear)
        ]
        return {
            "format": "airdraft-gesture-mlp-v1",
            "windowMs": WINDOW_MS,
            "frames": FRAME_COUNT,
            "features": FEATURE_COUNT,
            "labels": labels,
            "layers": layers,
        }


def mirror(features):
    """Mirror x and wrist translation to train on both hand orientations."""
    mirrored = features.copy()
    mirrored[..., :63:3] *= -1
    mirrored[..., 63] *= -1
    return mirrored


def trigger_threshold(label):
    return .95 if label == "clear" else .85


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())
