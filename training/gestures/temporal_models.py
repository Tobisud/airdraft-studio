"""Compact neural networks for the AirDraft landmark sequence."""

import torch
from torch import nn

from model import FEATURE_COUNT


class TemporalCNN(nn.Module):
    """Detect local motion patterns and summarize early, middle, and late frames."""

    def __init__(self, classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(FEATURE_COUNT, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 48, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(3),
            nn.Flatten(),
            nn.Dropout(.15),
            nn.Linear(48 * 3, classes),
        )

    def forward(self, frames):
        return self.head(self.conv(frames.transpose(1, 2)))


class GestureGRU(nn.Module):
    """Track the pose recurrently and combine the final and average states."""

    def __init__(self, classes):
        super().__init__()
        self.motion = nn.GRU(FEATURE_COUNT, 32, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(.15), nn.Linear(64, classes))

    def forward(self, frames):
        states, final = self.motion(frames)
        return self.head(torch.cat((states.mean(dim=1), final[-1]), dim=1))
