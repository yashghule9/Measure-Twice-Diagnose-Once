"""A standard 1D ResNet for 12-lead ECG multi-label classification.

Design, not yet trained (Phase 3 is gated on Parth's go-ahead). Input:
(batch, 12, 5000) -- 12 leads, 500 Hz, 10 s, matching PTB-XL's own records500
and the wave model's TRAINED_FS, so no resampling decision needs revisiting.
Output: one sigmoid probability per label (multi-label, not softmax, since a
record can carry more than one diagnosis).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 15, stride: int = 1):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.act(out + identity)


class ResNet1d(nn.Module):
    """4 stages, 2 blocks each (ResNet-18-style depth), channels 64-128-256-512.
    18.5M parameters at kernel_size=15, 12 input leads, 5 output labels
    (measured by running this file directly, not estimated)."""

    def __init__(self, n_labels: int, n_leads: int = 12, kernel_size: int = 15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, 64, kernel_size=31, stride=2, padding=15, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        channels = [64, 128, 256, 512]
        stages = []
        in_ch = 64
        for i, out_ch in enumerate(channels):
            stride = 1 if i == 0 else 2
            stages.append(ResBlock1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride))
            stages.append(ResBlock1d(out_ch, out_ch, kernel_size=kernel_size, stride=1))
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(channels[-1], n_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x)  # logits; apply sigmoid outside for probabilities


if __name__ == "__main__":
    m = ResNet1d(n_labels=5)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"params: {n_params:,}")
    x = torch.randn(2, 12, 5000)
    y = m(x)
    print("output shape:", y.shape)
