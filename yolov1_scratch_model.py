"""YOLOv1-style detector for Pascal VOC, with the project's ReLU6 variant."""

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, bias=True, **kwargs)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x))


class YOLOv1GoogLeNet(nn.Module):
    """24 convolutions, two linear layers and a raw [N, S, S, C + 5B] grid."""

    def __init__(self, S=7, B=2, C=20):
        super().__init__()
        if min(S, B, C) < 1:
            raise ValueError("Grid size, boxes per cell and class count must be positive")
        self.S, self.B, self.C = S, B, C
        self.backbone = nn.Sequential(
            ConvBlock(3, 64, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(2, 2),
            ConvBlock(64, 192, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            ConvBlock(192, 128, kernel_size=1),
            ConvBlock(128, 256, kernel_size=3, padding=1),
            ConvBlock(256, 256, kernel_size=1),
            ConvBlock(256, 512, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            ConvBlock(512, 256, kernel_size=1),
            ConvBlock(256, 512, kernel_size=3, padding=1),
            ConvBlock(512, 256, kernel_size=1),
            ConvBlock(256, 512, kernel_size=3, padding=1),
            ConvBlock(512, 256, kernel_size=1),
            ConvBlock(256, 512, kernel_size=3, padding=1),
            ConvBlock(512, 256, kernel_size=1),
            ConvBlock(256, 512, kernel_size=3, padding=1),
            ConvBlock(512, 512, kernel_size=1),
            ConvBlock(512, 1024, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            ConvBlock(1024, 512, kernel_size=1),
            ConvBlock(512, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 512, kernel_size=1),
            ConvBlock(512, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 1024, kernel_size=3, stride=2, padding=1),
            ConvBlock(1024, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 1024, kernel_size=3, padding=1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024 * S * S, 4096),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, S * S * (B * 5 + C)),
        )

    def forward(self, x):
        side = self.S * 64
        if not torch.jit.is_tracing() and (x.ndim != 4 or x.shape[1:] != (3, side, side)):
            raise ValueError(f"Expected RGB input [N, 3, {side}, {side}], got {tuple(x.shape)}")
        logits = self.fc(self.backbone(x))
        return logits.reshape(x.shape[0], self.S, self.S, self.B * 5 + self.C)
