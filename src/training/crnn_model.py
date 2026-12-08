"""CRNN: свёрточный backbone (VGG-подобный, BatchNorm) + 2×BiLSTM + линейный слой, обучение с CTC.

Вход: grayscale-строка 1×64×W (значения в [-1, 1], текст тёмный → после инверсии светлый).
Высота сворачивается в 1, ширина уменьшается в 4 раза: T = W / 4 шагов по времени.
Выход: логиты (T, B, C), C = len(alphabet) + 1, индекс 0 — blank.
"""
from __future__ import annotations

import torch
from torch import nn


def _conv(cin: int, cout: int) -> list[nn.Module]:
    return [nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class CRNN(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 256, lstm_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            *_conv(1, 64), nn.MaxPool2d(2, 2),                 # 32 × W/2
            *_conv(64, 128), nn.MaxPool2d(2, 2),               # 16 × W/4
            *_conv(128, 256), *_conv(256, 256), nn.MaxPool2d((2, 1), (2, 1)),   # 8 × W/4
            *_conv(256, 512), *_conv(512, 512), nn.MaxPool2d((2, 1), (2, 1)),   # 4 × W/4
            *_conv(512, 512), nn.Dropout2d(dropout * 0.5),
        )
        self.rnn = nn.LSTM(512 * 4, hidden, num_layers=lstm_layers, bidirectional=True,
                           dropout=dropout if lstm_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x)                       # B, 512, 4, T
        b, c, h, t = f.shape
        f = f.permute(3, 0, 1, 2).reshape(t, b, c * h)   # T, B, 2048
        y, _ = self.rnn(f)
        return self.fc(self.drop(y))          # T, B, C

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        return torch.div(widths, 4, rounding_mode="floor").clamp(min=1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
