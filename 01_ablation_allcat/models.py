from __future__ import annotations

import torch
import torch.nn as nn


class LandmarkOnlyModel(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dims: tuple[int, ...] = (256, 128, 64), dropout: float = 0.15) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, dim),
                    nn.BatchNorm1d(dim),
                    nn.SiLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev = dim
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(prev, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))
