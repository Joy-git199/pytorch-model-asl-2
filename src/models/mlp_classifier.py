from __future__ import annotations

import torch
import torch.nn as nn


class LandmarkMLP(nn.Module):
    """
    Lightweight MLP for 21x3 landmark classification.

    Input: flattened 63-dim vector from (21, 3) hand landmarks.
    Output: class logits for gesture classification.
    """

    def __init__(
        self,
        input_dim: int = 63,
        num_classes: int = 29,
        hidden_dims: tuple[int, int] = (128, 64),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
