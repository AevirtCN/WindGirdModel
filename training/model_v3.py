"""Availtr V3 (1220-d feature MLP) and V3 mini (compact student)."""
from __future__ import annotations
import torch
import torch.nn as nn

class AvailtrV3(nn.Module):
    def __init__(self, in_dim: int = 1220, hidden: int = 512, mid: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, mid), nn.LayerNorm(mid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mid, 1),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)

def build_v3(kind: str = "base") -> AvailtrV3:
    if kind == "mini":
        return AvailtrV3(hidden=192, mid=96, dropout=0.1)
    return AvailtrV3(hidden=512, mid=256, dropout=0.2)

def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
