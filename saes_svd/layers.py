import torch
from torch import nn


class SAESSVDLinear(nn.Module):
    """Low-rank replacement for nn.Linear produced by SAES-SVD."""

    def __init__(self, in_features, out_features, rank, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.v_proj = nn.Linear(in_features, rank, bias=False)
        self.u_proj = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x):
        return self.u_proj(self.v_proj(x))
