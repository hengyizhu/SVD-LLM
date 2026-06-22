import torch
from torch import nn


class WhitenedSVDLinear(nn.Module):
    def __init__(self, in_features, out_features, rank, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.u_proj = nn.Linear(rank, out_features, bias=bias)
        self.v_proj = nn.Linear(in_features, rank, bias=False)
        self.alpha = nn.Parameter(torch.ones(rank, dtype=torch.float32))

    def forward(self, x):
        hidden = self.v_proj(x)
        hidden = hidden * self.alpha.to(device=hidden.device, dtype=hidden.dtype)
        return self.u_proj(hidden)

