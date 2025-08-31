import torch
from .noisy_layer import NoisyLayer

class FeedForwardModule(torch.nn.Module):
    def __init__(self, dim, factor, dropout_p, std):
        super().__init__()
        self.module = torch.nn.Sequential(
            torch.nn.LayerNorm(dim),
            NoisyLayer(torch.nn.Linear(in_features = dim, out_features = factor*dim), std),
            torch.nn.SiLU(),
            torch.nn.Dropout(dropout_p),
            NoisyLayer(torch.nn.Linear(in_features = factor*dim, out_features = dim), std),
            torch.nn.Dropout(dropout_p)
        )

    def forward(self, x):
        res = x
        x = self.module(x)
        return x + res
