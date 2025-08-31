import torch
from .noisy_layer import NoisyLayer

class DepthwiseConvolution(torch.nn.Module):
    def __init__(self, in_channels, std):
        super().__init__()
        self.conv = NoisyLayer(torch.nn.Conv1d(in_channels, in_channels, kernel_size=31, groups = in_channels, padding=(31-1)//2), std)

    def forward(self, x):
        x = self.conv(x)
        return x
