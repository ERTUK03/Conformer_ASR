import torch
from .noisy_layer import NoisyLayer

class PointwiseConvolution(torch.nn.Module):
    def __init__(self, input_dim, output_dim, std):
        super().__init__()
        self.conv = NoisyLayer(torch.nn.Conv1d(input_dim, output_dim, kernel_size = 1), std)

    def forward(self, x):
        x = self.conv(x)
        return x
