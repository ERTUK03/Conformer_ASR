import torch
from .noisy_layer import NoisyLayer

class ConvolutionSubsampling(torch.nn.Module):
    def __init__(self, input_dim, output_dim, std):
        super().__init__()
        self.module = torch.nn.Sequential(
            NoisyLayer(torch.nn.Conv2d(input_dim, output_dim, kernel_size = 3, stride = 2), std),
            torch.nn.ReLU(),
            NoisyLayer(torch.nn.Conv2d(output_dim, output_dim, kernel_size = 3, stride = 2), std),
            torch.nn.ReLU()
        )

    def forward(self, x):
        x = x.transpose(1,2)
        x = x.unsqueeze(1)
        x = self.module(x)
        batch, channel, time, frequency = x.size()

        x = x.transpose(1,2)
        x = x.reshape(batch,time,channel*frequency)
        return x
