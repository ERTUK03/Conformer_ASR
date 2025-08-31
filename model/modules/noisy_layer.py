import torch

class NoisyLayer(torch.nn.Module):
    def __init__(self, layer, std):
        super().__init__()
        self.layer = layer
        self.std = std

    def forward(self, x):
        if self.training:
            noise = torch.randn_like(self.layer.weight)*self.std
            noise_weight = self.layer.weight+noise
            if isinstance(self.layer, torch.nn.Linear):
                return torch.nn.functional.linear(x, noise_weight, self.layer.bias)

            elif isinstance(self.layer, torch.nn.Conv2d):
                return torch.nn.functional.conv2d(x, noise_weight, self.layer.bias,
                                                  stride = self.layer.stride,
                                                  padding = self.layer.padding,
                                                  dilation = self.layer.dilation,
                                                  groups = self.layer.groups)

            elif isinstance(self.layer, torch.nn.Conv1d):
                return torch.nn.functional.conv1d(x, noise_weight, self.layer.bias,
                                                  stride = self.layer.stride,
                                                  padding = self.layer.padding,
                                                  dilation = self.layer.dilation,
                                                  groups = self.layer.groups)

        else:
            return self.layer(x)
