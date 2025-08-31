import torch

class ResConnection(torch.nn.Module):
    def __init__(self, module, mult = 1):
        super().__init__()
        self.module = module
        self.mult = mult

    def forward(self, x, mask=None):
        res = x
        if mask is not None:
            out = self.module(x, mask)
        else:
            out = self.module(x)
        scaled = self.mult * out
        result = scaled + res
        return result
