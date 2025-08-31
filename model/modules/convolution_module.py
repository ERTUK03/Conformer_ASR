import torch
from .transpose import Transpose
from .pointwise import PointwiseConvolution
from .depthwise import DepthwiseConvolution

class ConvolutionModule(torch.nn.Module):
    def __init__(self, dim, dropout_p, std):
        super().__init__()
        self.module = torch.nn.Sequential(
            torch.nn.LayerNorm(dim),
            Transpose(),
            PointwiseConvolution(dim,dim*2, std),
            torch.nn.GLU(1),
            DepthwiseConvolution(dim, std),
            Transpose(), 
            torch.nn.LayerNorm(dim),
            Transpose(), 
            torch.nn.SiLU(),
            PointwiseConvolution(dim,dim, std),
            torch.nn.Dropout(dropout_p),
            Transpose()
        )

    def forward(self, x):
        res = x
        x = self.module(x)
        return x + res   
