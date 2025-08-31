import torch
from .residual_connection import ResConnection
from .feed_forward_module import FeedForwardModule
from .mhsa_module import MHSAModule
from .convolution_module import ConvolutionModule

class ConformerBlock(torch.nn.Module):
    def __init__(self, dim, head_num, max_seq_len, factor, dropout_p, std):
        super().__init__()
        self.feed_forward_module_1 = ResConnection(FeedForwardModule(dim, factor, dropout_p, std),0.5)
        self.mhsa_module = ResConnection(MHSAModule(dim, head_num, dropout_p, max_seq_len, std))
        self.conv_module = ResConnection(ConvolutionModule(dim, dropout_p, std))
        self.feed_forward_module_2 = ResConnection(FeedForwardModule(dim, factor, dropout_p, std),0.5)
        self.layer_norm = torch.nn.LayerNorm(dim)

    def forward(self, x, mask):
        x = self.feed_forward_module_1(x)
        x = self.mhsa_module(x, mask)
        x = self.conv_module(x)
        x = self.feed_forward_module_2(x)
        x = self.layer_norm(x)
        return x
