import torch
from .convolution_subsampling import ConvolutionSubsampling
from .noisy_layer import NoisyLayer
from .conformer_block import ConformerBlock

class ConformerEncoder(torch.nn.Module):
    def __init__(self, input_dim, dim, dropout_p, head_num, max_seq_len, factor, block_num, channels, std):
        super().__init__()
        self.subsampling = ConvolutionSubsampling(input_dim, dim, std)
        self.input_proj = NoisyLayer(torch.nn.Linear(dim*(((channels-1)//2-1)//2),dim),std)
        self.dropout = torch.nn.Dropout(dropout_p)
        self.blocks = torch.nn.ModuleList([ConformerBlock(dim, head_num, max_seq_len, factor, dropout_p, std) for _ in range(block_num)])
        self.block_num = block_num

    def forward(self, x, mask, return_intermediate, inter_block):
        x = self.subsampling(x)
        x = self.input_proj(x)
        x = self.dropout(x)

        inter_out = None
        for i, block in enumerate(self.blocks):
            x = block(x, mask)
            if return_intermediate and i == inter_block:
                inter_out = x

        return x, inter_out
