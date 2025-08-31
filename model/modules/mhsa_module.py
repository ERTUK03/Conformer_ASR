import torch
from .relative_mhsa import RelativeMHSA

class MHSAModule(torch.nn.Module):
    def __init__(self, dim, head_num, dropout_p, max_seq_len, std):
        super().__init__()
        self.layer_norm = torch.nn.LayerNorm(dim)
        self.relative_mhsa = RelativeMHSA(dim, head_num, max_seq_len, std)
        self.dropout = torch.nn.Dropout(dropout_p)

    def forward(self, x, mask):
        x = self.layer_norm(x)
        x = self.relative_mhsa(x, x, x, mask)
        x = self.dropout(x)
        return x
