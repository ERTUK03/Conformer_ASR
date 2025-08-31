import torch

class RelativePositionalEncoding(torch.nn.Module):
    def __init__(self, max_seq_length, dim):
        super().__init__()
        self.max_seq_length = max_seq_length
        self.rel_pos_emb = torch.nn.Embedding(2 * self.max_seq_length - 1, dim)

    def get_relative_positions(self, seq_len, device=None):
        range_vec = torch.arange(seq_len, device=device)
        rel_pos = range_vec[None, :] - range_vec[:, None]
        rel_pos += self.max_seq_length - 1
        return rel_pos

    def forward(self, seq_len):
        device = self.rel_pos_emb.weight.device
        relative_position_matrix = self.get_relative_positions(seq_len, device)
        return self.rel_pos_emb(relative_position_matrix)
