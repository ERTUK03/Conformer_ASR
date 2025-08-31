import torch

def make_pad_mask(lengths, max_len=None):
    batch_size = lengths.size(0)
    if max_len is None:
        max_len = lengths.max().item()
    seq_range = torch.arange(0, max_len, device=lengths.device)
    mask = seq_range.unsqueeze(0).expand(batch_size, -1) < lengths.unsqueeze(1)
    return mask 
