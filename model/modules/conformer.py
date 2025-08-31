import torch
from .conformer_encoder import ConformerEncoder

class Conformer(torch.nn.Module):
    def __init__(self, input_dim, encoder_dim, dropout_p, 
                 head_num, max_seq_len, factor, block_num, 
                 channels, vocab_size, std, pad_token_id):
        super().__init__()
        self.encoder = ConformerEncoder(input_dim, encoder_dim, dropout_p, head_num, max_seq_len, factor, block_num, channels, std)
        self.ctc_proj = torch.nn.Linear(encoder_dim, vocab_size)
        self.inter_proj = torch.nn.Linear(encoder_dim, vocab_size)

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

            elif isinstance(m, torch.nn.Conv1d) or isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

            elif isinstance(m, torch.nn.LayerNorm):
                torch.nn.init.ones_(m.weight)
                torch.nn.init.zeros_(m.bias)

    def forward(self, x, mask=None, return_intermediate=False, inter_block=6):
        final_out, inter_out = self.encoder(x, mask, return_intermediate, inter_block)
        logits = self.ctc_proj(final_out)

        inter_logits = None
        if return_intermediate and inter_out is not None:
            inter_logits = self.inter_proj(inter_out)

        return logits, inter_logits
