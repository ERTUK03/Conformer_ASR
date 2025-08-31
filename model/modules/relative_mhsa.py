import torch, torch.nn.functional as F
from .noisy_layer import NoisyLayer
from .relative_positional_encoding import RelativePositionalEncoding
from ..utils import make_pad_mask

class RelativeMHSA(torch.nn.Module):
    def __init__(self, dim, head_num, max_seq_len, std):
        super().__init__()
        self.dim = dim
        self.head_num = head_num
        self.head_dim = int(self.dim/self.head_num)

        self.query_weights = NoisyLayer(torch.nn.Linear(dim, dim), std)
        self.key_weights = NoisyLayer(torch.nn.Linear(dim, dim), std)
        self.value_weights = NoisyLayer(torch.nn.Linear(dim, dim), std)
        self.embeddings_weights = NoisyLayer(torch.nn.Linear(dim, dim), std)

        self.rel_pos_encoding = RelativePositionalEncoding(max_seq_len, dim)

        self.linear_out = NoisyLayer(torch.nn.Linear(dim, dim), std)

        self.u_bias = torch.nn.Parameter(torch.Tensor(self.head_num, self.head_dim))
        self.v_bias = torch.nn.Parameter(torch.Tensor(self.head_num, self.head_dim))

        torch.nn.init.xavier_uniform_(self.u_bias)
        torch.nn.init.xavier_uniform_(self.v_bias)

    def forward(self, query, key, value, mask):
        batch_size, seq_size, _ = query.shape

        query = self.query_weights(query).view(batch_size, -1, self.head_num, self.head_dim)
        key = self.key_weights(key).view(batch_size, -1, self.head_num, self.head_dim).transpose(1,2)
        value = self.value_weights(value).view(batch_size, -1, self.head_num, self.head_dim).transpose(1,2)

        encodings = self.rel_pos_encoding(seq_size)

        encodings = self.embeddings_weights(encodings).view(seq_size, seq_size, self.head_num, self.head_dim).permute(2,3,0,1)

        term_a_c = torch.matmul((query+self.u_bias).transpose(1,2), key.transpose(2,3))
        term_b_d = torch.einsum('bhtd,hdst->bhst', (query+self.v_bias).transpose(1,2), encodings)

        terms = term_a_c+term_b_d

        if mask is not None:
            max_len = terms.size(-1)
            mask = make_pad_mask(mask, max_len=max_len)
            mask = mask.unsqueeze(1).unsqueeze(2).to(terms.device)
            terms = terms.masked_fill(mask == 0, -1e4)

        attn_logits = terms

        score = F.softmax(attn_logits,-1)

        attention = torch.matmul(score, value).transpose(1,2)

        result = attention.reshape(batch_size,-1,self.dim)

        return self.linear_out(result)
