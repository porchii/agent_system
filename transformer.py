import torch

class Attention(torch.nn.Module):
    def __init__(self, d_model, head_dim):
        super().__init__()
        self.head_dim = head_dim

        self.proj_q = torch.nn.Linear(d_model, head_dim)
        self.proj_k = torch.nn.Linear(d_model, head_dim)
        self.proj_v = torch.nn.Linear(d_model, head_dim)

    def forward(self, x):
        q = self.proj_q(x)
        k = self.proj_k(x)
        v = self.proj_v(x)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        mask = torch.ones(
            attn_scores.shape[-2:],
            dtype=torch.bool,
            device=attn_scores.device,
        ).tril()
        attn_scores = attn_scores.masked_fill(~mask, float("-inf"))

        attn_weights = torch.nn.functional.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_weights, v)

        return output

class MHA_block(torch.nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("n_heads must be positive and divide d_model")
        self.head_dim = d_model // n_heads

        attention_heads = [Attention(d_model, self.head_dim) for _ in range(n_heads)]
        self.attention_heads = torch.nn.ModuleList(attention_heads)

    def forward(self, x): # x: (B, seq_len, d_model)
        attention_outputs = [head(x) for head in self.attention_heads]
        return torch.cat(attention_outputs, dim=-1)

class FeedForward(torch.nn.Module):
    def __init__(self, d_model, ff_dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(d_model, ff_dim)
        self.linear2 = torch.nn.Linear(ff_dim, d_model)

    def forward(self, x):
        w = self.linear1(x)
        w = torch.nn.functional.relu(w)
        return self.linear2(w)


class Transformer(torch.nn.Module):
    def __init__(self, d_model, n_heads, ff_dim, vocab_size, seq_len):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, d_model)
        self.positional_embedding = torch.nn.Embedding(seq_len, d_model)
        self.mha_block = MHA_block(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, ff_dim)
        self.output_projection = torch.nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        pos = torch.arange(x.size(1), device=x.device)
        x = x + self.positional_embedding(pos)
        attn_output = self.mha_block(x)
        x = x + attn_output
        x = x + self.feed_forward(x)
        return self.output_projection(x)