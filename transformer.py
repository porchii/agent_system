import torch


class MHA(torch.nn.Module):

    def __init__(self, d_model, d_head):
        super().__init__()

        self.q_proj = torch.nn.Linear(d_model, d_head)
        self.k_proj = torch.nn.Linear(d_model, d_head)
        self.v_proj = torch.nn.Linear(d_model, d_head)

        self.d_head = d_head

    def forward(self, x: torch.Tensor):
        B, seq_len, d_model = x.size()
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        attn_scores = q @ k.transpose(-2, -1) / self.d_head ** 0.5

        mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
        diagonal=1,
        )
        attn_scores=torch.masked_fill(attn_scores, mask=mask, value=-torch.inf)

        return torch.softmax(attn_scores, dim=-1) @ v


class FeedForward(torch.nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()

        self.ff = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_ff),
            torch.nn.GELU(),
            torch.nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor):
        return self.ff(x)
        

class Attention(torch.nn.Module):
    def __init__(self, d_model, d_head, n_heads):
        super().__init__()

        self.blcks = torch.nn.ModuleList(
            MHA(d_model, d_head) for _ in range(n_heads)
        )

        self.proj = torch.nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor):
        out = torch.concat(
            [m(x) for m in self.blcks]
        ,dim=-1)
        return self.proj(out)


    
class Transformer(torch.nn.Module):
    def __init__(self, layers, d_model, n_heads, d_ff):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model div by d_heads req")

        d_head = d_model // n_heads

        self.att_norm = torch.nn.LayerNorm(d_model)
        self.ff_norm = torch.nn.LayerNorm(d_model)


        

        self.layers = torch.nn.ModuleList(
           torch.nn.ModuleList((Attention(d_model, d_head, n_heads), FeedForward(d_model, d_ff))) for _ in range(layers)
        )


    def forward(self, x: torch.Tensor):
        out = x
        for att, ff in self.layers:
            out = out + att(self.att_norm(out))
            out = out + ff(self.ff_norm(out))
        return out