import torch


class CausalAttention(torch.nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = torch.nn.Linear(d_model, d_model)
        self.k_proj = torch.nn.Linear(d_model, d_model)
        self.v_proj = torch.nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        scores = q @ k.transpose(-2, -1) / q.size(-1) ** 0.5
        causal_mask = torch.ones(
            scores.shape[-2:], dtype=torch.bool, device=scores.device
        ).triu(diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        return weights @ v


class FeedForward(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_ff),
            torch.nn.ReLU(),
            torch.nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.attention_norm = torch.nn.LayerNorm(d_model)
        self.attention = CausalAttention(d_model)
        self.feed_forward_norm = torch.nn.LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.feed_forward_norm(x))


class Transformer(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        d_ff: int,
        max_seq_len: int,
    ):
        super().__init__()
        self.token_embedding = torch.nn.Embedding(vocab_size, d_model)
        self.position_embedding = torch.nn.Embedding(max_seq_len, d_model)
        self.blocks = torch.nn.ModuleList(
            TransformerBlock(d_model, d_ff) for _ in range(num_layers)
        )
        self.final_norm = torch.nn.LayerNorm(d_model)
        self.output_projection = torch.nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        if seq_len > self.position_embedding.num_embeddings:
            raise ValueError("Input sequence exceeds max_seq_len")

        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)

        return self.output_projection(self.final_norm(x))