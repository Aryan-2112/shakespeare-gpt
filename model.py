"""A small GPT (decoder-only transformer) and a bigram baseline, in plain PyTorch.

Shape names used in the comments:
    B = batch size, T = sequence length, C = embedding size,
    H = number of heads, D = size of one head (C // H), V = vocabulary size
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128  # longest context the model can look at
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0


class LanguageModel(nn.Module):
    """Loss and sampling, shared by both models. Subclasses define `logits`."""

    block_size: int

    def logits(self, idx):
        raise NotImplementedError

    def forward(self, idx, targets=None):
        logits = self.logits(idx)  # (B, T, V)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Extend idx (B, T) one token at a time, feeding each choice back in."""
        if temperature <= 0:
            raise ValueError("temperature must be greater than 0")
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size :])
            logits = logits[:, -1, :] / temperature  # only the last step matters
            if top_k is not None:
                kth_best = logits.topk(min(top_k, logits.size(-1))).values[:, [-1]]
                logits = logits.masked_fill(logits < kth_best, float("-inf"))
            next_idx = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class BigramModel(LanguageModel):
    """Baseline: predict the next character from the current character alone."""

    def __init__(self, config):
        super().__init__()
        self.block_size = config.block_size
        self.table = nn.Embedding(config.vocab_size, config.vocab_size)

    def logits(self, idx):
        return self.table(idx)


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention, with all heads computed in one batch."""

    def __init__(self, config):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        mask = torch.tril(torch.ones(config.block_size, config.block_size)).bool()
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        # One linear layer makes q, k and v; then split C into H heads of size D.
        q, k, v = (
            t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            for t in self.qkv(x).split(C, dim=2)
        )  # each (B, H, T, D)

        # Attention(Q, K, V) = softmax(Q K^T / sqrt(D)) V
        # Without the scaling, large dot products push softmax towards one-hot.
        wei = q @ k.transpose(-2, -1) * k.size(-1) ** -0.5  # (B, H, T, T)
        # Causal mask: a position must not see the characters that come after it.
        wei = wei.masked_fill(~self.mask[:T, :T], float("-inf"))
        wei = self.attn_dropout(F.softmax(wei, dim=-1))
        out = wei @ v  # (B, H, T, D)

        out = out.transpose(1, 2).reshape(B, T, C)  # put the heads side by side
        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):
    """Per-position MLP: attention gathers information, this processes it."""

    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: pre-norm, with a residual path around each part."""

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ffwd = FeedForward(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(LanguageModel):
    def __init__(self, config):
        super().__init__()
        self.block_size = config.block_size
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        # Weight tying: reading and writing characters share one table.
        self.head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def logits(self, idx):
        T = idx.size(1)
        if T > self.block_size:
            raise ValueError(f"sequence of {T} exceeds block_size {self.block_size}")
        positions = torch.arange(T, device=idx.device)
        x = self.dropout(self.tok_emb(idx) + self.pos_emb(positions))  # (B, T, C)
        return self.head(self.ln_f(self.blocks(x)))  # (B, T, V)


def build_model(kind, config):
    return {"bigram": BigramModel, "gpt": GPT}[kind](config)
