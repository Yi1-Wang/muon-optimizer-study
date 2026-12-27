"""Causal character Transformer and hidden-matrix parameter grouping."""

import torch
import torch.nn.functional as F
from torch import nn

from .config import BLOCKS, HEADS, LENGTH, D


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.up, self.down = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(self.ln1(x)).view(b, t, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4).unbind()
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(b, t, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.token = nn.Embedding(vocab, D)
        self.pos = nn.Embedding(LENGTH, D)
        self.blocks = nn.Sequential(*[Block() for _ in range(BLOCKS)])
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def groups(self):
        hidden = [p for p in self.blocks.parameters() if p.ndim == 2]
        handles = {id(p) for p in hidden}
        aux = [p for p in self.parameters() if id(p) not in handles]
        assert len(hidden) == 4 * BLOCKS and len(hidden) + len(aux) == len(list(self.parameters()))
        return hidden, aux

    def forward(self, x):
        h = self.token(x) + self.pos(torch.arange(x.size(1)))
        return self.head(self.norm(self.blocks(h)))
