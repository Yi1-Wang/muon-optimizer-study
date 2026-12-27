"""Muon, AdamW, Fro and Nesterov updates for the eight hidden matrices."""

import math

import torch

from .config import ADAM_BETAS, AUX_LR, BETA, SHRINK, UPDATES, WARM


def ns5(h):
    """Five quintic steps in the input dtype. Update.step applies the shape factor."""
    transposed = h.size(0) > h.size(1)
    x = h.T if transposed else h
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
    return x.T if transposed else x


class Update:
    """Same relative shrinkage for hidden matrices in all four methods."""

    def __init__(self, model, method, peak):
        self.method, self.peak = method, peak
        self.hidden, aux = model.groups()
        self.aux = torch.optim.AdamW(
            aux, lr=AUX_LR, betas=ADAM_BETAS, eps=1e-8, weight_decay=0.0, foreach=False
        )
        if method == "adamw":
            self.adam = torch.optim.AdamW(
                self.hidden,
                lr=peak,
                betas=ADAM_BETAS,
                eps=1e-8,
                weight_decay=SHRINK / peak,
                foreach=False,
            )
        else:
            self.buf = [torch.zeros_like(p) for p in self.hidden]

    @torch.no_grad()
    def step(self, multiplier):
        self.aux.param_groups[0]["lr"] = AUX_LR * multiplier
        self.aux.step()
        eta = self.peak * multiplier
        if self.method == "adamw":
            self.adam.param_groups[0]["lr"] = eta
            self.adam.step()
            return
        for p, buf in zip(self.hidden, self.buf, strict=True):
            g = p.grad
            buf.lerp_(g, 1 - BETA)
            h = torch.lerp(g, buf, BETA)
            m, n = h.shape
            if self.method == "muon":
                direction = ns5(h) * math.sqrt(max(1, m / n))
            elif self.method == "fro":
                direction = h / (h.norm() + 1e-7) * math.sqrt(m)
            elif self.method == "nag":
                direction = h / (1 - BETA)
            else:
                raise ValueError(self.method)
            p.mul_(1 - SHRINK * multiplier).add_(direction, alpha=-eta)


def schedule(k):
    """k=1,...,UPDATES. Linear warmup then cosine from 1 to 0.1."""
    if k <= WARM:
        return k / WARM
    return 0.55 + 0.45 * math.cos(math.pi * (k - WARM) / (UPDATES - WARM))
