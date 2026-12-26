"""Cross-check optimizer formulas using float64, synthetic gradients and SVD."""

import copy
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lm"))
import experiment as exp
import torch

torch.manual_seed(833)
exp.setup(1)
torch.set_default_dtype(torch.float64)
assert (exp.UPDATES, exp.EVERY, exp.UPDATES % exp.EVERY) == (1200, 50, 0)
assert not set(exp.PAIRED).intersection(exp.TUNING)
assert abs(exp.schedule(1) - 1 / 60) < 1e-14
assert exp.schedule(60) == 1
assert abs(exp.schedule(1200) - 0.1) < 1e-14
assert all(0 < exp.schedule(k) <= 1 for k in range(1, 1201))
train, val, test, vocab = exp.load_data()
print("split", len(train), len(val), len(test), vocab)
model = exp.Model(vocab)
hidden, aux = model.groups()
print(
    "count",
    sum(p.numel() for p in model.parameters()),
    sum(p.numel() for p in hidden),
    sum(p.numel() for p in aux),
)
print("scored", (len(val) - 1) // 64 * 64)
for seed in exp.TUNING + exp.PAIRED:
    starts = exp.sample_starts(train, seed)
    assert starts.min() >= 0 and starts.max() + exp.LENGTH < len(train)

with torch.no_grad():
    tokens = torch.randint(vocab, (4, 64))
    pred = model(tokens)
    tokens[:, 32:] = torch.randint(vocab, (4, 32))
    pp = model(tokens)
    assert torch.equal(pred[:, :32], pp[:, :32])
    short = val[: (65 * 64 + 13)]
    ce, acc = exp.evaluate(model, short)
    scores = model(short[: 65 * 64].reshape(65, 64)).reshape(-1, vocab)
    targets = short[1 : 65 * 64 + 1]
    gt = -scores.log_softmax(dim=-1)[torch.arange(len(targets)), targets].mean()
    assert abs(gt.item() - ce) < 1e-12
    assert abs((scores.argmax(-1) == targets).double().mean().item() - acc) < 1e-12
    print("causality, targets, cross-entropy and accuracy OK")


def independent_direction(h, key):
    m, n = h.size()
    if key == "muon":
        u, s, vt = torch.linalg.svd(h, full_matrices=False)
        s = s / ((s**2).sum().sqrt() + 1e-7)
        for _ in range(5):
            s = 3.4445 * s - 4.775 * s**3 + 2.0315 * s**5
        return (u @ torch.diag(s) @ vt) * math.sqrt(max(1, m / n))
    if key == "fro":
        return h * math.sqrt(m) / ((h**2).sum().sqrt() + 1e-7)
    raise ValueError


for key, grid in exp.GRID.items():
    peak = grid[2]
    model1 = copy.deepcopy(model)
    opt = exp.Update(model1, key, peak)
    hidd, a = model1.groups()
    h_ref = [p.detach().clone() for p in hidd]
    a_ref = [p.detach().clone() for p in a]
    asum = [torch.zeros_like(p) for p in a]
    avar = [torch.zeros_like(p) for p in a]
    moms = [torch.zeros_like(p) for p in hidd]
    sec = [torch.zeros_like(p) for p in hidd]
    if key == "nag":
        sgd = torch.optim.SGD(h_ref, lr=peak, momentum=0.9, nesterov=True, weight_decay=0.0)
    errors = []

    def calc_adam(mu, m2, g, k):
        b, c = exp.ADAM_BETAS
        mu.mul_(b).add_(g, alpha=1 - b)
        m2.mul_(c).add_(g * g, alpha=1 - c)
        return (mu / (1 - b**k)) / ((m2 / (1 - c**k)).sqrt() + 1e-8)

    for k, sched in enumerate([1, 25, 60, 595, 1200], 1):
        s = exp.schedule(sched)
        for p in model1.parameters():
            p.grad = torch.randn_like(p) * 0.1
        for j, p in enumerate(a):
            a_ref[j].sub_(exp.AUX_LR * s * calc_adam(asum[j], avar[j], p.grad, k))
        for j, p in enumerate(hidd):
            g = p.grad
            h_ref[j].mul_(1 - exp.SHRINK * s)
            if key == "adamw":
                direction = calc_adam(moms[j], sec[j], g, k)
            elif key == "nag":
                h_ref[j].grad = g.clone()
                continue
            else:
                moms[j] = 0.9 * moms[j] + 0.1 * g
                h = 0.1 * g + 0.9 * moms[j]
                direction = independent_direction(h, key)
            h_ref[j].sub_(peak * s * direction)
        if key == "nag":
            sgd.param_groups[0]["lr"] = peak * s
            sgd.step()
        opt.step(s)
        errors.append(
            max((t.detach() - u).abs().max().item() for t, u in zip(hidd + a, h_ref + a_ref))
        )
    print(key, "max element error", max(errors))
    assert max(errors) < 1e-12
