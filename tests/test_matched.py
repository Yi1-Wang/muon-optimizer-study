"""Compare the implemented transfer with independent moment and SVD formulas."""

import math
import unittest

if __package__:
    from ._torch_case import TorchCase, torch
else:
    from _torch_case import TorchCase, torch

if torch is not None:
    from muon_study.lm import experiment as e
    from muon_study.lm import matched


class SmallModel:
    """Include wide, tall and square matrices, plus one auxiliary vector."""

    def __init__(self):
        self.hidden = [
            torch.nn.Parameter(0.02 * torch.randn(m, n)) for m, n in [(11, 4), (6, 6), (4, 11)]
        ]
        self.bias = torch.nn.Parameter(torch.zeros(5))

    def groups(self):
        return self.hidden, [self.bias]


def reference(method, g, k, first, second):
    b1, b2 = e.ADAM_BETAS
    # Use a direct recurrence in double precision, independent of the optimizer.
    first.mul_(b1).add_(g, alpha=1 - b1)
    second.mul_(b2).addcmul_(g, g, value=1 - b2)
    if method == "adamw":
        return (first / (1 - b1**k)) / ((second / (1 - b2**k)).sqrt() + 1e-8)
    h = (1 - e.BETA) * g + e.BETA * first
    m, n = h.shape
    if method == "nag":
        return h / (1 - e.BETA)
    if method == "fro":
        return math.sqrt(m) * h / (h.norm() + 1e-7)
    u, s, vh = torch.linalg.svd(h, full_matrices=False)
    x = s / (h.norm() + 1e-7)
    for _ in range(5):
        x = 3.4445 * x - 4.775 * x**3 + 2.0315 * x**5
    return (u * x) @ vh * math.sqrt(max(1, m / n))


class MatchedUpdateTests(TorchCase):
    threads = 2
    precision = "float32"

    def test_update_lengths_and_directions(self):
        for method in matched.DONORS:
            for transfer in (False, True):
                with self.subTest(method=method, transfer=transfer):
                    self.check_update(method, transfer)

    def check_update(self, method, transfer):
        torch.default_generator.manual_seed(151)
        model = SmallModel()
        opt = e.Update(model, method, 0.02)
        first = [torch.zeros_like(p, dtype=torch.float64) for p in model.hidden]
        second = [x.clone() for x in first]
        auxiliary = model.bias.detach().clone().requires_grad_()
        aux_opt = torch.optim.AdamW(
            [auxiliary], lr=e.AUX_LR, betas=e.ADAM_BETAS, weight_decay=0.0, eps=1e-8, foreach=False
        )
        for k in range(1, 66):
            u = e.schedule(k)
            expected = []
            target = [0.004, 0.008, 0.003] if transfer else None
            for j, p in enumerate(model.hidden):
                p.grad = torch.randn_like(p) * (0.2 + k / 100)
                d = reference(method, p.grad.double(), k, first[j], second[j])
                length = target[j] if transfer else opt.peak * u * d.norm().item()
                base = p.detach().double() * (1 - e.SHRINK * u)
                expected.append((base - length * d / d.norm(), length))
            model.bias.grad = torch.randn_like(model.bias)
            auxiliary.grad = model.bias.grad.clone()
            aux_opt.param_groups[0]["lr"] = u * e.AUX_LR
            aux_opt.step()
            lengths, residual = matched.update(opt, k, target)
            self.assertTrue(0 <= residual < 1e-3, f"step {k}, norm error {residual}")
            torch.testing.assert_close(model.bias, auxiliary, atol=0.0, rtol=0.0)
            for j, (p, (value, length)) in enumerate(zip(model.hidden, expected, strict=True)):
                self.assertTrue(
                    math.isclose(lengths[j], length, rel_tol=1e-5),
                    f"incorrect step length at {k}, matrix {j}",
                )
                torch.testing.assert_close(p.double(), value, atol=3e-7, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
