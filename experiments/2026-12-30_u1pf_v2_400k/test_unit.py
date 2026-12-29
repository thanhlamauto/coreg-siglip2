"""CPU unit tests of the unified prior and of the two-phase schedule (about a minute)."""
import os, sys
import torch
from models_fast import build_fast_reg_sit
from unified import PriorGate, UnifiedPrior, UnifiedWrapper, attn_one_token, lam_prior_at, pf_prob_at, prior_forcing

torch.manual_seed(0)
reg = build_fast_reg_sit(os.environ["REPA_DIR"], "B", seed=0); g = PriorGate(); g.init_from(reg)
assert sum(p.numel() for p in g.parameters()) == 1_774_848
assert torch.equal(g.prior_skip.weight, torch.eye(768)) and not g.prior_skip.bias.any() and not g.prior_out_head.weight.any()
assert torch.equal(g.prior_in_proj.weight, reg.cls_projectors2.weight) and g.prior_in_proj.weight is not reg.cls_projectors2.weight
p = UnifiedPrior(reg, g).eval(); c, y = torch.randn(4, 768), torch.arange(4); s = torch.rand(4)
assert torch.equal(p(c, s, y), c), "at step 0 the prior must return its input"
at = reg.sit.blocks[0].attn; x = torch.randn(4, 768)
assert (attn_one_token(at, x) - at(x[:, None])[:, 0]).abs().max() < 1e-5, "one-token shortcut differs from full attention"
print("OK gate: 1,774,848 parameters, skip = I, zero output head, one-token attention is exact")

for b in reg.sit.blocks: torch.nn.init.normal_(b.adaLN_modulation[1].weight, std=0.02)
torch.nn.init.normal_(g.prior_out_head.weight, std=0.02)
w = UnifiedWrapper(reg, g, 8, False).train(); c0 = torch.randn(4, 768, requires_grad=True)
_, _, lp = w(torch.randn(4, 4, 32, 32), s, y, c0.detach(), c0); lp.backward()
assert c0.grad is None, "the prior loss reached DINO"
assert all(q.grad is not None for q in g.parameters()) and reg.sit.blocks[0].mlp.fc1.weight.grad.abs().sum() > 0
print("OK detach: 0 gradient from the prior loss to c0; the gate and the shared blocks get gradients")

L = lambda t: round(lam_prior_at(t, 0.05, 1000, 0.20, 50_000, 5000), 6)
assert L(0) == 5e-5 and L(999) == L(5000) == L(49_999) == L(50_000) == 0.05 and L(52_500) == 0.125 and L(55_000) == L(399_999) == 0.20
Q = lambda t: round(pf_prob_at(t, 0.5, 50_000, 5000), 6)
assert Q(49_999) == Q(50_000) == 0 and Q(52_500) == 0.25 and Q(55_000) == Q(399_999) == 0.5
c0 = torch.randn(64, 768) * 1.72; gen = torch.Generator().manual_seed(0); y = torch.arange(64)
c, _ = prior_forcing(p.eval(), c0, y, 0.05, 0.30, gen, False); r = lambda z: z.pow(2).mean(-1).sqrt()
assert (r(c) - r(c0)).abs().max() < 1e-4 and not c.requires_grad
print("OK schedule: lambda 0 -> 0.05 (1K), 0.05 -> 0.20 (50K-55K); prior-forcing 0 -> 0.5 (50K-55K), RMS restored\nUNIT_OK")
