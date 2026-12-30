"""CPU unit tests (under a minute, no DINO weights and no data needed): REPA_DIR=... python test_unit.py"""
import ast, os, re, tempfile
from pathlib import Path

import timm  # before torch.device("meta"): its lazy imports fail inside that context
import torch
import torch._dynamo

import models_fast as M
from p211_samplers import euler_guided_sample, make_guided_vel_fn, sde250_guided_async
from unified import (NULL, PriorGate, UnifiedPrior, UnifiedWrapper, attn_one_token, cls_noise_scale, joint_drop, lam_mult_for, lam_prior_at,
                     pf_prob_at, prior_forcing, sample_cls)

REPA, HERE = os.environ["REPA_DIR"], Path(__file__).resolve().parent

# ---- 1. the real XL model, on the meta device (shapes only)
with torch.device("meta"): xl, gx = M.build_fast_reg_sit(REPA, "XL"), PriorGate()
n_new = sum(p.numel() for p in gx.parameters()) + xl.null_cls_emb.numel()
at = xl.sit.blocks[0].attn
assert n_new == 2_367_360 and sum(p.numel() for p in gx.parameters()) == 2_366_592, n_new
assert len(xl.sit.blocks) == 28 and xl.sit.encoder_depth == 8 and at.num_heads == 16 and at.qkv.in_features == 1152 and xl.sit.x_embedder.proj.out_channels == 1152 and tuple(xl.sit.x_embedder.proj.kernel_size) == (2, 2)
assert xl.sit.y_embedder.dropout_prob == 0 and tuple(xl.null_cls_emb.shape) == (1, 768)
print(f"OK model: XL/2 depth 28, hidden 1152, heads 16, encoder_depth 8, {sum(p.numel() for p in xl.parameters()):,} SiT parameters, 2,367,360 new")

# ---- a 4-block model with the same code for the numerical tests
M.SIT_CONFIGS["XL"] = dict(hidden_size=192, depth=4, num_heads=4, encoder_depth=2); D = 192; torch.manual_seed(0)
reg = M.build_fast_reg_sit(REPA, "XL"); g = PriorGate(D); g.init_from(reg); p = UnifiedPrior(reg, g).eval(); c, y, s = torch.randn(4, 768), torch.arange(4), torch.rand(4)
assert torch.equal(g.prior_skip.weight, torch.eye(768)) and not g.prior_skip.bias.any() and not g.prior_out_head.weight.any() and not g.prior_out_head.bias.any() and not reg.null_cls_emb.any()
assert torch.equal(g.prior_in_proj.weight, reg.cls_projectors2.weight) and g.prior_in_proj.weight is not reg.cls_projectors2.weight and torch.equal(p(c, s, y), c)
x = torch.randn(4, D); assert (attn_one_token(reg.sit.blocks[0].attn, x) - reg.sit.blocks[0].attn(x[:, None])[:, 0]).abs().max() < 1e-5
print("OK gate: skip = I, output head = 0, null_cls_emb = 0, step 0 returns its input, one-token attention is exact")

for b in reg.sit.blocks: torch.nn.init.normal_(b.adaLN_modulation[1].weight, std=0.02)
for q in (g.prior_out_head.weight, reg.sit.final_layer.linear.weight, reg.sit.final_layer.adaLN_modulation[1].weight): torch.nn.init.normal_(q, std=0.02)

# ---- 2. the prior loss never reaches the DINO tail
vreg = M.FastAdaptiveDINOTail([torch.nn.Identity()], torch.nn.LayerNorm(768), embed_dim=768, sigma_0=0.1); h = torch.randn(8, 257, 768); u, _ = vreg(h); c0, _, _ = M.apply_reference_rms_constraint(u, torch.randn(8, 768) * 1.72)
assert c0.requires_grad; w = UnifiedWrapper(reg, g, 8, False).train(); none = torch.zeros(8, dtype=torch.bool); Y = torch.arange(8)
v, _, lp = w(torch.randn(8, 4, 32, 32), torch.rand(8), Y, c0, c0, none); tail = [q for n, q in vreg.named_parameters() if not n.startswith("log_sigma")]
gp = torch.autograd.grad(lp, tail, allow_unused=True, retain_graph=True); assert all(q is None or not q.any() for q in gp), "the prior loss reached DINO"
gi = torch.autograd.grad(v.pow(2).mean(), tail, allow_unused=True, retain_graph=True); assert any(q is not None and q.any() for q in gi), "the image loss must reach DINO"
lp.backward(); assert all(q.grad is not None for q in g.parameters()) and reg.sit.blocks[0].mlp.fc1.weight.grad.any()
print("OK detach: L_prior gives 0 gradient to vreg_tail, L_img does not; the gate and the shared blocks learn from L_prior")

# ---- 3. joint dropout drops the label and the CLS on the same rows
B = 20_000; m = torch.rand(B) < 0.10; null = torch.full((1, 768), 7.0); y1, c1 = joint_drop(torch.randint(0, 1000, (B,)), torch.randn(B, 768), null, m)
assert torch.equal(y1 == NULL, m) and torch.equal((c1 == 7).all(1), m) and 0.09 < float(m.float().mean()) < 0.11
seen = {}; h1 = reg.sit.y_embedder.register_forward_pre_hook(lambda _, a: seen.update(y=a[0])); h2 = reg.cls_projectors2.register_forward_pre_hook(lambda _, a: seen.update(c=a[0]))
reg.zero_grad(); mask = Y % 3 == 0; v, _, _ = w(torch.randn(8, 4, 32, 32), torch.rand(8), Y, torch.randn(8, 768), c0, mask); h1.remove(); h2.remove(); cc = seen["c"].reshape(8, -1, 768)[:, 0]
assert torch.equal(seen["y"] == NULL, mask) and torch.equal((cc == reg.null_cls_emb).all(1), mask), "the network saw other rows"
v[~mask].pow(2).sum().backward(retain_graph=True); assert reg.null_cls_emb.grad is None or not reg.null_cls_emb.grad.any()
v[mask].pow(2).sum().backward(); assert reg.null_cls_emb.grad.any()
print("OK joint dropout: y = 1000 and c = null_cls_emb on the same rows, 10%, after c_in is built; null_cls_emb gets its gradient from them")

# ---- 4. Joint-CFG: exact number of network evaluations, and the right null branch
reg.eval(); calls = []; orig = reg.forward
def spy(x, t, y, cls_token, **k): calls.append((len(x), y.clone(), cls_token.clone())); return orig(x, t, y, cls_token, **k)
reg.forward = spy; vel = make_guided_vel_fn(reg, torch.device("cpu"), compute_v_cls=False); X, E, y2, C0 = torch.randn(1, 4, 32, 32), torch.randn(1, 768), torch.tensor([3]), torch.randn(1, 768); kw = dict(alpha=float("inf"), guidance="joint_cfg", weight=1.5, c0_override=C0, cfg_tmin=0.05, cfg_tmax=0.75)
with torch.no_grad():
    for steps in (10, 50):
        calls.clear(); _, _, n = euler_guided_sample(vel, X, E, y2, steps, **kw); want = steps + sum(0.05 <= 1 - k / steps <= 0.75 + 1e-9 for k in range(steps)); assert n == want == sum(q[0] for q in calls), (n, want)
    ts = torch.linspace(1, 0.04, 250, dtype=torch.float64); calls.clear(); _, _, n = sde250_guided_async(vel, X, E, y2, 0, steps=250, **kw); guided = int(((ts >= 0.05) & (ts <= 0.75)).sum()); assert guided == 182 and n == 432 == sum(q[0] for q in calls), n
    two = [q for q in calls if q[0] == 2]; assert len(two) == 182 and all(int(q[1][1]) == NULL and torch.equal(q[2][1], reg.null_cls_emb[0].to(q[2].dtype)) and int(q[1][0]) == 3 for q in two)
    calls.clear(); _, _, n = euler_guided_sample(vel, X, E, y2, 10, alpha=float("inf"), guidance="cfg_y", weight=1.5, c0_override=C0); assert n == 20 and all(torch.equal(q[2][0], q[2][1]) and int(q[1][1]) == NULL for q in calls)
    calls.clear(); a, _, n = euler_guided_sample(vel, X, E, y2, 10, alpha=float("inf"), c0_override=C0); b, _, _ = euler_guided_sample(vel, X, E, y2, 10, **{**kw, "weight": 1.0}); assert n == 10 and (a - b).abs().max() < 1e-4
del reg.forward
print("OK Joint-CFG on t in [0.05, 0.75]: 432 evaluations for SDE-250 (182 guided steps); null branch = (1000, null_cls_emb); weight 1 = no guidance; cfg_y drops only y")

# ---- 5. prior samplers
y3 = torch.arange(6); f = lambda w, n: sample_cls(p, y3, w, n, True, torch.device("cpu"))
(a20, e20), (a10, e10), (_, e1) = f(1.6, 20), f(1.6, 10), f(1.0, 20); assert (e20, e10, e1) == (78, 38, 39) and a20.isfinite().all() and a10.isfinite().all() and tuple(a20.shape) == (6, 768) and not torch.equal(a20, a10)
assert torch.allclose(sample_cls(p, y3[:3], 1.6, 20, True, torch.device("cpu"))[0], a20[:3], atol=1e-4)
c0 = torch.randn(64, 768) * 1.72; r = lambda z: z.pow(2).mean(-1).sqrt(); q, _ = prior_forcing(p, c0, torch.arange(64), 0.05, 0.30, torch.Generator().manual_seed(0), False); assert (r(q) - r(c0)).abs().max() < 1e-4 and not q.requires_grad
print("OK prior: Heun-20 (78 evaluations with CFG) and Heun-10 (38); the first rows of a larger file are the smaller file; prior forcing keeps the RMS")

# ---- 6. schedules
R6 = lambda v: round(v, 6); A = lambda t: R6(lam_prior_at(t, 0.05, 1000, 0.20, 50_000, 5000)); P = lambda t: R6(pf_prob_at(t, 0.5, 50_000, 5000)); K = lambda t: R6(cls_noise_scale(t, 50_000, 5000))
assert A(0) == 5e-5 and A(999) == A(49_999) == A(50_000) == 0.05 and A(52_500) == 0.125 and A(55_000) == A(399_999) == 0.20
assert P(49_999) == P(50_000) == 0 and P(52_500) == 0.25 and P(55_000) == P(399_999) == 0.5 and K(49_999) == K(50_000) == 1 and K(52_500) == 0.5 and K(55_000) == K(399_999) == 0
assert lam_mult_for(0.05) == lam_mult_for(0.35) == lam_mult_for(1.20) == 1 and abs(lam_mult_for(1.4) - 0.25) < 1e-9 and abs(lam_mult_for(1.25) - 0.28) < 1e-9 and lam_mult_for(9) == 0.25 and lam_mult_for(0.001) == 4 and lam_mult_for(0.04) == 4
print("OK schedule: lambda 0 -> 0.05 -> 0.20, clean ramp and prior forcing over 50K-55K, lambda guard only outside [0.05, 1.20], clamped to [0.25, 4]")

# ---- 7. DINO checksum survives a checkpoint round trip and sees a one-bit change
sha = M.state_sha(vreg); f = Path(tempfile.mkdtemp()) / "c.pt"; torch.save({"vreg_tail": vreg.state_dict(), "lam_mult": 0.7310586}, f); ck = torch.load(f, weights_only=True)
with torch.no_grad(): tail[0].flatten()[0] += 1e-6
assert M.state_sha(vreg) != sha; vreg.load_state_dict(ck["vreg_tail"]); assert M.state_sha(vreg) == sha and ck["lam_mult"] == 0.7310586; f.unlink()

# ---- 8. no upload inside the training process
src = (HERE / "train_xl.py").read_text(); names = {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)}
assert not names & {"upload_file", "upload_folder", "create_commit", "HfApi", "push_to_hub"} and "huggingface_hub" not in src
main = src[src.index("def main()"):]; assert main.index("dist.destroy_process_group()") < main.index("[done]") and re.search(r"touch \"\$FIN\"", (HERE / "run_xl_400k.sh").read_text())
print("OK checkpoint: checksum and lam_mult are kept; the training process has no Hugging Face upload\nUNIT_OK")
