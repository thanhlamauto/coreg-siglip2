"""CPU unit tests of U4C-PF: PCA, 2x2 mapping, 4-token prior, prior-forcing, samplers, checkpoint and DINO freeze (about a minute, no downloads except the REPA repo)."""
import os, sys, tempfile
from pathlib import Path
import torch, torch.nn.functional as F
import timm
from models_fast import FastAdaptiveDINOTail, Proj2x2, build_fast_reg_sit, make_z, pool_2x2, up_16x16
from p211_samplers import euler_guided_sample, make_guided_vel_fn, sde250_guided_async
from unified import PriorGate, UnifiedPrior, UnifiedWrapper, freeze_tail, lam_prior_at, load_unified_prior, pf_prob_at, prior_forcing, token_stats

torch.manual_seed(0); REPA = os.environ["REPA_DIR"]; rms = lambda z: z.pow(2).mean(-1).sqrt(); cpu = torch.device("cpu")
# 1. PCA: orthogonal, one global scale, no whitening
base = torch.randn(600, 768) @ torch.diag(torch.linspace(3, 0.05, 768)) + 0.4; h2 = torch.stack([base + 0.5 * torch.randn(600, 768) for _ in range(4)], 1); hc = 1.72 * torch.randn(600, 768)
pca = Proj2x2.fit(hc, h2); W = pca.pca_proj; assert (W.T @ W - torch.eye(192)).abs().max() < 1e-5
z = pca(h2); assert z.shape == (600, 4, 192) and abs(rms(z).mean() / rms(hc).mean() - 1) < 1e-3, "pca_scale misses the target RMS"
assert torch.allclose(z.double(), ((h2.double() - pca.pca_mean) @ W.double()) / pca.pca_scale, atol=1e-5) and 0 < pca.pca_var_explained < 1 and not list(pca.parameters())
v = z.reshape(-1, 192).var(0); assert v[0] > 1.5 * v[-1], "the components look whitened"
print(f"OK pca: |W'W - I| < 1e-5, RMS on target, variance kept {float(pca.pca_var_explained):.3f}, not whitened")

# 2. 2x2 pooling and the 2x2 -> 16x16 broadcast, quarter by quarter in the order TL, TR, BL, BR
g = torch.arange(256.).reshape(16, 16); blk = [g[r:r + 8, c:c + 8] for r in (0, 8) for c in (0, 8)]
assert torch.allclose(pool_2x2(g.reshape(1, 256, 1))[0, :, 0], torch.stack([b.mean() for b in blk]))
assert torch.allclose(pool_2x2(h := torch.randn(2, 256, 5)), F.avg_pool2d(h.transpose(1, 2).reshape(2, 5, 16, 16), 8).flatten(2).transpose(1, 2), atol=1e-6)
m = up_16x16(torch.arange(4.).reshape(1, 4, 1)).reshape(16, 16); assert all((m[r:r + 8, c:c + 8] == 2 * (r // 8) + c // 8).all() for r in (0, 8) for c in (0, 8))
reg = build_fast_reg_sit(REPA, "B", seed=0); assert not reg.spatial_proj.weight.any() and not reg.spatial_proj.bias.any() and reg.cls_projectors2.weight.shape == (768, 192)
from importlib import import_module
import numpy as np
S = sys.modules["repa_sit"]; assert np.allclose(S.get_2d_sincos_pos_embed(768, 2), reg.sem_pos_embed[0].numpy(), atol=1e-6)
torch.nn.init.normal_(reg.spatial_proj.weight, std=0.02); x = torch.randn(1, 4, 32, 32); a = torch.randn(1, 4, 192); b = a.clone(); b[0, 1] += 1   # only TR
d = (reg._embed_tokens(x, a) - reg._embed_tokens(x, b)).abs().sum(-1)[0]; assert d.shape == (260,) and d[1] > 0 and not d[[0, 2, 3]].any()
q = d[4:].reshape(16, 16); assert (q[:8, 8:] > 0).all() and not q[8:].any() and not q[:8, :8].any(), "spatial_proj is not aligned with the image quarters"
up = a.reshape(1, 2, 2, 192).repeat_interleave(8, 1).repeat_interleave(8, 2).reshape(1, 256, 192); assert torch.allclose(up_16x16(reg.spatial_proj(a)), reg.spatial_proj(up), atol=1e-5)
torch.nn.init.zeros_(reg.spatial_proj.weight); print("OK spatial: TL, TR, BL, BR map to image rows/columns 0..7 and 8..15; position embedding = REPA formula on a 2x2 grid")

# 3. Gate initialisation and full self-attention between the tokens
gate = PriorGate(); gate.init_from(reg); assert sum(p.numel() for p in gate.parameters()) == 336_000
assert torch.equal(gate.prior_skip.weight, torch.eye(192)) and not gate.prior_skip.bias.any() and not gate.prior_out_head.weight.any() and torch.equal(gate.prior_in_proj.weight, reg.cls_projectors2.weight) and gate.prior_in_proj.weight is not reg.cls_projectors2.weight and torch.equal(gate.prior_pos_embed, reg.sem_pos_embed)
p = UnifiedPrior(reg, gate).eval(); z0 = 1.72 * torch.randn(4, 4, 192); y = torch.arange(4); s = torch.rand(4); assert torch.equal(p(z0, s, y), z0), "at step 0 the prior must return its input"
for blk_ in reg.sit.blocks: torch.nn.init.normal_(blk_.adaLN_modulation[1].weight, std=0.05)
torch.nn.init.normal_(reg.sit.final_layer.adaLN_modulation[1].weight, std=0.02); torch.nn.init.normal_(reg.sit.final_layer.linear.weight, std=0.02); torch.nn.init.normal_(gate.prior_out_head.weight, std=0.02); torch.nn.init.normal_(reg.spatial_proj.weight, std=0.02)
with torch.no_grad():
    z1 = z0.clone(); z1[:, 0] += 1; d = (p(z1, s, y) - p(z0, s, y)).abs().amax((0, 2)); assert (d > 1e-4).all(), f"tokens do not see each other: {d}"
    assert torch.equal(p(z0.flatten(1), s, y).reshape(4, 4, 192), p(z0, s, y)); r = p(z0[:, [1, 0, 2, 3]], s, y)[:, [1, 0, 2, 3]]; assert (r - p(z0, s, y)).abs().max() > 1e-4, "the prior ignores the token position"
    h = torch.randn(2, 4, 768); at, b0 = reg.sit.blocks[0], torch.randn(2, 768); sc = F.silu(b0); s1, c1, g1, s2, c2, g2 = at.adaLN_modulation[1](sc)[:, None].chunk(6, -1); k = h + g1 * at.attn(at.norm1(h) * (1 + c1) + s1); k = k + g2 * at.mlp.fc2(at.mlp.act(at.mlp.fc1(at.norm2(k) * (1 + c2) + s2))); assert torch.allclose(k, at(h, b0), atol=1e-5), "the prior pass differs from the SiT block"
print("OK prior: 336,000 gate parameters, identity at step 0, changing token 0 changes tokens 1, 2, 3; same block as the image pass")

# 4. No gradient from the prior loss to DINO; the image loss does reach it
vit = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224); tail = FastAdaptiveDINOTail(list(vit.blocks[8:]), vit.norm); del vit
for n, q in tail.named_parameters(): q.requires_grad = not n.startswith("log_sigma_head")
h7 = torch.randn(4, 257, 768); u, _ = tail(h7); assert u.shape == (4, 4, 768); ref = pool_2x2(torch.randn(4, 256, 768)); zt, rt, _, _ = make_z(pca, u, ref)
assert zt.shape == (4, 768) and torch.allclose(rms(zt.reshape(4, 4, 192)), rms(pca(ref)), rtol=1e-4), "RMS must match the reference token by token"
w = UnifiedWrapper(reg, gate, 4, False).train(); xx = torch.randn(4, 4, 32, 32); vi, hp, lp = w(xx, s, y, zt, zt); assert vi.shape == xx.shape and hp.shape == (4, 256, 768)
P = [q for q in tail.parameters() if q.requires_grad]; assert all(t is None for t in torch.autograd.grad(lp, P, retain_graph=True, allow_unused=True)), "the prior loss reached DINO"
G = torch.autograd.grad(vi.square().mean(), P, retain_graph=True, allow_unused=True); assert all(t is not None for t in G) and sum(float(t.abs().sum()) for t in G) > 0
lp.backward(); assert all(q.grad is not None for q in gate.parameters()) and reg.sit.blocks[0].attn.qkv.weight.grad.abs().sum() > 0
print("OK detach: the prior loss gives 0 gradient to vreg_tail, the image loss reaches all of it")

# 5. Schedules and prior-forcing
L = lambda t: round(lam_prior_at(t, 0.05, 1000, 0.20, 50_000, 5000), 6); Q = lambda t: round(pf_prob_at(t, 0.5, 50_000, 5000), 6)
assert L(0) == 5e-5 and L(999) == L(5000) == L(50_000) == 0.05 and L(52_500) == 0.125 and L(55_000) == L(99_999) == 0.20 and Q(50_000) == 0 and Q(52_500) == 0.25 and Q(55_000) == Q(99_999) == 0.5
p.eval(); z0 = torch.randn(16, 4, 192) * torch.tensor([1., 2., .5, 1.7])[:, None]; c, _ = prior_forcing(p, z0, torch.arange(16), 0.05, 0.30, torch.Generator().manual_seed(0), False); assert c.shape == z0.shape and (rms(c) - rms(z0)).abs().max() < 1e-4 and not c.requires_grad and not torch.equal(c, z0)
same = z0[:, :1].expand(-1, 4, -1); assert abs(token_stats(same.flatten(1))["inter_quad_cos"] - 1) < 1e-4 and abs(token_stats(torch.randn(500, 768))["inter_quad_cos"]) < 0.02
print("OK schedule and prior-forcing: RMS restored for each token")

# 6. Checkpoint, prior sampler, image samplers
reg.eval(); T = Path(tempfile.mkdtemp()); ck = {"ema": reg.state_dict(), "ema_prior": gate.state_dict(), "vreg_tail": tail.state_dict(), "pca_2x2_192": pca.state_dict(), "steps": 60}; torch.save(ck, T / "c.pt")
P2 = Proj2x2(torch.load(T / "c.pt", weights_only=True)["pca_2x2_192"]); assert all(torch.equal(a_, b_) for a_, b_ in zip(P2.buffers(), pca.buffers())) and torch.equal(P2(ref), pca(ref))
m2 = load_unified_prior(T / "c.pt", REPA, cpu); assert torch.equal(m2(z0[:4], s, y), p(z0[:4], s, y)) and m2.cls_dim == 768
os.environ.setdefault("EVAL_DIR", "."); src = (Path(__file__).parent / "prior_eval.py").read_text(); ns = {"torch": torch, "P": import_module("online_prior"), "dev": cpu}; exec(src[src.index("@torch.no_grad()\ndef sample"):src.index('if mode == "sample"')], ns)
A = ns["sample"](m2, torch.arange(3), 1.75, 20, True); B = ns["sample"](m2, torch.arange(2), 1.75, 20, True); assert A.shape == (3, 768) and torch.isfinite(A).all() and torch.allclose(A[:2], B, atol=1e-4)
from eval_unified import _load_sit_from_ckpt
net, arch, st = _load_sit_from_ckpt(T / "c.pt", REPA, cpu); assert (arch, st) == ("B", 60); f = make_guided_vel_fn(net, cpu, compute_v_cls=False); x = torch.randn(2, 4, 32, 32)
e, c0, n = euler_guided_sample(f, x, torch.randn(2, 768), y[:2], 2, float("inf"), c0_override=A[:2]); assert n == 2 and torch.isfinite(e).all() and torch.allclose(c0.float(), A[:2])
q, _, n = sde250_guided_async(f, x, torch.randn(2, 768), y[:2], 1, float("inf"), 6, c0_override=A[:2]); assert n == 6 and torch.isfinite(q).all() and not torch.allclose(q, e)
print("OK checkpoint and samplers: PCA and prior restored bit for bit; prior Heun-20 with guidance, Euler and SDE run")

# 7. DINO freeze
opt = torch.optim.AdamW([{"params": list(reg.parameters())}, {"params": P, "lr": 2e-5}], lr=1e-4)
tail(h7)[0].square().mean().backward(); old = P[0].detach().clone(); opt.step(); assert not torch.equal(old, P[0])   # it moves, and AdamW has momentum for it
F_ = T / "dino_freeze_checksum.json"; cs = freeze_tail(tail, opt, F_, 50_000, True); snap = [q.detach().clone() for q in tail.parameters()]
for _ in range(3): opt.step()
assert opt.param_groups[1]["lr"] == 0 and all(torch.equal(a_, b_) for a_, b_ in zip(snap, tail.parameters())) and freeze_tail(tail, opt, F_, 60_000, True) == cs and '"step": 50000' in F_.read_text()
with torch.no_grad(): tail.mu_delta.bias[0] += 1e-3
try: freeze_tail(tail, opt, F_, 65_000, True); raise SystemExit("a changed DINO was not noticed")
except AssertionError: pass
print("OK freeze: no gradient, no movement despite AdamW momentum, a changed weight is caught\nUNIT_OK")
