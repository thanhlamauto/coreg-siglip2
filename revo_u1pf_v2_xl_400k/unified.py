#!/usr/bin/env python3
"""Pure unified prior: SiT-XL/2 itself predicts eps_c - c0 on ONE token, through 2,366,592 extra gate parameters.

With N=1 the attention softmax is 1, so attention reduces to V -> proj and Q, K are never computed.
"""
from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F

NULL = 1000


class PriorGate(nn.Module):
    """in_proj/in_norm start as a trainable copy of the CLS input projection; skip starts at I; out_head and mode_* start at 0."""
    def __init__(self, d: int = 1152, cls_dim: int = 768):
        super().__init__()
        self.prior_in_proj = nn.Linear(cls_dim, d); self.prior_in_norm = nn.LayerNorm(d, eps=1e-6)
        self.prior_skip = nn.Linear(cls_dim, cls_dim); self.prior_out_head = nn.Linear(d, cls_dim)
        self.prior_mode_tok = nn.Parameter(torch.zeros(1, d)); self.prior_mode_cond = nn.Parameter(torch.zeros(1, d))
        nn.init.eye_(self.prior_skip.weight)
        for p in (self.prior_skip.bias, self.prior_out_head.weight, self.prior_out_head.bias): nn.init.zeros_(p)

    @torch.no_grad()
    def init_from(self, reg) -> None:
        self.prior_in_proj.load_state_dict(reg.cls_projectors2.state_dict()); self.prior_in_norm.load_state_dict(reg.wg_norm.state_dict())


def attn_one_token(at, x):
    d = at.qkv.in_features
    return at.proj(F.linear(x, at.qkv.weight[2 * d:3 * d], at.qkv.bias[2 * d:3 * d]))


class UnifiedPrior(nn.Module):
    """(c_s, s, y) -> eps - c0. Label dropout only in train mode."""
    def __init__(self, reg, gate: PriorGate, class_dropout_prob: float = 0.1):
        super().__init__(); self.reg, self.gate = reg, gate
        self.cls_dim, self.num_classes, self.class_dropout_prob = reg.cls_token_dim, NULL, class_dropout_prob
        for b in reg.sit.blocks:
            for n in ("q_norm", "k_norm", "norm"): assert isinstance(getattr(b.attn, n, nn.Identity()), nn.Identity)

    def forward(self, c, s, y):
        if self.training and self.class_dropout_prob > 0: y = torch.where(torch.rand(y.shape, device=y.device) < self.class_dropout_prob, self.num_classes, y)
        S, g = self.reg.sit, self.gate
        with torch.autocast(c.device.type, enabled=False):   # bf16 is too coarse for the timestep embedding
            sc = F.silu(S.t_embedder(s.float()) + S.y_embedder.embedding_table(y) + g.prior_mode_cond)
            h = g.prior_in_norm(g.prior_in_proj(c.float())) + g.prior_mode_tok
        for b in S.blocks:
            s1, c1, g1, s2, c2, g2 = b.adaLN_modulation[1](sc).chunk(6, -1)
            h = h + g1 * attn_one_token(b.attn, b.norm1(h) * (1 + c1) + s1)
            h = h + g2 * b.mlp.fc2(b.mlp.act(b.mlp.fc1(b.norm2(h) * (1 + c2) + s2)))
        a, k = S.final_layer.adaLN_modulation[1](sc).chunk(2, -1)
        return g.prior_out_head(S.final_layer.norm_final(h) * (1 + k) + a) + g.prior_skip(c)


def joint_drop(y, c, null_cls_emb, mask):
    """Rows of `mask` lose the label and the CLS together."""
    return torch.where(mask, NULL, y), torch.where(mask[:, None], null_cls_emb.expand(len(y), -1).to(c.dtype), c)


class UnifiedWrapper(nn.Module):
    """One DDP forward with both passes, so one backward reaches every trained parameter."""
    def __init__(self, reg, gate, k_times: int, amp: bool, prior_drop_y: float = 0.1):
        super().__init__(); self.m, self.prior, self.k, self.amp = reg, UnifiedPrior(reg, gate, prior_drop_y), k_times, amp

    def forward(self, x, t, y, c, c0, drop_mask):
        """Pass 1 sees (y, c) after the joint dropout. Pass 2 keeps the true y. c0 is always detached: the prior loss never reaches DINO."""
        y1, c1 = joint_drop(y, c, self.m.null_cls_emb, drop_mask)
        v_img, _, h_proj = self.m(x, t, y1, c1, return_proj=True, compute_v_cls=False)
        c0 = c0.detach().float().repeat(self.k, 1); s = torch.rand(len(c0), device=c0.device); e = torch.randn_like(c0)
        cs = (1 - s[:, None]) * c0 + s[:, None] * e
        with torch.autocast(c0.device.type, dtype=torch.bfloat16, enabled=self.amp): v = self.prior(cs, s, y.repeat(self.k))
        return v_img, h_proj, F.mse_loss(v.float(), e - c0)


def lam_prior_at(step: int, lam1: float, ramp1: int, lam2: float, freeze: int, ramp2: int) -> float:
    """0 -> lam1 over the first ramp1 steps, lam1 until the DINO freeze, then lam1 -> lam2 over ramp2 steps. The caller multiplies by lam_mult."""
    if step < freeze: return lam1 * min(1.0, (step + 1) / max(1, ramp1))
    return lam1 + (lam2 - lam1) * min(1.0, (step - freeze) / max(1, ramp2))


def lam_mult_for(ratio: float, lo: float = 0.05, hi: float = 1.20, target: float = 0.35, cmin: float = 0.25, cmax: float = 4.0) -> float:
    """1 inside [lo, hi]; outside, the factor that brings the gradient ratio to `target`, clamped to [cmin, cmax]."""
    return 1.0 if lo <= ratio <= hi else min(cmax, max(cmin, target / max(ratio, 1e-12)))


def pf_prob_at(step: int, p: float, freeze: int, ramp: int) -> float:
    return p * min(1.0, max(0.0, (step - freeze) / max(1, ramp)))


def cls_noise_scale(step: int, freeze: int, ramp: int) -> float:
    """t_c = scale * t_x: 1 before the DINO freeze, then linear 1 -> 0 over `ramp` steps, then exactly 0."""
    return 1.0 if step < freeze else max(0.0, 1.0 - (step - freeze) / max(1, ramp))


@torch.no_grad()
def prior_forcing(prior, c0, y, smin: float, smax: float, gen, amp: bool):
    """One-step c0 estimate of the EMA prior from a lightly noised c0, put back on the RMS of the real c0."""
    s = smin + (smax - smin) * torch.rand((len(c0), 1), device=c0.device, generator=gen)
    cs = (1 - s) * c0 + s * torch.randn(c0.shape, device=c0.device, generator=gen)
    with torch.autocast(c0.device.type, dtype=torch.bfloat16, enabled=amp): v = prior(cs, s[:, 0], y)
    c = cs - s * v.float(); rms = lambda z: z.pow(2).mean(-1, keepdim=True).sqrt()
    return c * rms(c0) / rms(c).clamp(min=1e-6), rms(c).mean()


GEN_SEED = 3_234_567


@torch.no_grad()
def sample_cls(prior, y, w: float, steps: int, heun: bool, dev, seed: int = GEN_SEED, bs: int = 2048):
    """Prior sampling c_1 -> c_0 in float64, full range. Returns (CLS on the CPU, prior evaluations per sample; CFG counts twice).
    The noise of sample k depends only on k, so the first 10K rows of a 50K file are the 10K file."""
    out, T, calls = [], torch.linspace(1, 0, steps + 1, dtype=torch.float64).tolist(), 0
    for i in range(0, len(y), bs):
        yy = y[i:i + bs].to(dev); null = torch.full_like(yy, NULL); calls = 0
        c = torch.stack([torch.randn(prior.cls_dim, generator=torch.Generator().manual_seed(seed + k)) for k in range(i, i + len(yy))]).to(dev, torch.float64 if dev.type != "mps" else torch.float32)
        def V(c, a):
            nonlocal calls
            t = torch.full((len(yy),), a, device=dev, dtype=torch.float32); v = prior(c.float(), t, yy).to(c.dtype); calls += 1
            if w != 1: u = prior(c.float(), t, null).to(c.dtype); v = u + w * (v - u); calls += 1
            return v
        for k, (a, b) in enumerate(zip(T, T[1:])):
            v = V(c, a)
            if heun and k < steps - 1: v = (v + V(c + (b - a) * v, b)) / 2   # the last step is Euler
            c = c + (b - a) * v
        out.append(c.float().cpu())
    return torch.cat(out), calls


def load_unified_prior(ckpt, repa_dir, dev):
    """EMA prior of a training checkpoint."""
    from models_fast import build_fast_reg_sit, infer_sit_size, strip_sd_keys
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False, mmap=True); sd = strip_sd_keys(ck["ema"])
    reg = build_fast_reg_sit(str(repa_dir), infer_sit_size(sd), seed=0); reg.load_state_dict(sd, strict=True)
    g = PriorGate(int(reg.sit.x_embedder.proj.out_channels)); g.load_state_dict(strip_sd_keys(ck["ema_prior"]), strict=True)
    return UnifiedPrior(reg, g).to(dev).eval().requires_grad_(False)


def grad_alignment(reg, prior, x0, eps, y, c0, eps_c, cls_scale: float, dev, bs: int = 64, reduce=None) -> dict:
    """Norm ratio and cosine of dL_prior and dL_img over the shared blocks, on fixed validation data (no dropout). Before lambda."""
    was = prior.training; prior.eval(); ps = [p for b in reg.sit.blocks for p in b.parameters()]
    gi = [torch.zeros_like(p) for p in ps]; gp = [torch.zeros_like(p) for p in ps]; n = len(x0)
    t_all = (torch.arange(n) * 0.6180339887 + 0.5) % 1.0; amp = dev.type == "cuda"
    for i in range(0, n, bs):
        j = slice(i, i + bs); a, e, c, ec = (v[j].to(dev).float() for v in (x0, eps, c0, eps_c)); yy = y[j].to(dev).long(); t = t_all[j].to(dev).float()
        ti = t.view(-1, 1, 1, 1); tc = (cls_scale * t).view(-1, 1)
        with torch.enable_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp): v, _, _ = reg((1 - ti) * a + ti * e, t, yy, (1 - tc) * c + tc * ec, return_proj=False, compute_v_cls=False)
            for G, g in zip(gi, torch.autograd.grad(F.mse_loss(v.float(), e - a), ps)): G.add_(g)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp): w = prior((1 - t[:, None]) * c + t[:, None] * ec, t, yy)
            for G, g in zip(gp, torch.autograd.grad(F.mse_loss(w.float(), ec - c), ps)): G.add_(g)
    if reduce is not None:   # sum over the GPUs, so every rank gets the same ratio
        for G in gi + gp: reduce(G)
    dot = sum(float((a * b).sum()) for a, b in zip(gi, gp)); ni = sum(float(a.pow(2).sum()) for a in gi); np_ = sum(float(b.pow(2).sum()) for b in gp)
    if was: prior.train()
    return {"grad_cos": round(dot / max((ni * np_) ** 0.5, 1e-30), 5), "grad_ratio_raw": (np_ / max(ni, 1e-30)) ** 0.5}
