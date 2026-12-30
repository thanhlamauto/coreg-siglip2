#!/usr/bin/env python3
"""Pure unified prior of U4C-PF: SiT-B/2 itself predicts eps - z0 on the FOUR 192-d tokens with full self-attention, through a gate of 336,000 parameters."""
from __future__ import annotations
import json
import torch, torch.nn as nn, torch.nn.functional as F
from models_fast import D_TOK, K_TOK, param_checksum, quads, sincos_2x2


class PriorGate(nn.Module):
    """in_proj/in_norm start as a trainable copy of the token input projection; skip starts at I; out_head and mode_* start at 0."""
    def __init__(self, d: int = 768, tok_dim: int = D_TOK, num_tokens: int = K_TOK):
        super().__init__(); assert num_tokens == K_TOK
        self.prior_in_proj = nn.Linear(tok_dim, d); self.prior_in_norm = nn.LayerNorm(d, eps=1e-6)
        self.register_buffer("prior_pos_embed", sincos_2x2(d))
        self.prior_skip = nn.Linear(tok_dim, tok_dim); self.prior_out_head = nn.Linear(d, tok_dim)
        self.prior_mode_tok = nn.Parameter(torch.zeros(1, 1, d)); self.prior_mode_cond = nn.Parameter(torch.zeros(1, d))
        nn.init.eye_(self.prior_skip.weight)
        for p in (self.prior_skip.bias, self.prior_out_head.weight, self.prior_out_head.bias): nn.init.zeros_(p)

    @torch.no_grad()
    def init_from(self, reg) -> None:
        self.prior_in_proj.load_state_dict(reg.cls_projectors2.state_dict()); self.prior_in_norm.load_state_dict(reg.wg_norm.state_dict())


class UnifiedPrior(nn.Module):
    """(z_s, s, y) -> eps - z0. z is (B, 4, 192) or flat (B, 768), and the output has the same shape. One noise level s per image, shared by its 4 tokens."""
    def __init__(self, reg, gate: PriorGate, class_dropout_prob: float = 0.1):
        super().__init__(); self.reg, self.gate = reg, gate
        self.cls_dim, self.num_classes, self.class_dropout_prob = K_TOK * D_TOK, 1000, class_dropout_prob
        for b in reg.sit.blocks:
            for n in ("q_norm", "k_norm", "norm"): assert isinstance(getattr(b.attn, n, nn.Identity()), nn.Identity)

    def forward(self, c, s, y):
        if self.training and self.class_dropout_prob > 0: y = torch.where(torch.rand(y.shape, device=y.device) < self.class_dropout_prob, self.num_classes, y)
        S, g = self.reg.sit, self.gate; shape = c.shape; c = quads(c)
        with torch.autocast(c.device.type, enabled=False):   # bf16 is too coarse for the timestep embedding
            sc = F.silu(S.t_embedder(s.float()) + S.y_embedder.embedding_table(y) + g.prior_mode_cond)
            h = g.prior_in_norm(g.prior_in_proj(c.float())) + g.prior_mode_tok + g.prior_pos_embed
        for b in S.blocks:
            s1, c1, g1, s2, c2, g2 = b.adaLN_modulation[1](sc)[:, None, :].chunk(6, -1)
            h = h + g1 * b.attn(b.norm1(h) * (1 + c1) + s1)   # full self-attention between the 4 tokens
            h = h + g2 * b.mlp.fc2(b.mlp.act(b.mlp.fc1(b.norm2(h) * (1 + c2) + s2)))
        a, k = S.final_layer.adaLN_modulation[1](sc)[:, None, :].chunk(2, -1)
        return (g.prior_out_head(S.final_layer.norm_final(h) * (1 + k) + a) + g.prior_skip(c)).reshape(shape)


class UnifiedWrapper(nn.Module):
    """One DDP forward with both passes, so one backward reaches every trained parameter."""
    def __init__(self, reg, gate, k_times: int, amp: bool):
        super().__init__(); self.m, self.prior, self.k, self.amp = reg, UnifiedPrior(reg, gate), k_times, amp

    def forward(self, x, t, y, c, c0):
        """c0 is always detached: the prior loss never reaches DINO."""
        v_img, _, h_proj = self.m(x, t, y, c, return_proj=True, compute_v_cls=False)
        c0 = c0.detach().float().flatten(1).repeat(self.k, 1); s = torch.rand(len(c0), device=c0.device); e = torch.randn_like(c0)
        cs = (1 - s[:, None]) * c0 + s[:, None] * e
        with torch.autocast(c0.device.type, dtype=torch.bfloat16, enabled=self.amp): v = self.prior(cs, s, y.repeat(self.k))
        return v_img, h_proj, F.mse_loss(v.float(), e - c0)


def lam_prior_at(step: int, lam1: float, ramp1: int, lam2: float, freeze: int, ramp2: int) -> float:
    """0 -> lam1 over the first ramp1 steps, lam1 until the DINO freeze, then lam1 -> lam2 over ramp2 steps."""
    if step < freeze: return lam1 * min(1.0, (step + 1) / max(1, ramp1))
    return lam1 + (lam2 - lam1) * min(1.0, (step - freeze) / max(1, ramp2))


def pf_prob_at(step: int, p: float, freeze: int, ramp: int) -> float:
    return p * min(1.0, max(0.0, (step - freeze) / max(1, ramp)))


@torch.no_grad()
def prior_forcing(prior, c0, y, smin: float, smax: float, gen, amp: bool):
    """One-step z0 estimate of the EMA prior from a lightly noised z0 (one s per image); each of the 4 tokens is put back on the RMS of its real token."""
    shape = c0.shape; c0 = c0.flatten(1)
    s = smin + (smax - smin) * torch.rand((len(c0), 1), device=c0.device, generator=gen)
    cs = (1 - s) * c0 + s * torch.randn(c0.shape, device=c0.device, generator=gen)
    with torch.autocast(c0.device.type, dtype=torch.bfloat16, enabled=amp): v = prior(cs, s[:, 0], y)
    c, r = quads(cs - s * v.float()), quads(c0); rms = lambda z: z.pow(2).mean(-1, keepdim=True).sqrt()
    return (c * rms(r) / rms(c).clamp(min=1e-6)).reshape(shape), rms(c).mean()


def load_unified_prior(ckpt, repa_dir, dev):
    """EMA prior of a training checkpoint."""
    from models_fast import build_fast_reg_sit, infer_sit_size, strip_sd_keys
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False); sd = strip_sd_keys(ck["ema"])
    reg = build_fast_reg_sit(str(repa_dir), infer_sit_size(sd), seed=0); reg.load_state_dict(sd, strict=True)
    g = PriorGate(int(reg.sit.x_embedder.proj.out_channels)); g.load_state_dict(strip_sd_keys(ck["ema_prior"]), strict=True)
    return UnifiedPrior(reg, g).to(dev).eval().requires_grad_(False)


def grad_alignment(reg, prior, x0, eps, y, c0, eps_c, cls_scale: float, dev, bs: int = 128, n: int = 512, reduce=None) -> dict:
    """cos(dL_img, dL_prior) over the 12 blocks, on fixed validation data (no label dropout)."""
    was = reg.training; prior.eval(); ps = [p for b in reg.sit.blocks for p in b.parameters()]
    nb = [len(list(b.parameters())) for b in reg.sit.blocks]; gi = [torch.zeros_like(p) for p in ps]; gp = [torch.zeros_like(p) for p in ps]
    t_all = (torch.arange(n) * 0.6180339887 + 0.5) % 1.0; amp = dev.type == "cuda"
    for i in range(0, n, bs):
        j = slice(i, i + bs); a, e, c, ec = (v[j].to(dev).float() for v in (x0, eps, c0, eps_c)); yy = y[j].to(dev).long(); t = t_all[j].to(dev).float()
        ti = t.view(-1, 1, 1, 1); tc = (cls_scale * t).view(-1, 1)
        with torch.enable_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp): v, _, _ = reg((1 - ti) * a + ti * e, t, yy, (1 - tc) * c + tc * ec, return_proj=False, compute_v_cls=False)
            for G, g in zip(gi, torch.autograd.grad(F.mse_loss(v.float(), e - a), ps)): G.add_(g)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp): w = prior((1 - t[:, None]) * c + t[:, None] * ec, t, yy)
            for G, g in zip(gp, torch.autograd.grad(F.mse_loss(w.float(), ec - c), ps)): G.add_(g)
    if reduce is not None:   # sum the gradients over the GPUs, so every rank gets the same ratio
        for G in gi + gp: reduce(G)
    dot = [float((a * b).sum()) for a, b in zip(gi, gp)]; ni = [float(a.pow(2).sum()) for a in gi]; np_ = [float(b.pow(2).sum()) for b in gp]
    cos = lambda s: sum(dot[s]) / max((sum(ni[s]) * sum(np_[s])) ** 0.5, 1e-30); o, pb = 0, []
    for k in nb: pb.append(round(cos(slice(o, o + k)), 4)); o += k
    if was: prior.train()
    return {"grad_cos": round(cos(slice(None)), 5), "grad_cos_block": pb, "grad_norm_ratio_prior_over_img": round((sum(np_) / max(sum(ni), 1e-30)) ** 0.5, 4)}


def drift(run_dir, st, c0, y):
    """How far the CLS of the same 2048 validation images moved since the previous reading, per 2500 steps. Class structure and within-class detail use centred features."""
    d = run_dir / "c0val"; d.mkdir(exist_ok=True); old = sorted(p for p in d.glob("*.pt") if int(p.stem) < st); c = c0.float().cpu(); torch.save(c, d / f"{st:07d}.pt")
    if not old: return {}
    p = torch.load(old[-1], weights_only=True); gap = st - int(old[-1].stem); a, b = c - c.mean(0), p - p.mean(0)
    cka = float((a.T @ b).norm() ** 2 / ((a.T @ a).norm() * (b.T @ b).norm())); return {"drift_2500": round((1 - float(F.cosine_similarity(a, b).mean())) * 2500 / gap, 5), "cka_prev": round(cka, 5), "drift_gap": gap}


def token_stats(z) -> dict:
    """Effective rank of the whole vector and of single tokens, and the mean cosine between different tokens of the same image (1 = no spatial information left)."""
    from models_fast import matrix_effective_rank
    q = F.normalize(quads(z).float(), dim=-1); G = q @ q.transpose(1, 2); off = ~torch.eye(K_TOK, dtype=torch.bool, device=G.device)
    return {"z_erank_flat": round(matrix_effective_rank(z.flatten(1)), 2), "z_erank_quad": round(matrix_effective_rank(z.reshape(-1, D_TOK)), 2), "inter_quad_cos": round(float(G[:, off].mean()), 5)}


def freeze_tail(tail, opt, path, step: int, write: bool) -> float:
    """No gradient, lr 0, and a checksum that every restart must reproduce. AdamW skips parameters without a gradient."""
    tail.eval()
    for p in tail.parameters(): p.requires_grad = False; p.grad = None
    opt.param_groups[1]["lr"] = 0.0; cs = param_checksum(tail.parameters())
    if write and not path.exists(): path.write_text(json.dumps({"step": step, "checksum": cs}))
    elif write:
        old = json.loads(path.read_text()); assert old["checksum"] == cs, f"frozen DINO differs from step {old['step']}: {old['checksum']} vs {cs}"
    return cs
