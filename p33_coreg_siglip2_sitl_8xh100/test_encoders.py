#!/usr/bin/env python3
"""Encoder checks before training: token scale, the fixed SigLIP2 constant, pooling-attention formulas, and that every adaptive tail starts
exactly at its frozen encoder and receives gradient in all trained parts."""
import argparse
from pathlib import Path

import torch

import p31_common as pc
from encoders import MATCH_SCALE, SPECS, cls_attention, load_encoder, pool_attention, preprocess
from train_reg_vreg import DINOFrozenTail, VariationalDINOTail

ap = argparse.ArgumentParser()
ap.add_argument("--eval-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=2048)
a = ap.parse_args()
res = {"match_scale": MATCH_SCALE["siglip2"]}
for name in ("dinov2", "siglip2"):
    size = SPECS[name]["size"]
    u8 = torch.load(Path(a.eval_dir) / f"val_2048_rgb{size}_u8.pt", map_location="cpu", weights_only=True)[:a.n]
    m, mean, std = load_encoder(name, "cuda")
    tok = []
    with torch.no_grad():
        for b in u8.split(64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = m.forward_features(preprocess(b.cuda(), mean, std, size))
                tok.append((h[:, 0] if name == "dinov2" else m.attn_pool(h)).float().cpu())
        tok = torch.cat(tok)
        res[name] = {"rms": float(tok.square().mean().sqrt()), "centered_rms": float((tok - tok.mean(0)).square().mean().sqrt()), "patch_rms": float(h[:, SPECS[name]["prefix"]:].float().square().mean().sqrt())}
        x = preprocess(u8[:8].cuda(), mean, std, size)
        if name == "siglip2":  # rebuild the MAP head's output from the attention weights we report
            h, p = m.forward_features(x), m.attn_pool
            att = pool_attention(p, h)
            v = p.kv(h).reshape(8, h.shape[1], 2, p.num_heads, -1).permute(2, 0, 3, 1, 4)[1]
            y = p.proj((att[:, :, None] @ v).transpose(1, 2).reshape(8, 1, -1))
            err = float(((y + p.mlp(p.norm(y)))[:, 0] - p(h)).norm() / p(h).norm())
        else:  # the same for the CLS row of block 11
            cap = {}
            blk = m.blocks[11]
            hk = [blk.register_forward_pre_hook(lambda _m, i: cap.__setitem__("h", i[0])), blk.attn.register_forward_hook(lambda _m, i, o: cap.__setitem__("o", o))]
            m.forward_features(x)
            [q.remove() for q in hk]
            at = blk.attn
            z = blk.norm1(cap["h"])
            q, k, v = at.qkv(z).reshape(8, z.shape[1], 3, at.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
            full = ((at.q_norm(q)[:, :, :1] @ at.k_norm(k).transpose(-2, -1)) / q.shape[-1] ** 0.5).softmax(-1)
            err = float((at.proj((full @ v).transpose(1, 2).reshape(8, 1, -1))[:, 0] - cap["o"][:, 0]).norm() / cap["o"][:, 0].norm())
            att = cls_attention(blk, cap["h"])
            err = max(err, float((att - full[:, :, 0, 1:] / full[:, :, 0, 1:].sum(-1, keepdim=True)).abs().max()))
        assert att.shape[-1] == 256 and abs(float(att.sum(-1).mean()) - 1) < 1e-4 and err < 1e-3, f"{name}: attention check failed, err={err}"
        res[name]["attention_rebuild_err"] = err
    # adaptive tail at initialisation = frozen tail; gradient reaches every trained part
    scale = MATCH_SCALE[name]
    pool = getattr(m, "attn_pool", None) if name == "siglip2" else None
    import copy
    parts = lambda: ([copy.deepcopy(b) for b in m.blocks[8:]], copy.deepcopy(m.norm))  # noqa: E731
    fr = DINOFrozenTail(*parts(), attn_pool=copy.deepcopy(pool), sem_scale=scale).cuda().eval()
    ad = VariationalDINOTail(*parts(), 768, 0.1, attn_pool=copy.deepcopy(pool), sem_scale=scale).cuda().eval()
    ad.requires_grad_(True)
    with torch.no_grad():
        h7 = m.patch_embed(x)
        h7 = m._pos_embed(h7)
        h7 = m.norm_pre(h7)
        for b in m.blocks[:8]:
            h7 = b(h7)
        t0 = fr(h7)[0]
    mu = ad(h7)[0]
    e0 = float((mu - t0).norm() / t0.norm())
    mu.square().mean().backward()
    dead = [n for n, p in ad.named_parameters() if p.grad is None or not float(p.grad.abs().sum()) > 0]
    dead = [n for n in dead if not n.startswith("log_sigma") and "sigma" not in n]
    assert e0 < 1e-5, f"{name}: adaptive tail does not start at the frozen encoder ({e0})"
    assert not dead, f"{name}: no gradient in {dead}"
    res[name].update(adaptive_vs_frozen_init_err=e0, trained_parameters=sum(p.numel() for p in ad.parameters()))
    print(name, res[name], flush=True)
    del m, fr, ad
res["match_scale_measured"] = res["dinov2"]["rms"] / res["siglip2"]["rms"]
pc.write_json(Path(a.out), res)
print(f"SigLIP2 constant: code {MATCH_SCALE['siglip2']}, measured {res['match_scale_measured']:.4f}", flush=True)
assert MATCH_SCALE["siglip2"] is not None and abs(res["match_scale_measured"] / MATCH_SCALE["siglip2"] - 1) < 0.02, "fixed SigLIP2 constant does not match the measured RMS ratio"
print("[encoders OK]")
