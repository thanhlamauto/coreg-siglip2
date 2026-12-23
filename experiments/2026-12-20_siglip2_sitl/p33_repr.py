#!/usr/bin/env python3
"""P3.3: how does co-evolution change a semantic encoder, and does SigLIP2 change the way DINOv2 does?

  p33_repr.py one   --checkpoint CK --step S --label S1 ...      one encoder, adaptive vs its own frozen version
  p33_repr.py cross --encoders S1=CK1 S2=CK2 DINO=CK3 ...        all encoders against each other on the same images

`one` reports
  layers     for block 8..11 and the final token: CKA and cosine to the frozen model, rank, within-class variance share, and nested-CV
             ridge probes (colour, texture, layout; plain and within-class) plus the 10-way class probe, for frozen and adaptive features
  attention  where the pooling looks: the MAP head's latent query (SigLIP2) or the last block's CLS query (DINOv2). Entropy, effective number
             of patches, mass on the foreground, on the centre and on high-contrast patches, divergence from the frozen attention, 8x8 maps
  swap       the token rebuilt from (adaptive patches, frozen pooling) and (frozen patches, adaptive pooling), SigLIP2 only:
             is the change in the content of the patches or in how the MAP head selects them
`cross` reports debiased linear CKA and mutual 10-NN overlap for the global token, and CKA of spatially aligned patch tokens, between every
pair of {frozen, evolved} x encoder. Frozen DINOv2 vs frozen SigLIP2 is the baseline: evolved encoders converge only if they exceed it.

Images: val_2048 (1000-class ImageNet validation) for geometry, CKA and attention; imagenette500 (10 classes x 50) for probes, because a
within-class statement needs many images per class.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import diagnostics_legacy as d
import p31_common as pc
from encoders import cls_attention, pool_attention

G = 16  # patch grid side of both encoders


# ------------------------------------------------------------------ similarity
def _center_hsic(K: torch.Tensor) -> torch.Tensor:
    return K.clone().fill_diagonal_(0)


def _hsic1(K: torch.Tensor, L: torch.Tensor) -> float:
    """Unbiased HSIC (Song et al. 2012) from zero-diagonal Gram matrices."""
    n = K.shape[0]
    ks, ls = K.sum(0), L.sum(0)
    return float(((K * L).sum() + ks.sum() * ls.sum() / ((n - 1) * (n - 2)) - 2.0 * (ks @ ls) / (n - 2)) / (n * (n - 3)))


def cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Debiased linear CKA: 0 in expectation for unrelated features, independent of n and of isotropic scaling / rotation."""
    X, Y = (z.cuda().double() for z in (X, Y))
    X, Y = X - X.mean(0), Y - Y.mean(0)
    K, L = _center_hsic(X @ X.T), _center_hsic(Y @ Y.T)
    return _hsic1(K, L) / max(math.sqrt(max(_hsic1(K, K), 0.0) * max(_hsic1(L, L), 0.0)), 1e-30)


def knn_overlap(X: torch.Tensor, Y: torch.Tensor, k: int = 10) -> float:
    def nn_(Z):
        Z = Z.cuda().float()
        Z = F.normalize(Z - Z.mean(0), dim=1)
        return (Z @ Z.T).fill_diagonal_(-2).topk(k, dim=1).indices
    a, b = nn_(X), nn_(Y)
    return float((a[:, :, None] == b[:, None, :]).any(2).float().mean())


def geometry(x: torch.Tensor, y: torch.Tensor) -> dict:
    s = pc.sem_stats(x)
    s["within_frac"] = pc.class_var_split(x, y)["within_frac"]
    return s


# ------------------------------------------------------------------ features
@torch.no_grad()
def features(enc: pc.EncoderStack, u8: torch.Tensor, which: str, patch_idx: torch.Tensor | None = None, bs: int = 64) -> dict:
    """which = frozen | adaptive. Pooled token, per-block patch means, attention weights, normalised final patches at patch_idx."""
    tail = enc.repa_tail if which == "frozen" else enc.vreg_tail
    pre = 0 if enc.sem == "siglip2" else 1
    out: dict[str, list] = {"token": [], "attn": [], "patch": [], **{f"block{enc.split + i:02d}": [] for i in range(len(tail.blocks))}}
    for i in range(0, len(u8), bs):
        h = enc.h7(u8[i:i + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for j, blk in enumerate(tail.blocks):
                h_in, h = h, blk(h)
                out[f"block{enc.split + j:02d}"].append(h[:, pre:].float().mean(1).cpu())
            hn = tail.norm(h)
            w = pool_attention(tail.attn_pool, hn) if enc.sem == "siglip2" else cls_attention(tail.blocks[-1], h_in)
            tok = (tail.attn_pool(hn) if enc.sem == "siglip2" else hn[:, 0]) * enc.sem_scale
            if which == "adaptive":
                tok = tok + tail.mu_delta(tok)
        out["token"].append(tok.float().cpu())
        out["attn"].append(w.float().cpu())
        if patch_idx is not None:
            p = hn[:, pre:].float()
            out["patch"].append(p[torch.arange(len(p), device=p.device)[:, None], patch_idx[i:i + bs].to(p.device)].cpu())
    return {k: torch.cat(v) for k, v in out.items() if v}


@torch.no_grad()
def foreground(u8: torch.Tensor, bs: int = 64) -> torch.Tensor:
    """Foreground mask (N, 256) from frozen DINOv2 patches: first principal component over the image set, signed so that the image centre is
    foreground. Independent of every trained encoder. It is a proxy, not a segmentation label."""
    e = pc.EncoderStack("cuda", None, sem="dinov2")
    P = torch.cat([e.teacher_patches(u, e.h7(u)).cpu() for u in u8.split(bs)])
    X = P.reshape(-1, P.shape[-1]).cuda().double()
    X = X - X.mean(0)
    v = torch.linalg.eigh(X.T @ X)[1][:, -1]
    s = (X @ v).reshape(len(P), G, G)
    c = s[:, 4:12, 4:12].mean()
    s = s if c > s.mean() else -s
    return (s.flatten(1) > 0).cpu()


def contrast(u8: torch.Tensor) -> torch.Tensor:
    g = u8.float().mean(1, keepdim=True) / 255
    e = F.pad((g[:, :, :, 1:] - g[:, :, :, :-1]).abs(), (0, 1)) + F.pad((g[:, :, 1:] - g[:, :, :-1]).abs(), (0, 0, 0, 1))
    return F.adaptive_avg_pool2d(e, (G, G)).flatten(1)


def attention_stats(w: torch.Tensor, fg: torch.Tensor, con: torch.Tensor, ref: torch.Tensor | None = None) -> dict:
    """w: (N, heads, 256) weights summing to 1."""
    H = lambda p: -(p * p.clamp_min(1e-30).log()).sum(-1)  # noqa: E731
    w = w.double()
    m = w.mean(1)
    mid = torch.zeros(G, G, dtype=torch.bool)
    mid[4:12, 4:12] = True
    share = fg.double().mean(1)
    ok = (share > 0.05) & (share < 0.95)
    cz = lambda a: (a - a.mean(1, keepdim=True)) / a.std(1, keepdim=True).clamp_min(1e-12)  # noqa: E731
    r = {"entropy_norm": float(H(m).mean() / math.log(256)), "entropy_norm_per_head": float(H(w).mean() / math.log(256)),
         "effective_patches": float(H(m).exp().mean()), "top10_patch_mass": float(m.topk(10, dim=1).values.sum(1).mean()),
         "foreground_mass": float((m * fg).sum(1)[ok].mean()), "foreground_area": float(share[ok].mean()),
         "center_mass": float(m[:, mid.flatten()].sum(1).mean()), "corr_with_contrast": float((cz(m) * cz(con.double())).mean()),
         "head_disagreement_js": float((H(m) - H(w).mean(1)).mean() / math.log(2)),
         "map8x8_pct": (100 * m.mean(0).reshape(8, 2, 8, 2).sum((1, 3))).round(decimals=2).tolist()}
    r["foreground_lift"] = r["foreground_mass"] / max(r["foreground_area"], 1e-12)
    if ref is not None:
        q = ref.double().mean(1)
        a = 0.5 * (m + q)
        r["js_to_frozen_bits"] = float((H(a) - 0.5 * H(m) - 0.5 * H(q)).mean() / math.log(2))
        r["cos_to_frozen"] = float(F.cosine_similarity(m, q, dim=1).mean())
        r["top10_overlap_with_frozen"] = float((m.topk(10, 1).indices[:, :, None] == q.topk(10, 1).indices[:, None, :]).any(2).double().mean())
    return r


def probe_all(x: torch.Tensor, y: torch.Tensor, targets: dict, folds) -> dict:
    r = {}
    for k, t in targets.items():
        r[k] = d.nested_cv_ridge(x, t, folds, "zscore", y, "none")["r2_oof_global"]
        r[k + "_within"] = d.nested_cv_ridge(x, t, folds, "zscore", y, "both_xy")["r2_oof_global"]
    r["class_acc"] = d.nested_cv_class_probe(x, y, folds, "zscore")["acc_pct_mean"]
    return r


def data(a, size: int):
    E = Path(a.eval_dir)
    L = lambda n: torch.load(E / n, map_location="cpu", weights_only=True)  # noqa: E731
    val, yv = L(f"val_2048_rgb{size}_u8.pt"), L("val_2048_latents.pt")["y"].long()
    i5, y5 = L(f"in500_rgb{size}_u8.pt"), L("imagenette500_probe.pt")["y_local"].long()
    return val, yv, i5, y5


def patch_choice(n: int, k: int = 8) -> torch.Tensor:
    g = torch.Generator().manual_seed(33)
    return torch.stack([torch.randperm(G * G, generator=g)[:k] for _ in range(n)])


# ------------------------------------------------------------------ one encoder
def one(a) -> None:
    ck = pc.load_ckpt(a.checkpoint)
    assert int(ck["steps"]) == a.step, (ck["steps"], a.step)
    enc = pc.EncoderStack.from_ckpt(ck)
    del ck
    val, yv, i5, y5 = data(a, enc.size)
    res = {"label": a.label, "step": a.step, "sem_encoder": enc.sem, "sem_scale": enc.sem_scale}
    V = {w: features(enc, val, w) for w in ("frozen", "adaptive")}
    I = {w: features(enc, i5, w) for w in ("frozen", "adaptive")}
    tok = enc.encode(val[:64])  # the two code paths must agree
    for w in ("frozen", "adaptive"):
        err = float((tok[w] - V[w]["token"][:64]).norm() / tok[w].norm())
        assert err < 2e-2, f"{w}: token from features() differs from the training path by {err:.3f}"
    layers = [k for k in V["frozen"] if k.startswith("block")] + ["token"]
    # plain numbers computed from the image (colour statistics, edge energy, 4x4 layout), from the same 224 px files for every encoder
    targets = d.compute_targets(torch.load(Path(a.eval_dir) / "in500_rgb224_u8.pt", map_location="cpu", weights_only=True).float() / 255)
    folds = d.make_stratified_folds(y5.numpy())
    res["layers"] = {}
    for k in layers:
        f, z = V["frozen"][k], V["adaptive"][k]
        res["layers"][k] = {
            "cka_to_frozen": cka(z, f), "cos_to_frozen": float(F.cosine_similarity(z, f, dim=1).mean()), "knn10_overlap_with_frozen": knn_overlap(z, f),
            "frozen": {**geometry(f, yv), "within_frac_in500": pc.class_var_split(I["frozen"][k], y5)["within_frac"], "probe": probe_all(I["frozen"][k], y5, targets, folds)},
            "adaptive": {**geometry(z, yv), "within_frac_in500": pc.class_var_split(I["adaptive"][k], y5)["within_frac"], "probe": probe_all(I["adaptive"][k], y5, targets, folds)}}
    fg, con = foreground(val), contrast(val)
    res["attention"] = {"kind": "MAP head latent query" if enc.sem == "siglip2" else "CLS query of block 11, renormalised over patches",
                        "frozen": attention_stats(V["frozen"]["attn"], fg, con), "adaptive": attention_stats(V["adaptive"]["attn"], fg, con, V["frozen"]["attn"])}
    if enc.sem == "siglip2":
        F_, A_ = enc.repa_tail, enc.vreg_tail

        @torch.no_grad()
        def mix(body, norm, pool):
            o = []
            for u in val.split(64):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = enc.h7(u)
                    for b in body:
                        h = b(h)
                    o.append((pool(norm(h)) * enc.sem_scale).float().cpu())
            return torch.cat(o)
        full = mix(A_.blocks, A_.norm, A_.attn_pool)  # without mu_delta, so that only blocks and pooling differ
        res["swap"] = {}
        for n, t in (("adaptive_blocks_frozen_pool", mix(A_.blocks, A_.norm, F_.attn_pool)), ("frozen_blocks_adaptive_pool", mix(F_.blocks, F_.norm, A_.attn_pool)),
                     ("frozen_both", V["frozen"]["token"])):
            res["swap"][n] = {"cka_to_evolved": cka(t, full), "cos_to_evolved": float(F.cosine_similarity(t, full, dim=1).mean()), "knn10_overlap_with_evolved": knn_overlap(t, full),
                              "cka_to_frozen": cka(t, V["frozen"]["token"]), **{k: v for k, v in geometry(t, yv).items() if k in ("rms", "pr_rank", "within_frac")}}
        res["swap"]["mu_delta_rel"] = float((V["adaptive"]["token"] - full).norm() / full.norm())
    # attention overlay for REPORT_IMAGES.md
    from PIL import Image
    pick = [int((y5 == k).nonzero()[0]) for k in range(8)]
    rows = []
    for w in (None, "frozen", "adaptive"):
        im = F.interpolate(i5[pick].float() / 255, size=(128, 128), mode="bilinear", antialias=True).clamp(0, 1)
        if w:
            m = I[w]["attn"][pick].mean(1).reshape(-1, 1, G, G)
            m = F.interpolate(m / m.amax((2, 3), keepdim=True), size=(128, 128), mode="bilinear").clamp(0, 1)
            im = im.mean(1, keepdim=True) * (0.25 + 0.75 * m) * torch.tensor([1.0, 0.85, 0.35]).view(1, 3, 1, 1) + 0.15 * m * torch.tensor([1.0, 0.3, 0.0]).view(1, 3, 1, 1)
        rows.append(torch.cat(list(im.clamp(0, 1)), dim=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((torch.cat(rows, 1).permute(1, 2, 0) * 255).byte().numpy()).save(Path(a.out).with_suffix(".attn.png"))
    pc.write_json(Path(a.out), res)
    t = res["layers"]["token"]
    pc.log(f"[repr {a.label} {a.step}] token CKA(frozen)={t['cka_to_frozen']:.3f} rank {t['frozen']['pr_rank']:.1f}->{t['adaptive']['pr_rank']:.1f} "
           f"attn entropy {res['attention']['frozen']['entropy_norm']:.3f}->{res['attention']['adaptive']['entropy_norm']:.3f}")


# ------------------------------------------------------------------ several encoders
def cross(a) -> None:
    feats, steps, done = {}, {}, set()
    for item in a.encoders:
        name, path = item.split("=", 1)
        ck = pc.load_ckpt(path)
        steps[name] = int(ck["steps"])
        enc = pc.EncoderStack.from_ckpt(ck)
        del ck
        val, yv, _, _ = data(a, enc.size)
        idx = patch_choice(len(val))
        if enc.sem not in done:
            feats[f"{enc.sem}-frozen"] = features(enc, val, "frozen", idx)
            done.add(enc.sem)
        feats[f"{name}-evolved"] = features(enc, val, "adaptive", idx)
        del enc
        torch.cuda.empty_cache()
    names = list(feats)
    res = {"step": a.step, "checkpoint_steps": steps, "names": names, "n_images": len(val), "n_patch_tokens": 8192}
    tok = {n: feats[n]["token"] for n in names}
    pat = {n: feats[n]["patch"][:1024].reshape(-1, 768) for n in names}
    pm = {n: feats[n]["patch"].mean(1) for n in names}
    res["token_cka"] = [[cka(tok[i], tok[j]) for j in names] for i in names]
    res["token_knn10"] = [[knn_overlap(tok[i], tok[j]) for j in names] for i in names]
    res["patch_cka"] = [[cka(pat[i], pat[j]) for j in names] for i in names]
    res["patch_mean_cka"] = [[cka(pm[i], pm[j]) for j in names] for i in names]
    att = {n: feats[n]["attn"].double().mean(1) for n in names}
    res["attention_cos"] = [[float(F.cosine_similarity(att[i], att[j], dim=1).mean()) for j in names] for i in names]
    pc.write_json(Path(a.out), res)
    pc.log(f"[cross {a.step}] {names} token CKA first row {np.round(res['token_cka'][0], 3).tolist()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("one")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--label", required=True)
    q = sp.add_parser("cross")
    q.add_argument("--encoders", nargs="+", required=True, help="NAME=checkpoint")
    for z in (p, q):
        z.add_argument("--step", type=int, required=True)
        z.add_argument("--eval-dir", required=True)
        z.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    one(a) if a.cmd == "one" else cross(a)
