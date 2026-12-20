#!/usr/bin/env python3
"""Generated semantic-token geometry vs the checkpoint's own real endpoints: covariance, effective rank, within-class variance.

Real endpoints = the state the model was trained to generate: Full -> adaptive mu; IO-SC -> mu rescaled per sample to the RMS of the
frozen CLS (apply_reference_rms_constraint in the P2.7 trainer). Generated = EMA SiT, native alpha=1, CFG=1, ids 0..n-1 (n/1000 per class).
Absolute variances are not comparable across arms (the arms use different token scales), so every generated quantity is also given
relative to the arm's own real endpoints. Ranks depend on the sample count, so generated ranks are computed on subsets whose
label counts match the real set exactly. Within-class variance uses the unbiased pooled estimator SS_within / (n - #classes).
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
import p31_common as pc


def spec(c):
    c = c.double(); cc = c - c.mean(0); C = cc.T @ cc / (len(c) - 1)
    return C, torch.linalg.eigvalsh(C).clamp_min(0).flip(0)


def ranks(ev):
    p = ev / ev.sum()
    return {"pr_rank": float(ev.sum() ** 2 / ev.pow(2).sum()), "entropy_rank": float(torch.exp(-(p * p.clamp_min(1e-15).log()).sum())),
            "top1_frac": float(p[0]), "top10_frac": float(p[:10].sum())}


def within(c, y):
    """Residuals from class means (classes with >= 2 samples), pooled unbiased within-class covariance."""
    c = c.double(); res, dof = [], 0
    for k in y.unique():
        f = c[y == k]
        if len(f) < 2: continue
        res.append(f - f.mean(0)); dof += len(f) - 1
    r = torch.cat(res); C = r.T @ r / dof
    return C, torch.linalg.eigvalsh(C).clamp_min(0).flip(0)


def geom(c, y):
    C, ev = spec(c); W, ew = within(c, y); tot, wi = float(C.trace()), float(W.trace())
    return {"n": len(c), "rms": float(c.double().pow(2).mean().sqrt()), "total_var": tot, "within_var": wi, "between_var": tot - wi,
            "within_frac": wi / tot, "total": ranks(ev), "within": ranks(ew)}, C, W


def cmp_cov(G, R):
    """Shape comparison of two covariances; *_shape quantities ignore overall scale."""
    g, r = G / G.trace(), R / R.trace(); lr, U = torch.linalg.eigh(R); lr, U = lr.flip(0), U.flip(1)
    vg = torch.einsum("ij,ik,kj->j", U, G, U); ratio = (vg / lr.clamp_min(1e-12))
    return {"trace_ratio": float(G.trace() / R.trace()), "corr": float((G * R).sum() / (G.norm() * R.norm())),
            "rel_frob_shape": float((g - r).norm() / r.norm()),
            "var_ratio_on_real_pcs": {f"{a}-{b}": float(vg[a:b].sum() / lr[a:b].sum()) for a, b in ((0, 10), (10, 50), (50, 200), (200, 768))},
            "median_ratio_top100": float(ratio[:100].median())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--label", required=True); ap.add_argument("--arm", choices=("full", "iosc"), required=True)
    ap.add_argument("--eval-dir", required=True); ap.add_argument("--repa-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sem", default="", help="dir with saved tokens; used when <step>_confirm10k_euler<nfe>_cfg1.npy exists")
    ap.add_argument("--nfes", type=int, nargs="+", default=[3, 5, 250]); ap.add_argument("--n", type=int, default=10000); ap.add_argument("--bs", type=int, default=500)
    a = ap.parse_args()
    ck = pc.load_ckpt(a.checkpoint); step = int(ck["steps"])
    enc = pc.EncoderStack.from_ckpt(ck, "cuda")
    rgb = enc.rgb_cache(a.eval_dir)
    yr = torch.load(Path(a.eval_dir) / "val_2048_latents.pt", map_location="cpu", weights_only=True)["y"].long()
    e = enc.encode(rgb); real = e["adaptive"]; frozen = e["frozen"]; del enc, rgb
    rms = lambda t: t.pow(2).mean(1, keepdim=True).sqrt()
    if a.arm == "iosc": real = real * rms(frozen) / (rms(real) + 1e-6)
    res = {"label": a.label, "step": step, "arm": a.arm, "checkpoint": a.checkpoint}
    res["real"], RC, RW = geom(real, yr); res["real_frozen"], _, _ = geom(frozen, yr)
    # label-matched generated subsets: the j-th real image of class k <-> generated id k + 1000 j
    cnt, ids = {}, []
    for k in yr.tolist():
        ids.append(k + 1000 * cnt.get(k, 0)); cnt[k] = cnt.get(k, 0) + 1
    keep = torch.tensor([i < a.n for i in ids]); ids = torch.tensor(ids)[keep]
    res["matched_n"] = int(keep.sum()); res["real_matched"], RCm, RWm = geom(real[keep], yr[keep])
    sit = vel = None
    for nfe in a.nfes:
        f = Path(a.sem) / f"{step:07d}_confirm10k_euler{nfe}_cfg1.npy" if a.sem else None
        if f is not None and f.is_file() and len(g := np.load(f)) >= a.n:
            c = torch.from_numpy(g[:a.n]).float(); src = str(f)
        else:
            if sit is None: sit = pc.build_sit(a.repa_dir, ck["ema"]); vel = pc.Velocity(torch.compile(sit))
            out = []
            for i in range(0, a.n, a.bs):
                idx = np.arange(i, min(i + a.bs, a.n)); x = pc.per_index_noise(idx, (4, 32, 32), pc.NOISE_SEED).cuda(); z = pc.per_index_noise(idx, (768,), pc.CLS_NOISE_SEED).cuda()
                out.append(pc.euler(vel, x, z, pc.labels_for(idx).cuda(), nfe)[1].float().cpu())
            c = torch.cat(out); src = "generated here"
            if a.sem:
                Path(a.sem).mkdir(parents=True, exist_ok=True); np.save(f, c.numpy())
        assert torch.isfinite(c).all()
        y = torch.arange(a.n) % 1000
        full, GC, GW = geom(c, y); m, GCm, GWm = geom(c[ids], y[ids]); rr = res["real_matched"]
        protos = torch.zeros(1000, 768).double()
        for k in yr.unique(): protos[k] = real[yr == k].double().mean(0)
        seen = torch.isin(y, yr.unique())
        res[f"euler{nfe}"] = {"source": src, "all_10k": full, "matched": m,
            "ratio_to_real": {"rms": m["rms"] / rr["rms"], "total_var": m["total_var"] / rr["total_var"], "within_var": m["within_var"] / rr["within_var"],
                              "between_var": m["between_var"] / rr["between_var"], "pr_rank": m["total"]["pr_rank"] / rr["total"]["pr_rank"],
                              "entropy_rank": m["total"]["entropy_rank"] / rr["total"]["entropy_rank"],
                              "within_entropy_rank": m["within"]["entropy_rank"] / rr["within"]["entropy_rank"], "within_pr_rank": m["within"]["pr_rank"] / rr["within"]["pr_rank"]},
            "cov_total_vs_real": cmp_cov(GCm, RCm), "cov_within_vs_real": cmp_cov(GWm, RWm),
            "frechet_over_real_var": pc.frechet(c[ids], real[keep]) / rr["total_var"]}
        r = res[f"euler{nfe}"]; pc.log(f"[semcov] {a.label} euler{nfe} " + " ".join(f"{k}={v:.3f}" for k, v in r["ratio_to_real"].items()) + f" covcorr={r['cov_total_vs_real']['corr']:.3f} fd/var={r['frechet_over_real_var']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); pc.write_json(Path(a.out), res)


if __name__ == "__main__": main()
