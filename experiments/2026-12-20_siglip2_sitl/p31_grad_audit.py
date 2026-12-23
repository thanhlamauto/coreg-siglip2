#!/usr/bin/env python3
"""P3.1 offline gradient-interaction audit on isolated diagnostic batches (never touches training).

For a checkpoint (RAW SiT + RAW adaptive DINO tail, as used by the optimizer) and fixed diagnostic batches from
val_2048 (fixed t, image noise and semantic noise), the CoREG-Full encoder gradient is decomposed into the four
routes exactly as in routing.encoder_cotangent:

    g_img      = d L_img / d c_in                    (through the noisy semantic input)
    g_sem_in   = beta   * d L_sem / d c_in
    g_sem_tgt  = beta   * d L_sem / d c_target        (through the regression target eps_c - c)
    g_repa     = lambda * d L_REPA / d c_in            (indirect REPA, REPA_TO_ENCODER=1)

Reported in BOTH spaces:
  * endpoint space (per-sample cotangents w.r.t. the semantic endpoint c): norms, pairwise cosines,
    ||g_sem_in + g_sem_tgt|| / ||g_img||, radial vs tangential components relative to c_i (and to centered c_i),
    first-order change in centered variance  dV/de = -(2/N) sum_i <c_i - cbar, g_i - gbar>  (for c <- c - e g);
  * parameter space (pull-back through the adaptive tail): weighted norms, pairwise cosines, and per-block norms.
The sum of the four routes is checked against a single combined backward (the training path).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import p31_common as pc

ROUTES = ("img", "sem_in", "sem_tgt", "repa")


def cos(a, b):
    return float(F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--repa-dir", required=True)
    ap.add_argument("--out", required=True, help="gradient_audit.jsonl (appended)")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--beta", type=float, default=0.03)
    ap.add_argument("--lambda-repa", type=float, default=0.5)
    a = ap.parse_args()
    dev = __import__("os").environ.get("P31_DEVICE", "cuda")

    ck = pc.load_ckpt(a.checkpoint)
    assert int(ck["steps"]) == a.step and ck.get("mode") == "coreg"
    cfg = ck.get("cfg", {})
    assert abs(cfg.get("beta", a.beta) - a.beta) < 1e-12 and abs(cfg.get("lambda_repa", a.lambda_repa) - a.lambda_repa) < 1e-12
    sit = pc.build_sit(a.repa_dir, ck["model"], dev=dev)           # RAW weights (the ones being optimized)
    enc = pc.EncoderStack.from_ckpt(ck, dev, teacher=True)
    del ck
    tail = enc.vreg_tail
    params = [(n, p) for n, p in tail.named_parameters() if not n.startswith("log_sigma_head")]
    for _, p in params:
        p.requires_grad_(True)
    block_of = [n.split(".")[1] if n.startswith("blocks.") else n.split(".")[0] for n, _ in params]

    val = torch.load(Path(a.eval_dir) / "val_2048_latents.pt", map_location="cpu", weights_only=True)
    rgb = enc.rgb_cache(a.eval_dir)
    g = torch.Generator().manual_seed(20261231)
    N = min(a.batches * a.bs, len(val["x0"]))
    perm = torch.randperm(len(val["x0"]), generator=g)[:N]
    t_all = torch.rand(N, generator=g)
    epsz_all = torch.randn((N, 4, 32, 32), generator=g)
    epsc_all = torch.randn((N, 768), generator=g)

    acc_p = {r: [] for r in ROUTES}
    ep_rows = []
    combined_err = []
    for b in range(0, N, a.bs):
        ix = perm[b:b + a.bs]
        x0 = val["x0"][ix].float().to(dev)
        y = val["y"][ix].long().to(dev)
        t = t_all[b:b + a.bs].to(dev)
        ez, ec = epsz_all[b:b + a.bs].to(dev), epsc_all[b:b + a.bs].to(dev)
        h7 = enc.h7(rgb[ix])
        h_patch = enc.teacher_patches(rgb[ix], h7)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu, _, _ = tail(h7.detach())
        c = mu.float()
        c_in = c.detach().requires_grad_(True)
        c_tg = c.detach().requires_grad_(True)
        ti, tc = t.view(-1, 1, 1, 1), t.view(-1, 1)
        zt = (1 - ti) * x0 + ti * ez
        ct = (1 - tc) * c_in + tc * ec
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vz, vc, hp = sit(zt, t, y, cls_token=ct, return_proj=True)
        l_img = F.mse_loss(vz.float(), ez - x0)
        l_sem = F.mse_loss(vc.float(), ec - c_tg)
        l_repa = -(F.normalize(hp.float(), dim=-1) * F.normalize(h_patch.float(), dim=-1)).sum(-1).mean()
        gr = lambda L, X: torch.autograd.grad(L, X, retain_graph=True)[0].detach()  # noqa: E731
        cot = {"img": gr(l_img, c_in), "sem_in": a.beta * gr(l_sem, c_in), "sem_tgt": a.beta * gr(l_sem, c_tg),
               "repa": a.lambda_repa * gr(l_repa, c_in)}
        # training path: one combined backward deposits the same total cotangent
        tot = l_img + a.beta * l_sem + a.lambda_repa * l_repa
        gi, gt = torch.autograd.grad(tot, (c_in, c_tg), retain_graph=True)
        s4 = sum(cot.values())
        combined_err.append(float((gi + gt - s4).norm() / s4.norm().clamp_min(1e-20)))
        # endpoint-space geometry
        cd = c.detach().double()
        cbar = cd.mean(0, keepdim=True)
        cc = cd - cbar
        row = {}
        for r, v in cot.items():
            v = v.double()
            u = cd / cd.norm(dim=1, keepdim=True).clamp_min(1e-12)
            uc = cc / cc.norm(dim=1, keepdim=True).clamp_min(1e-12)
            rad = (v * u).sum(1, keepdim=True) * u
            radc = (v * uc).sum(1, keepdim=True) * uc
            row[r] = {
                "norm": float(v.norm()), "radial_frac": float(rad.norm() ** 2 / v.norm().clamp_min(1e-30) ** 2),
                "centered_radial_frac": float(radc.norm() ** 2 / v.norm().clamp_min(1e-30) ** 2),
                "radial_signed_mean": float((v * u).sum(1).mean()),
                "dVar_de": float(-2.0 / len(cd) * (cc * (v - v.mean(0, keepdim=True))).sum()),
            }
        ep_rows.append({"row": row, "cot": {k: v.cpu() for k, v in cot.items()}})
        # parameter space pull-back
        for r, v in cot.items():
            gp = torch.autograd.grad(mu.float(), [p for _, p in params], v, retain_graph=True, allow_unused=True)
            acc_p[r].append([(x if x is not None else torch.zeros_like(p)).detach().float() for x, (_, p) in zip(gp, params)])
        del vz, vc, hp

    # aggregate
    P = {r: [sum(bt[i] for bt in acc_p[r]) / len(acc_p[r]) for i in range(len(params))] for r in ROUTES}
    flat = {r: torch.cat([t.flatten() for t in P[r]]) for r in ROUTES}
    C = {r: torch.cat([e["cot"][r] for e in ep_rows]) for r in ROUTES}
    out = {"step": a.step, "checkpoint": a.checkpoint, "n_samples": N, "weights": "RAW SiT + RAW adaptive tail",
           "beta": a.beta, "lambda_repa": a.lambda_repa,
           "combined_backward_rel_err_max": max(combined_err),
           "endpoint": {}, "parameter": {}}
    for r in ROUTES:
        out["endpoint"][r] = {k: float(np.mean([e["row"][r][k] for e in ep_rows])) for k in ep_rows[0]["row"][r]}
        out["parameter"][f"norm/{r}"] = float(flat[r].norm())
    semsum_c = C["sem_in"] + C["sem_tgt"]
    semsum_p = flat["sem_in"] + flat["sem_tgt"]
    out["endpoint"]["sem_sum_over_img_norm"] = float(semsum_c.norm() / C["img"].norm())
    out["parameter"]["sem_sum_over_img_norm"] = float(semsum_p.norm() / flat["img"].norm())
    out["endpoint"]["sem_cancellation_ratio"] = float(semsum_c.norm() / (C["sem_in"].norm() + C["sem_tgt"].norm()))
    out["parameter"]["sem_cancellation_ratio"] = float(semsum_p.norm() / (flat["sem_in"].norm() + flat["sem_tgt"].norm()))
    for i, r1 in enumerate(ROUTES):
        for r2 in ROUTES[i + 1:]:
            out["endpoint"][f"cos/{r1}-{r2}"] = cos(C[r1], C[r2])
            out["parameter"][f"cos/{r1}-{r2}"] = cos(flat[r1], flat[r2])
    out["endpoint"]["cos/img-sem_sum"] = cos(C["img"], semsum_c)
    out["parameter"]["cos/img-sem_sum"] = cos(flat["img"], semsum_p)
    # per-block contributions
    blocks = sorted(set(block_of), key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    out["per_block"] = {}
    for blk in blocks:
        ids = [i for i, bname in enumerate(block_of) if bname == blk]
        out["per_block"][blk] = {r: float(torch.cat([P[r][i].flatten() for i in ids]).norm()) for r in ROUTES}
        out["per_block"][blk]["sem_sum"] = float(torch.cat([(P["sem_in"][i] + P["sem_tgt"][i]).flatten() for i in ids]).norm())
    total = sum(C.values())
    out["endpoint"]["total"] = {"dVar_de": float(np.mean([sum(e["row"][r]["dVar_de"] for r in ROUTES) for e in ep_rows])),
                                "norm": float(total.norm())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(out) + "\n")
    pc.log(f"[grad audit {a.step}] sem_sum/img={out['endpoint']['sem_sum_over_img_norm']:.3f} "
           f"cos(sem_in,sem_tgt)={out['endpoint']['cos/sem_in-sem_tgt']:+.3f} combined_err={out['combined_backward_rel_err_max']:.2e}")


if __name__ == "__main__":
    main()
