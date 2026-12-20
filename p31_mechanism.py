#!/usr/bin/env python3
"""P3.1 few-step mechanism study (native synchronous alpha=1, CFG=1, EMA SiT, checkpoint's own adaptive encoder).

(1) Utility on real val_2048 pairs (x0, c0 = adaptive endpoint), evaluated at the solver grid times of 2/3/5-NFE Euler:
      image-velocity MSE  || v_x(x_t, c_state, t) - (eps - x0) ||^2  for c_state in
        oracle   : (1-t) c0 + t eps_c
        null     : eps_c                       (P2.2 convention: Gaussian semantic state)
        shuffled : (1-t) c0' + t eps_c, c0' from another image of the same class
        native   : semantic state from the model's own coupled Euler rollout with the image TEACHER-FORCED to x_t
    absolute risks and gaps to null are reported separately (null degradation vs oracle improvement).
(2) Realizability of freely generated semantics (2/3/5 Euler + UniPC-2, and the 250-NFE Euler reference), 2 samples/class
    on the disjoint screen indices: endpoint error vs re-encoding of the decoded image, cosine and centered cosine,
    class retrieval against real class prototypes, Frechet distance to real endpoints (raw and whitened),
    class-prototype vs within-class energy.
(3) Numerical stability vs a 250-NFE Euler reference from the SAME checkpoint and SAME noise: semantic / latent
    trajectory error at the coarse grid times, displacement (velocity) consistency, image-velocity sensitivity to
    semantic perturbations, and when instance-level information emerges (instance retrieval of c_hat0(t) against the
    reference endpoint; class retrieval against real prototypes).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import p31_common as pc

NFES = (2, 3, 5)


def mse(a, b):
    return float((a.double() - b.double()).pow(2).mean())


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-12))


def ccos(a, b, mu):
    return float(F.cosine_similarity((a - mu).double(), (b - mu).double(), dim=1).mean())


@torch.no_grad()
def utility(vel, x0, y, c0, ex, ec, c0_sh):
    out = {}
    for N in NFES:
        ts = torch.linspace(1.0, 0.0, N + 1, dtype=torch.float64).tolist()[:-1]
        c_nat = ec.double().clone()
        rows = []
        for k, t in enumerate(ts):
            xt = ((1 - t) * x0 + t * ex).double()
            tgt = (ex - x0).double()
            states = {"oracle": (1 - t) * c0 + t * ec, "null": ec, "shuffled": (1 - t) * c0_sh + t * ec, "native": c_nat}
            r = {"t": t}
            for name, cs in states.items():
                vz, vc = vel(xt, t, y, cs.double())
                r[name] = mse(vz, tgt)
                if name == "native":
                    vc_nat = vc
            r["native_c_err_vs_oracle_rel"] = rel(c_nat, (1 - t) * c0 + t * ec)
            for name in ("oracle", "shuffled", "native"):
                r[f"gain_{name}_vs_null"] = r["null"] - r[name]
            rows.append(r)
            tn = torch.linspace(1.0, 0.0, N + 1, dtype=torch.float64).tolist()[k + 1]
            c_nat = c_nat + (tn - t) * vc_nat  # coupled semantic update with image teacher-forced
        out[f"nfe{N}"] = {"per_step": rows, **{f"mean_{k}": float(np.mean([r[k] for r in rows]))
                                               for k in ("oracle", "null", "shuffled", "native", "gain_oracle_vs_null",
                                                         "gain_shuffled_vs_null", "gain_native_vs_null")}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--repa-dir", required=True)
    ap.add_argument("--out", required=True, help="fewstep_mechanism.json (merged by step/label)")
    ap.add_argument("--n-util", type=int, default=512)
    ap.add_argument("--n-gen", type=int, default=2000)
    ap.add_argument("--n-traj", type=int, default=500)
    ap.add_argument("--bs", type=int, default=250)
    a = ap.parse_args()
    dev = __import__("os").environ.get("P31_DEVICE", "cuda")
    ck = pc.load_ckpt(a.checkpoint)
    step = int(ck.get("steps", a.step))
    sit = pc.build_sit(a.repa_dir, ck["ema"], dev=dev)
    enc = pc.EncoderStack.from_ckpt(ck, dev)
    mode = ck.get("mode")
    del ck
    vel = pc.Velocity(sit)
    key = a.label or f"step{step}"
    res: dict = {"step": step, "mode": mode, "checkpoint": a.checkpoint, "weights": "EMA SiT + RAW adaptive encoder", "alpha": 1.0, "cfg": 1.0}

    # ---------- real pairs
    val = torch.load(Path(a.eval_dir) / "val_2048_latents.pt", map_location="cpu", weights_only=True)
    rgb = enc.rgb_cache(a.eval_dir)
    e = enc.encode(rgb)
    c_real = e.get("adaptive", e["frozen"])
    y_real = val["y"].long()
    mu_real = c_real.mean(0)
    protos = torch.zeros(1000, 768)
    has = torch.zeros(1000, dtype=torch.bool)
    for k in y_real.unique():
        protos[k] = c_real[y_real == k].mean(0); has[k] = True
    res["real_endpoint_stats"] = {**pc.sem_stats(c_real), **pc.class_var_split(c_real, y_real)}

    g = torch.Generator().manual_seed(777)
    n = min(a.n_util, len(c_real))
    ix = torch.arange(n)
    # within-class shuffle partner
    shuf = ix.clone()
    for k in y_real[:n].unique():
        m = (y_real[:n] == k).nonzero().flatten()
        if len(m) > 1:
            shuf[m] = m[torch.roll(torch.arange(len(m)), 1)]
    has_partner = shuf != ix
    ex = torch.randn((n, 4, 32, 32), generator=g)
    ec = torch.randn((n, 768), generator=g)
    util_rows = []
    for b in range(0, n, a.bs):
        sl = slice(b, min(b + a.bs, n))
        u = utility(vel, val["x0"][sl].float().to(dev), y_real[sl].to(dev), c_real[sl].to(dev).double(),
                    ex[sl].to(dev), ec[sl].to(dev).double(), c_real[shuf[sl]].to(dev).double())
        util_rows.append((sl.stop - sl.start, u))
    W = sum(w for w, _ in util_rows)
    res["utility"] = {}
    for N in NFES:
        kk = f"nfe{N}"
        res["utility"][kk] = {m: float(sum(w * u[kk][m] for w, u in util_rows) / W) for m in util_rows[0][1][kk] if m.startswith("mean_")}
        res["utility"][kk]["per_step"] = util_rows[0][1][kk]["per_step"]
    res["utility"]["shuffle_partner_fraction"] = float(has_partner.float().mean())

    # ---------- free generation: realizability + numerical stability
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(pc.SD_VAE_DEC_REPO, revision=pc.SD_VAE_DEC_REV, use_safetensors=True).to(dev).eval()
    idx_all = np.arange(pc.SCREEN_START, pc.SCREEN_START + a.n_gen)

    def decode(z):
        ims = []
        for zz in z.split(50):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                im = ((vae.decode(zz.float() / pc.SD_VAE_SCALE).sample.float() + 1) / 2).clamp(0, 1)
            ims.append((im * 255).permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy())
        return np.concatenate(ims)

    configs = [("euler", N) for N in NFES] + [("unipc", N) for N in NFES] + [("euler", 250)]
    gen = {}
    traj = {}
    for solver, N in configs:
        cg, cre = [], []
        recs = []
        for b in range(0, a.n_gen, a.bs):
            idx = idx_all[b:b + a.bs]
            x = pc.per_index_noise(idx, (4, 32, 32), pc.NOISE_SEED).to(dev)
            c = pc.per_index_noise(idx, (768,), pc.CLS_NOISE_SEED).to(dev)
            y = pc.labels_for(idx).to(dev)
            vel.reset()
            want_traj = b < a.n_traj
            if solver == "euler":
                xf, cf, tr = pc.euler(vel, x, c, y, N, record=want_traj)
            else:
                xf, cf, tr = pc.unipc2(vel, x, c, y, N, record=False)
            assert vel.calls == N, (solver, N, vel.calls)
            cg.append(cf.float().cpu())
            ee = enc.encode(enc.prep(decode(xf)))
            cre.append(ee.get("adaptive", ee["frozen"]))
            if want_traj:
                recs.append({"x0": xf.float().cpu(), "c0": cf.float().cpu(), "traj": tr, "y": y.cpu()})
        cg, cre = torch.cat(cg), torch.cat(cre)
        yg = torch.as_tensor(idx_all % 1000)
        pr = F.normalize(protos[has], dim=1)
        cls_ids = has.nonzero().flatten()
        top1 = (cls_ids[(F.normalize(cg, dim=1) @ pr.T).argmax(1)] == yg)
        valid = has[yg]
        gen[f"{solver}{N}"] = {
            "endpoint_err_rel_vs_reencode": float((cg - cre).pow(2).sum(1).mean() / cre.pow(2).sum(1).mean()),
            "cos_vs_reencode": float(F.cosine_similarity(cg, cre, dim=1).mean()),
            "centered_cos_vs_reencode": ccos(cg, cre, mu_real),
            "class_retrieval_top1": float(top1[valid].float().mean()),
            "frechet_raw_vs_real": pc.frechet(cg, c_real),
            "frechet_whitened_vs_real": pc.frechet(cg, c_real, whiten_ref=c_real),
            "gen_stats": {**pc.sem_stats(cg), **pc.class_var_split(cg, yg)},
            "reencode_stats": {**pc.sem_stats(cre), **pc.class_var_split(cre, yg)},
        }
        if solver == "euler":
            traj[N] = recs
        if solver == "unipc":
            traj[f"u{N}"] = None

    # numerical stability vs Euler-250 reference (same noise)
    ref = traj[250]
    res["numerical"] = {}
    ref_ts = np.linspace(1.0, 0.0, 251)
    for N in NFES:
        rows = []
        for rb, cb in zip(ref, traj[N]):
            rtr, ctr = rb["traj"], cb["traj"]
            ref_final_c = rb["c0"]
            for k, st in enumerate(ctr):
                t = st["t"]
                j = int(np.argmin(np.abs(ref_ts[:-1] - t)))
                rs = rtr[j]
                # displacement consistency over [t, t_next]
                tn = t - 1.0 / N
                jn = int(np.argmin(np.abs(ref_ts - tn)))
                ref_dx = (rtr[jn]["x"] if jn < len(rtr) else rb["x0"]) - rs["x"]
                ref_dc = (rtr[jn]["c"] if jn < len(rtr) else rb["c0"]) - rs["c"]
                chat0 = st["c"] - t * st["vc"]
                inst = (F.normalize(chat0, dim=1) @ F.normalize(ref_final_c, dim=1).T).argmax(1) == torch.arange(len(chat0))
                rows.append({
                    "step": k, "t": t, "ref_t": float(ref_ts[j]),
                    "x_err_rel": rel(st["x"], rs["x"]), "c_err_rel": rel(st["c"], rs["c"]),
                    "disp_cos_x": float(F.cosine_similarity((-(1.0 / N) * st["vz"]).flatten(1), ref_dx.flatten(1), dim=1).mean()),
                    "disp_cos_c": float(F.cosine_similarity(-(1.0 / N) * st["vc"], ref_dc, dim=1).mean()),
                    "chat0_instance_top1_vs_ref_endpoint": float(inst.float().mean()),
                    "chat0_centered_cos_vs_ref_endpoint": ccos(chat0, ref_final_c, mu_real),
                })
            # semantic sensitivity along the coarse trajectory (image velocity response to a small semantic perturbation)
            for k, st in enumerate(ctr):
                x_k, c_k = st["x"].to(dev).double(), st["c"].to(dev).double()
                d = torch.randn(c_k.shape, generator=torch.Generator().manual_seed(1000 + k)).to(dev).double()
                d = d / d.norm(dim=1, keepdim=True) * 0.05 * c_k.norm(dim=1, keepdim=True)
                v0, _ = vel(x_k, st["t"], rb["y"].to(dev), c_k)
                v1, _ = vel(x_k, st["t"], rb["y"].to(dev), c_k + d)
                rows[-len(ctr) + k]["sem_sensitivity"] = float(((v1 - v0).flatten(1).norm(dim=1) / d.norm(dim=1)).mean())
        agg = {}
        for k in range(N):
            rk = [r for r in rows if r["step"] == k]
            agg[f"step{k}"] = {m: float(np.mean([r[m] for r in rk if m in r])) for m in rk[0] if m != "step"}
        final = [rel(cb["x0"], rb["x0"]) for rb, cb in zip(ref, traj[N])]
        finalc = [rel(cb["c0"], rb["c0"]) for rb, cb in zip(ref, traj[N])]
        res["numerical"][f"euler{N}"] = {"per_step": agg, "final_latent_err_rel": float(np.mean(final)), "final_sem_err_rel": float(np.mean(finalc))}
    # reference trajectory: when does instance information emerge?
    emerg = []
    for j in range(0, 250, 25):
        ch = torch.cat([rb["traj"][j]["c"] - rb["traj"][j]["t"] * rb["traj"][j]["vc"] for rb in ref])
        fin = torch.cat([rb["c0"] for rb in ref])
        top = ((F.normalize(ch, dim=1) @ F.normalize(fin, dim=1).T).argmax(1) == torch.arange(len(ch))).float().mean()
        emerg.append({"t": float(ref_ts[j]), "chat0_instance_top1": float(top), "chat0_centered_cos": ccos(ch, fin, mu_real)})
    res["reference_emergence"] = emerg
    res["realizability"] = gen

    outp = Path(a.out)
    allr = json.loads(outp.read_text()) if outp.is_file() else {}
    allr[key] = res
    pc.write_json(outp, allr)
    u5 = res["utility"]["nfe5"]
    pc.log(f"[mechanism {key}] util5 oracle={u5['mean_oracle']:.4f} native={u5['mean_native']:.4f} null={u5['mean_null']:.4f} "
           f"euler5 final_lat_err={res['numerical']['euler5']['final_latent_err_rel']:.3f}")


if __name__ == "__main__":
    main()
