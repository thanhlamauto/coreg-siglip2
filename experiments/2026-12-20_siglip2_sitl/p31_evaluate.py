#!/usr/bin/env python3
"""P3.1 generation benchmark (native synchronous alpha=1; optional CFG) with resumable CSV output.

Protocol (identical to historical P2.2 evaluate.py): EMA SiT weights, per-index Gaussian seeds
NOISE_SEED / CLS_NOISE_SEED, labels idx % 1000 (class-balanced), SD-VAE-ft-ema fixed revision (FP16 decode),
float64 ODE state, official REG euler_maruyama_sampler for SDE-250 with the historical per-batch seed
3456789 + idx[0] and batch 500, unmodified ADM evaluator (FID/sFID/IS/P/R).

Each row records the ACTUAL number of solver velocity queries and per-sample denoiser evaluations (CFG counts the
conditional and unconditional halves separately), sampling wall-clock, generated semantic statistics, and optional
class-balanced diversity statistics in frozen-DINO feature space.

Example:
  python p31_evaluate.py --checkpoint ck/0400000.pt --step 400000 --configs euler:2,euler:3,unipc:5,sde:250 \
      --n 10000 --csv out/fid10k_all_checkpoints.csv --out out/eval ...
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import p31_common as pc

FIELDS = ["step", "set", "n", "start", "solver", "nominal_nfe", "cfg", "g_low", "g_high", "velocity_calls", "net_evals_per_sample",
          "fid", "sfid", "is", "precision", "recall", "sampling_s", "adm_s", "gen_sem_rms", "gen_sem_pr_rank",
          "gen_sem_entropy_rank", "div_withinclass_cov_trace", "div_withinclass_erank", "div_intraclass_pairdist",
          "div_clip_pairdist", "div_clip_vendi",
          "grid", "checkpoint_sha256", "status"]


def key_of(r: dict) -> tuple:
    return (int(r["step"]), str(r["set"]), int(r["n"]), str(r["solver"]), int(r["nominal_nfe"]), float(r["cfg"]))


def done_keys(csv_p: Path) -> set:
    if not csv_p.is_file():
        return set()
    with open(csv_p) as f:
        return {key_of(r) for r in csv.DictReader(f) if r.get("status") == "ok"}


def append_row(csv_p: Path, row: dict) -> None:
    new = not csv_p.is_file()
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    fields = FIELDS if new else next(csv.reader(open(csv_p)))  # files started by an older version keep their columns
    with open(csv_p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


@torch.no_grad()
def diversity(feats: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    tr, er, pd = [], [], []
    for k in y.unique():
        f = feats[y == k].double()
        if len(f) < 3:
            continue
        cc = f - f.mean(0)
        ev = torch.linalg.eigvalsh(cc @ cc.T / (len(f) - 1)).clamp_min(0)  # Gram trick (n << d)
        p = ev / ev.sum().clamp_min(1e-12)
        tr.append(float(ev.sum()))
        er.append(float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())))
        d = torch.cdist(f, f)
        pd.append(float(d.sum() / (len(f) * (len(f) - 1))))
    return {"div_withinclass_cov_trace": float(np.mean(tr)), "div_withinclass_erank": float(np.mean(er)),
            "div_intraclass_pairdist": float(np.mean(pd))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--configs", required=True, help="comma list solver:nfe with solver in euler|unipc|sde")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--set", default="confirm", choices=("confirm", "screen", "heldout"), help="confirm: idx 0..n-1; screen/heldout: idx 10000..")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0, help="semantic schedule t_c = t/(t+alpha(1-t)); logged as solver <solver>_a<alpha>")
    ap.add_argument("--clip-div", action="store_true", help="within-class diversity in CLIP ViT-B/16 space")
    ap.add_argument("--g-low", type=float, default=0.0)
    ap.add_argument("--g-high", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repa-dir", required=True)
    ap.add_argument("--reg-dir", required=True)
    ap.add_argument("--gd-dir", required=True)
    ap.add_argument("--adm-dir", required=True)
    ap.add_argument("--adm-python", required=True)
    ap.add_argument("--diversity", action="store_true")
    ap.add_argument("--keep-samples", action="store_true")
    ap.add_argument("--save-sem", default="", help="directory: save the generated semantic tokens as <tag>.npy (float32, index order)")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()

    csv_p, out = Path(a.csv), Path(a.out)
    start = pc.CONFIRM_START if a.set == "confirm" else pc.SCREEN_START
    cfgs = [(s.split(":")[0], int(s.split(":")[1])) for s in a.configs.split(",") if s.strip()]
    if a.alpha != 1.0:  # distinct solver name: async rows can never be mistaken for, or resumed as, native ones
        assert all(s in ("euler", "unipc", "sde") for s, _ in cfgs)
        cfgs = [(f"{s}_a{a.alpha:g}", n) for s, n in cfgs]
    todo = [(s, n) for s, n in cfgs if (a.step, a.set, a.n, s, n, float(a.cfg)) not in done_keys(csv_p)]
    if not todo:
        pc.log(f"[eval] step {a.step}: all {len(cfgs)} configs already done in {csv_p}")
        return
    ck = pc.load_ckpt(a.checkpoint)
    assert int(ck["steps"]) == a.step, f"checkpoint step {ck['steps']} != {a.step}"
    sha = "unknown"
    try:
        from common import sha256
        sha = sha256(a.checkpoint)
    except Exception:
        pass
    model = pc.build_sit(a.repa_dir, ck["ema"])  # EMA weights are the primary evaluation weights
    del ck
    gc.collect()
    net = model if a.no_compile else torch.compile(model)
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(pc.SD_VAE_DEC_REPO, revision=pc.SD_VAE_DEC_REV, use_safetensors=True).cuda().eval().requires_grad_(False)
    reg_sampler = __import__("common").load_module("official_reg_sampler", Path(a.reg_dir) / "samplers.py")
    enc = pc.EncoderStack("cuda", None) if a.diversity else None
    if a.clip_div:
        import p31_clipdiv
    clip = p31_clipdiv.Clip() if a.clip_div else None

    def finish(solver, nfe, tag, d, npz, grid, samp_s, calls_per_batch, evals, c_all, f_all, clip_all):
        """Metrics and CSV row for one finished sample set. Runs in a worker thread while the next set is being sampled."""
        t1 = time.time()
        m = pc.run_adm(a.adm_python, a.gd_dir, a.adm_dir, npz, Path(os.environ.get("ADM_CACHE_DIR") or out / "adm_cache"))
        adm_s = time.time() - t1
        assert len(set(calls_per_batch)) == 1, f"inconsistent velocity calls {set(calls_per_batch)}"
        n_batches = len(calls_per_batch)
        row = {"step": a.step, "set": a.set, "n": a.n, "start": start, "solver": solver, "nominal_nfe": nfe, "cfg": a.cfg,
               "g_low": a.g_low, "g_high": a.g_high, "velocity_calls": calls_per_batch[0],
               "net_evals_per_sample": evals / n_batches, "sampling_s": round(samp_s, 1), "adm_s": round(adm_s, 1),
               "grid": str(grid), "checkpoint_sha256": sha, "status": "ok", **m}
        if solver != "sde" and row["velocity_calls"] != nfe:
            row["status"] = f"nfe_mismatch({row['velocity_calls']})"
        if c_all and a.save_sem:
            Path(a.save_sem).mkdir(parents=True, exist_ok=True)
            np.save(Path(a.save_sem) / f"{tag}.npy", torch.cat(c_all).numpy())
        if c_all:
            st = pc.sem_stats(torch.cat(c_all))
            row.update(gen_sem_rms=st["rms"], gen_sem_pr_rank=st["pr_rank"], gen_sem_entropy_rank=st["entropy_rank"])
        if f_all:
            row.update(diversity(torch.cat(f_all), torch.as_tensor(np.arange(start, start + a.n) % 1000)))
        if clip_all:
            row.update(p31_clipdiv.stats(torch.cat(clip_all), torch.as_tensor(np.arange(start, start + a.n) % 1000)))
        append_row(csv_p, row)
        pc.write_json(d / "result.json", row)
        pc.log(f"[eval DONE] {tag}: FID={m['fid']:.3f} sFID={m['sfid']:.3f} IS={m['is']:.2f} P={m['precision']:.3f} "
               f"R={m['recall']:.3f} calls={row['velocity_calls']} evals/sample={row['net_evals_per_sample']} {samp_s:.0f}s")
        if not a.keep_samples:
            npz.unlink()

    from concurrent.futures import ThreadPoolExecutor
    pool, pending = ThreadPoolExecutor(1), None
    for solver, nfe in todo:
        tag = f"{a.step:07d}_{a.set}{a.n // 1000}k_{solver}{nfe}_cfg{a.cfg:g}"
        d = out / tag
        d.mkdir(parents=True, exist_ok=True)
        vel = pc.Velocity(net, a.cfg, a.g_low, a.g_high)
        raw = d / "samples.npy"
        arr = np.lib.format.open_memmap(raw, mode="w+", dtype="uint8", shape=(a.n, 256, 256, 3))
        c_all, f_all, clip_all = [], [], []
        calls_per_batch, evals = [], 0
        t0 = time.time()
        for i in range(0, a.n, a.batch):
            idx = np.arange(start + i, start + min(i + a.batch, a.n))
            x = pc.per_index_noise(idx, (4, 32, 32), pc.NOISE_SEED).cuda()
            c = pc.per_index_noise(idx, (768,), pc.CLS_NOISE_SEED).cuda()
            y = pc.labels_for(idx).cuda()
            vel.reset()
            if solver == "euler":
                xf, cf, _ = pc.euler(vel, x, c, y, nfe)
            elif solver.startswith("euler_a"):
                xf, cf = pc.euler_async(vel, x, c, y, nfe, a.alpha)
            elif solver == "unipc":
                xf, cf, _ = pc.unipc2(vel, x, c, y, nfe)
            elif solver.startswith("unipc_a"):
                xf, cf, _ = pc.unipc2(vel, x, c, y, nfe, alpha=a.alpha)
            elif solver.startswith("sde_a"):
                xf, cf = pc.sde250_async(vel, reg_sampler, x, c, y, seed=3456789 + int(idx[0]), alpha=a.alpha, steps=nfe)
            elif solver == "sde":
                assert nfe == 250, "original SDE sampler is 250 steps"
                xf, cf = pc.sde250(vel, reg_sampler, x, c, y, seed=3456789 + int(idx[0]))
            else:
                raise ValueError(solver)
            calls_per_batch.append(vel.calls)
            evals += vel.net_evals * 1  # per-sample count (each query evaluates every sample once per half)
            if cf is not None:
                c_all.append(cf.float().cpu())
            ims = []
            for z in xf.split(50):
                with torch.autocast("cuda", dtype=torch.float16):
                    im = ((vae.decode(z.float() / pc.SD_VAE_SCALE).sample.float() + 1) / 2).clamp(0, 1)
                assert torch.isfinite(im).all(), "non-finite decoded image"
                ims.append((im * 255).clamp(0, 255).permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy())
            ims = np.concatenate(ims)
            arr[i:i + len(idx)] = ims
            if enc is not None:
                f_all.append(enc.encode(pc.u8_256_to_224(ims))["frozen"])
            if clip is not None:
                clip_all.append(clip(ims))
            pc.log(f"{tag} {i + len(idx)}/{a.n} calls/batch={vel.calls}")
        samp_s = time.time() - t0
        arr.flush()
        grid = d / "grid.png"
        pc.save_grid(np.asarray(arr[:64]), grid)
        npz = d / "samples.npz"
        np.savez(npz, arr_0=arr, arr_1=(np.arange(start, start + a.n) % 1000))
        del arr
        raw.unlink()
        if pending is not None:
            pending.result()  # at most one evaluation behind; also re-raises its error
        pending = pool.submit(finish, solver, nfe, tag, d, npz, grid, samp_s, calls_per_batch, evals, c_all, f_all, clip_all)
        torch.cuda.empty_cache()
    if pending is not None:
        pending.result()


if __name__ == "__main__":
    main()
