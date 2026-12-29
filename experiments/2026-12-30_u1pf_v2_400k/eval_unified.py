#!/usr/bin/env python3
"""Unified 100% Offline Evaluation Suite for the 2026-12-23 No-L_sem + SC 100K Campaign.

Subcommands:
  fid          Resumable FID/sFID/IS/Precision/Recall + CLIP Vendi/pairdist across:
                 - Euler 2/3/4/5, UniPC-2 5, SDE-250 across alpha in {1,2,4,8}
                 - FID-50K SDE-250 at alpha=1 and dynamic --pick-best-alpha-from <csv>
                 - CFG_c (w in {1.5,2.0,3.0}) vs class-CFG (w in {1.5,2.0,3.0})
                 - gt_corrupted Oracle & Stage 2C via --c0-override (compute_v_cls=False!)
  oracle-prep  Extract c0_real_10k.pt (10,000 x 768, exact per-sample SC) on oracle_bal_10k.pt.
  anatomy      Float64 Sigma_B / Sigma_W / Sigma_tot spectra, lambda_1(Sigma_W), eR_PR/eR_ent,
               WC%, Color/Layout/Texture/VAE4x4/App/Class probes (raw & within-class), AND
               Eigenband probes (top 1-16, mid 17-64, extra 65-128, tail 129-768)!
  cross-ridge  Directional Ridge R^2 (raw & wc), residual eRank & probes, subspace overlap,
               and eigenband transfer across {Run 1, Run 3, CoREG-Full 100K, Run 2, Run 1-XL, Frozen}.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import safetensors.torch  # noqa: F401
import torch
import torch.nn.functional as F

from models_fast import (
    CLS_NOISE_SEED,
    NOISE_SEED,
    SD_VAE_DEC_REPO,
    SD_VAE_DEC_REV,
    SD_VAE_SCALE,
    apply_reference_rms_constraint,
    build_dino_stack,
    build_fast_reg_sit,
    infer_sit_size,
    mean_energy_frac,
    preprocess_u8_to_dino224,
    strip_sd_keys,
)
from p211_samplers import euler_guided_sample, make_guided_vel_fn, sde250_guided_async, unipc2_guided_sample

HERE = Path(__file__).resolve().parent
ADM_RE = {
    "fid": r"(?<!s)FID:\s*([-+0-9.eE]+)",
    "sfid": r"sFID:\s*([-+0-9.eE]+)",
    "is": r"Inception Score:\s*([-+0-9.eE]+)",
    "precision": r"Precision:\s*([-+0-9.eE]+)",
    "recall": r"Recall:\s*([-+0-9.eE]+)",
}
FID_FIELDS = [
    "tag", "step", "n", "solver", "nfe", "alpha", "guidance", "cfg_scale", "head_ema",
    "c0_override", "actual_nfe", "fid", "sfid", "is", "precision", "recall",
    "div_clip_pairdist", "div_clip_vendi", "gen_sem_rms", "gen_sem_erank_pr",
    "sampling_s", "adm_s", "status",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [eval] {msg}", flush=True)


def write_json_atomic(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float))
    os.replace(tmp, p)


def _make_noise(indices: np.ndarray, shape: tuple[int, ...], seed: int, dev: torch.device) -> torch.Tensor:
    return torch.stack([
        torch.randn(shape, generator=torch.Generator().manual_seed(seed + int(i)))
        for i in indices
    ]).to(dev)


_SIT_EVAL_CACHE: dict[tuple[str, int, str, bool, bool], tuple[Any, str, int]] = {}
_VAE_EVAL_CACHE: dict[str, Any] = {}


def _get_cached_sit_for_eval(
    ckpt_path: Path, repa_dir: str, dev: torch.device, head_ema: str, compile_eval: bool, compute_v_cls: bool
):
    do_compile = bool(compile_eval and dev.type == "cuda" and os.environ.get("TORCH_COMPILE_DISABLE", "0") != "1")
    key = (str(ckpt_path.resolve()), ckpt_path.stat().st_mtime_ns, head_ema, do_compile, bool(compute_v_cls))
    hit = _SIT_EVAL_CACHE.get(key)
    if hit is not None:
        return hit
    _SIT_EVAL_CACHE.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    model, arch, ck_step = _load_sit_from_ckpt(ckpt_path, repa_dir, dev, head_ema=head_ema)
    if do_compile:
        try:
            model = torch.compile(model)
            log(f"[compile-eval] enabled for {arch}")
        except Exception as e:
            log(f"[compile-eval] skipped ({e})")
    res = (model, arch, ck_step)
    _SIT_EVAL_CACHE[key] = res
    return res


def _get_cached_vae_for_eval(dev: torch.device):
    key = str(dev)
    hit = _VAE_EVAL_CACHE.get(key)
    if hit is not None:
        return hit
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(SD_VAE_DEC_REPO, revision=SD_VAE_DEC_REV, use_safetensors=True).to(dev).eval().requires_grad_(False)
    if dev.type == "cuda":
        vae = vae.to(memory_format=torch.channels_last)
    _VAE_EVAL_CACHE[key] = vae
    return vae


def _load_sit_from_ckpt(ckpt_path: Path, repa_dir: str, dev: torch.device, head_ema: str = "none"):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = strip_sd_keys(ck["ema"] if "ema" in ck else ck["model"])
    arch = infer_sit_size(sd)
    m = build_fast_reg_sit(repa_dir, size=arch).to(dev).eval().requires_grad_(False)
    m.load_state_dict(sd, strict=True)
    if head_ema in ("ema_0999", "ema_09999"):
        key = f"{head_ema}_head"
        if key in ck:
            m.final_linear_cls.load_state_dict(strip_sd_keys(ck[key]), strict=True)
            log(f"Applied {key} from {ckpt_path.name}")
    step = int(ck.get("steps", 0))
    del ck
    return m, arch, step


def _shard_bounds(n: int, num_shards: int, shard_idx: int, batch: int) -> tuple[int, int]:
    assert num_shards >= 1 and 0 <= shard_idx < num_shards
    n_batches = math.ceil(n / batch)
    b0 = (n_batches * shard_idx) // num_shards
    b1 = (n_batches * (shard_idx + 1)) // num_shards
    return min(b0 * batch, n), min(b1 * batch, n)


def _run_adm(adm_python: str, gd_dir: str, adm_dir: str, cache_dir: str, samples_npz: Path | list[Path]) -> dict[str, float]:
    ev_py = str(Path(gd_dir) / "evaluations" / "evaluator.py")
    ref = str(Path(adm_dir) / "VIRTUAL_imagenet256_labeled.npz")
    sample_args = [str(p) for p in samples_npz] if isinstance(samples_npz, list) else [str(samples_npz)]
    sample_label = sample_args[0] if len(sample_args) == 1 else f"{Path(sample_args[0]).name}(+{len(sample_args)-1})"
    env = dict(os.environ)
    if env.get("ADM_LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = env["ADM_LD_LIBRARY_PATH"]
    if env.get("ADM_BACKEND") == "torch":  # same Inception graph in PyTorch; accepts multi-shard --samples directly
        env = dict(os.environ)
        cmd = [sys.executable, str(HERE / "adm_torch.py"), "--model", str(Path(adm_dir).resolve() / "inception-2015-12-05.pt"),
               "--ref", ref, "--samples", *sample_args, "--ref-cache", str(Path(cache_dir) / "ref_pool_torch.npy"), "--adm-print"]
    else:
        assert len(sample_args) == 1, "TF adm_cached.py expects a single merged .npz file"
        cmd = [adm_python, str(HERE / "adm_cached.py"), ev_py, ref, sample_args[0], cache_dir]
    p = subprocess.run(cmd, cwd=adm_dir, capture_output=True, text=True, env=env)
    out = p.stdout + "\n" + p.stderr
    cuda_markers = ("CUDA_ERROR", "Failed to launch", "CUDNN", "cublas")
    if p.returncode != 0 and env.get("CUDA_VISIBLE_DEVICES") != "" and any(m in out for m in cuda_markers):
        log(f"[warn] GPU ADM failed with CUDA error; retrying on CPU with fcntl lock: {sample_label}")
        cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        lock_p = Path(cache_dir) / ".adm_cpu.lock"
        with open(lock_p, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                p = subprocess.run(cmd, cwd=adm_dir, capture_output=True, text=True, env=cpu_env)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        out = p.stdout + "\n" + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"ADM failed rc={p.returncode}: {out[-2000:]}")
    res: dict[str, float] = {}
    for k, rx in ADM_RE.items():
        m = re.findall(rx, out)
        res[k] = float(m[-1]) if m else float("nan")
    return res


def _clip_diversity(arr_u8: np.ndarray, y: np.ndarray, dev: torch.device) -> dict[str, float]:
    import timm
    clip_m = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True).to(dev).eval().requires_grad_(False)
    cfg = timm.data.resolve_model_data_config(clip_m)
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    feats_l = []
    with torch.no_grad():
        for i in range(0, len(arr_u8), 250):
            x = torch.as_tensor(arr_u8[i:i + 250], device=dev).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                feats_l.append(clip_m((x - mean) / std).float())
    f = F.normalize(torch.cat(feats_l, 0), dim=1).cpu().double()
    del clip_m
    torch.cuda.empty_cache()
    yt = torch.as_tensor(y, dtype=torch.long)
    dists, vendis = [], []
    for k in yt.unique():
        g = f[yt == k]
        n = len(g)
        if n < 3:
            continue
        K = g @ g.T
        dists.append(float((n * n - K.sum()) / (n * n - n)))
        ev = torch.linalg.eigvalsh(K / n).clamp_min(1e-12)
        vendis.append(float(torch.exp(-(ev * ev.log()).sum())))
    return {
        "div_clip_pairdist": round(float(np.mean(dists)), 5) if dists else float("nan"),
        "div_clip_vendi": round(float(np.mean(vendis)), 4) if vendis else float("nan"),
    }


def _row_key(r: dict[str, Any]) -> tuple:
    return (
        str(r["tag"]), int(r["n"]), str(r["solver"]), int(r["nfe"]),
        round(float(r["alpha"]), 4), str(r["guidance"]), round(float(r["cfg_scale"]), 4),
        str(r.get("head_ema", "none")), str(r.get("c0_override", "")),
    )


def _load_done_keys(csv_p: Path) -> set[tuple]:
    if not csv_p.is_file():
        return set()
    with open(csv_p) as f:
        return {_row_key(r) for r in csv.DictReader(f) if r.get("status") == "ok"}


def _pick_best_alpha(csv_p: Path, solver: str, nfe: int) -> float | None:
    if not csv_p.is_file():
        return None
    best_a, best_f = None, float("inf")
    with open(csv_p) as f:
        for r in csv.DictReader(f):
            if r.get("status") == "ok" and r["solver"] == solver and int(r["nfe"]) == nfe and r["guidance"] == "none" and int(r["n"]) >= 200:
                fv = float(r["fid"])
                if math.isfinite(fv) and fv < best_f:
                    best_f = fv
                    best_a = float(r["alpha"])
    return best_a


def cmd_fid(a: argparse.Namespace) -> None:
    csv_p = Path(a.csv)
    alpha = float(a.alpha)
    if a.pick_best_alpha_from:
        ba = _pick_best_alpha(Path(a.pick_best_alpha_from), a.pick_solver, a.pick_nfe)
        if ba is None:
            raise RuntimeError(f"Could not find completed {a.pick_solver}:{a.pick_nfe} rows in {a.pick_best_alpha_from}")
        if abs(ba - 1.0) < 1e-6 and a.skip_if_alpha_is_one:
            log(f"[skip] best alpha for {a.pick_solver}:{a.pick_nfe} is already 1.0; skipping duplicate 50K run.")
            return
        alpha = ba
        log(f"[best-alpha] selected alpha={alpha:g} from {a.pick_best_alpha_from}")

    done = _load_done_keys(csv_p)
    ov_label = Path(a.c0_override).name if a.c0_override else ""
    cfgs = [(c.split(":")[0].strip(), int(c.split(":")[1].strip())) for c in a.configs.split(",") if c.strip()]
    todo = [
        (sv, nfe) for sv, nfe in cfgs
        if _row_key(dict(tag=a.tag, n=a.n, solver=sv, nfe=nfe, alpha=alpha, guidance=a.guidance, cfg_scale=a.cfg_scale, head_ema=a.head_ema, c0_override=ov_label)) not in done
    ]
    if not todo:
        log(f"[skip] all configs already complete for {a.tag} alpha={alpha:g} {a.guidance} w={a.cfg_scale}")
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = out_dir / "shards"
    batch = int(a.batch)

    if a.merge_shards > 0:
        all_y = np.arange(a.n, dtype=np.int64) % 1000
        for sv, nfe in todo:
            stem = f"{a.tag}_{sv}{nfe}_a{alpha:g}_{a.guidance}_w{a.cfg_scale:g}_n{a.n}"
            shard_paths = [shard_dir / f"{stem}_s{k}of{a.merge_shards}.npz" for k in range(a.merge_shards)]
            missing = [str(sp) for sp in shard_paths if not sp.is_file()]
            if missing:
                raise FileNotFoundError(f"Missing shards for {stem}: {missing}")
            direct_torch_shards = (
                os.environ.get("ADM_BACKEND") == "torch" and (not a.clip_div) and (not a.keep_samples)
            )
            img_parts: list[np.ndarray] = []
            c_parts: list[np.ndarray] = []
            sampling_s_list: list[float] = []
            ck_step = 0
            actual_nfe = 0
            for k, sp in enumerate(shard_paths):
                with np.load(sp) as z:
                    if not direct_torch_shards:
                        img_parts.append(z["arr_0"])
                    c_parts.append(z["c"])
                    sampling_s_list.append(float(z["sampling_s"]))
                    if k == 0:
                        ck_step = int(z["step"])
                        actual_nfe = int(z["actual_nfe"])
            c_np = np.concatenate(c_parts, axis=0)
            assert len(c_np) == a.n, f"Merged shard sample count {len(c_np)} != n={a.n}"
            sampling_s = max(sampling_s_list) if sampling_s_list else 0.0
            c_cat = torch.from_numpy(c_np).double()
            cc = c_cat - c_cat.mean(0, keepdim=True)
            ev = torch.linalg.eigvalsh(cc.T @ cc / max(len(c_cat) - 1, 1)).clamp_min(0.0)
            sem_rms = float(c_cat.pow(2).mean().sqrt().item())
            sem_pr = float(ev.sum() ** 2 / ev.pow(2).sum().clamp_min(1e-12))

            if direct_torch_shards:
                t_adm = time.time()
                adm_res = _run_adm(a.adm_python, a.gd_dir, a.adm_dir, a.adm_cache, shard_paths)
                adm_s = time.time() - t_adm
                for sp in shard_paths:
                    sp.unlink(missing_ok=True)
                all_imgs = None
            else:
                all_imgs = np.concatenate(img_parts, axis=0)
                assert len(all_imgs) == a.n, f"Merged shard image count {len(all_imgs)} != n={a.n}"
                npz_p = out_dir / f"{stem}.npz"
                np.savez(npz_p, arr_0=all_imgs)
                t_adm = time.time()
                adm_res = _run_adm(a.adm_python, a.gd_dir, a.adm_dir, a.adm_cache, npz_p)
                adm_s = time.time() - t_adm
                if not a.keep_samples:
                    npz_p.unlink(missing_ok=True)
                    for sp in shard_paths:
                        sp.unlink(missing_ok=True)

            clip_res = _clip_diversity(all_imgs, all_y, dev) if a.clip_div else {"div_clip_pairdist": "", "div_clip_vendi": ""}
            row = {
                "tag": a.tag, "step": ck_step, "n": a.n, "solver": sv, "nfe": nfe, "alpha": alpha,
                "guidance": a.guidance, "cfg_scale": a.cfg_scale, "head_ema": a.head_ema,
                "c0_override": ov_label, "actual_nfe": actual_nfe,
                "fid": round(adm_res["fid"], 4), "sfid": round(adm_res["sfid"], 4), "is": round(adm_res["is"], 4),
                "precision": round(adm_res["precision"], 4), "recall": round(adm_res["recall"], 4),
                "div_clip_pairdist": clip_res["div_clip_pairdist"], "div_clip_vendi": clip_res["div_clip_vendi"],
                "gen_sem_rms": round(sem_rms, 4), "gen_sem_erank_pr": round(sem_pr, 2),
                "sampling_s": round(sampling_s, 1), "adm_s": round(adm_s, 1), "status": "ok",
            }
            csv_p.parent.mkdir(parents=True, exist_ok=True)
            new_f = not csv_p.is_file()
            with open(csv_p, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FID_FIELDS)
                if new_f:
                    w.writeheader()
                w.writerow(row)
            log(f"  [merge {a.merge_shards}] {a.tag} {sv}:{nfe} a={alpha:g} {a.guidance}(w={a.cfg_scale:g}) n={a.n} -> FID={row['fid']:.2f} sFID={row['sfid']:.2f} P={row['precision']:.3f} R={row['recall']:.3f} Vendi={row['div_clip_vendi']}")
        return

    c0_ov_all = None
    if a.c0_override:
        blob = torch.load(a.c0_override, map_location="cpu", weights_only=True)
        c0_ov_all = blob["c0"].float()
        assert len(c0_ov_all) >= a.n, f"c0_override has {len(c0_ov_all)} < n={a.n}"
    compute_v_cls = c0_ov_all is None
    model, arch, ck_step = _get_cached_sit_for_eval(
        Path(a.checkpoint), a.repa_dir, dev, head_ema=a.head_ema, compile_eval=a.compile_eval, compute_v_cls=compute_v_cls
    )
    vel_pair = make_guided_vel_fn(model, dev, compute_v_cls=compute_v_cls)

    vae = _get_cached_vae_for_eval(dev)
    vae_bs = 250 if (dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 75 * 1024**3) else 50

    if arch == "XL" and batch > 250:
        batch = 250

    if a.shard_idx >= 0:
        shard_dir.mkdir(parents=True, exist_ok=True)
        start_i, end_i = _shard_bounds(a.n, a.num_shards, a.shard_idx, batch)
        all_y = np.arange(a.n, dtype=np.int64) % 1000
        for sv, nfe in todo:
            stem = f"{a.tag}_{sv}{nfe}_a{alpha:g}_{a.guidance}_w{a.cfg_scale:g}_n{a.n}"
            shard_p = shard_dir / f"{stem}_s{a.shard_idx}of{a.num_shards}.npz"
            if shard_p.is_file():
                log(f"[skip] shard exists: {shard_p.name}")
                continue
            t0 = time.time()
            n_local = end_i - start_i
            shard_imgs = np.empty((n_local, 256, 256, 3), dtype=np.uint8)
            all_c: list[torch.Tensor] = []
            actual_nfe = 0
            for i0 in range(start_i, end_i, batch):
                i1 = min(i0 + batch, end_i)
                idx = np.arange(i0, i1, dtype=np.int64)
                x0 = _make_noise(idx, (4, 32, 32), NOISE_SEED, dev)
                c0 = _make_noise(idx, (768,), CLS_NOISE_SEED, dev)
                yb = torch.from_numpy(all_y[i0:i1]).to(dev, dtype=torch.long)
                ovb = c0_ov_all[i0:i1].to(dev) if c0_ov_all is not None else None
                if sv == "euler":
                    xo, co, n_c = euler_guided_sample(vel_pair, x0, c0, yb, nfe, alpha, a.guidance, a.cfg_scale, c0_override=ovb, cfg_tmax=a.cfg_tmax)
                elif sv == "unipc":
                    xo, co, n_c = unipc2_guided_sample(vel_pair, x0, c0, yb, nfe, alpha, a.guidance, a.cfg_scale, c0_override=ovb)
                elif sv == "sde":
                    xo, co, n_c = sde250_guided_async(vel_pair, x0, c0, yb, 3_456_789 + int(idx[0]), alpha, nfe, a.guidance, a.cfg_scale, c0_override=ovb, cfg_tmax=a.cfg_tmax)
                else:
                    raise ValueError(f"Unknown solver: {sv}")
                actual_nfe = n_c
                all_c.append(co.float().cpu())
                with torch.no_grad():
                    for b0 in range(0, len(xo), vae_bs):
                        b1 = min(b0 + vae_bs, len(xo))
                        z_in = xo[b0:b1].float() / SD_VAE_SCALE
                        if dev.type == "cuda":
                            z_in = z_in.to(memory_format=torch.channels_last)
                        with torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                            im = vae.decode(z_in).sample
                        im = ((im.float() + 1.0) * 127.5).clamp(0.0, 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                        shard_imgs[(i0 - start_i) + b0:(i0 - start_i) + b1] = im
            sampling_s = time.time() - t0
            c_shard = torch.cat(all_c, 0).numpy().astype(np.float32) if all_c else np.empty((0, 768), dtype=np.float32)
            tmp = shard_p.with_name(f".{shard_p.name}.{os.getpid()}.tmp.npz")
            np.savez(
                tmp,
                arr_0=shard_imgs,
                c=c_shard,
                step=np.int64(ck_step),
                actual_nfe=np.int64(actual_nfe),
                sampling_s=np.float64(sampling_s),
            )
            os.replace(tmp, shard_p)
            log(f"  [shard {a.shard_idx}/{a.num_shards}] {stem} [{start_i}:{end_i}] ({n_local} imgs) in {sampling_s:.1f}s")
        return

    for sv, nfe in todo:
        t0 = time.time()
        all_imgs = np.empty((a.n, 256, 256, 3), dtype=np.uint8)
        all_y = np.arange(a.n, dtype=np.int64) % 1000
        all_c: list[torch.Tensor] = []
        actual_nfe = 0
        for i0 in range(0, a.n, batch):
            i1 = min(i0 + batch, a.n)
            idx = np.arange(i0, i1, dtype=np.int64)
            x0 = _make_noise(idx, (4, 32, 32), NOISE_SEED, dev)
            c0 = _make_noise(idx, (768,), CLS_NOISE_SEED, dev)
            yb = torch.from_numpy(all_y[i0:i1]).to(dev, dtype=torch.long)
            ovb = c0_ov_all[i0:i1].to(dev) if c0_ov_all is not None else None
            if sv == "euler":
                xo, co, n_c = euler_guided_sample(vel_pair, x0, c0, yb, nfe, alpha, a.guidance, a.cfg_scale, c0_override=ovb, cfg_tmax=a.cfg_tmax)
            elif sv == "unipc":
                xo, co, n_c = unipc2_guided_sample(vel_pair, x0, c0, yb, nfe, alpha, a.guidance, a.cfg_scale, c0_override=ovb)
            elif sv == "sde":
                xo, co, n_c = sde250_guided_async(vel_pair, x0, c0, yb, 3_456_789 + int(idx[0]), alpha, nfe, a.guidance, a.cfg_scale, c0_override=ovb, cfg_tmax=a.cfg_tmax)
            else:
                raise ValueError(f"Unknown solver: {sv}")
            actual_nfe = n_c
            all_c.append(co.float().cpu())
            # Decode SD-VAE in fp16
            with torch.no_grad():
                for b0 in range(0, len(xo), vae_bs):
                    b1 = min(b0 + vae_bs, len(xo))
                    z_in = xo[b0:b1].float() / SD_VAE_SCALE
                    if dev.type == "cuda":
                        z_in = z_in.to(memory_format=torch.channels_last)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                        im = vae.decode(z_in).sample
                    im = ((im.float() + 1.0) * 127.5).clamp(0.0, 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                    all_imgs[i0 + b0:i0 + b1] = im
        sampling_s = time.time() - t0
        c_cat = torch.cat(all_c, 0).double()
        cc = c_cat - c_cat.mean(0, keepdim=True)
        ev = torch.linalg.eigvalsh(cc.T @ cc / max(len(c_cat) - 1, 1)).clamp_min(0.0)
        sem_rms = float(c_cat.pow(2).mean().sqrt().item())
        sem_pr = float(ev.sum() ** 2 / ev.pow(2).sum().clamp_min(1e-12))

        npz_p = out_dir / f"{a.tag}_{sv}{nfe}_a{alpha:g}_{a.guidance}_w{a.cfg_scale:g}_n{a.n}.npz"
        np.savez(npz_p, arr_0=all_imgs)
        t_adm = time.time()
        adm_res = _run_adm(a.adm_python, a.gd_dir, a.adm_dir, a.adm_cache, npz_p)
        adm_s = time.time() - t_adm
        if not a.keep_samples:
            npz_p.unlink(missing_ok=True)

        clip_res = _clip_diversity(all_imgs, all_y, dev) if a.clip_div else {"div_clip_pairdist": "", "div_clip_vendi": ""}
        row = {
            "tag": a.tag, "step": ck_step, "n": a.n, "solver": sv, "nfe": nfe, "alpha": alpha,
            "guidance": a.guidance, "cfg_scale": a.cfg_scale, "head_ema": a.head_ema,
            "c0_override": ov_label, "actual_nfe": actual_nfe,
            "fid": round(adm_res["fid"], 4), "sfid": round(adm_res["sfid"], 4), "is": round(adm_res["is"], 4),
            "precision": round(adm_res["precision"], 4), "recall": round(adm_res["recall"], 4),
            "div_clip_pairdist": clip_res["div_clip_pairdist"], "div_clip_vendi": clip_res["div_clip_vendi"],
            "gen_sem_rms": round(sem_rms, 4), "gen_sem_erank_pr": round(sem_pr, 2),
            "sampling_s": round(sampling_s, 1), "adm_s": round(adm_s, 1), "status": "ok",
        }
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        new_f = not csv_p.is_file()
        with open(csv_p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FID_FIELDS)
            if new_f:
                w.writeheader()
            w.writerow(row)
        log(f"  {a.tag} {sv}:{nfe} a={alpha:g} {a.guidance}(w={a.cfg_scale:g}) n={a.n} -> FID={row['fid']:.2f} sFID={row['sfid']:.2f} P={row['precision']:.3f} R={row['recall']:.3f} Vendi={row['div_clip_vendi']}")


# ---------------------------------------------------------------------------
# Oracle extraction (gt_corrupted Stage 1 100K)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _extract_evolved_c0(ckpt_path: Path | None, imgs_224_u8: torch.Tensor, dev: torch.device, sc: bool = True, bs: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (endpoint_c0, frozen_c0) on CPU float32 for any checkpoint (or None for frozen DINOv2)."""
    dino_early, repa_tail, vreg_tail, dm, ds = build_dino_stack(dev)
    if ckpt_path is not None:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if "vreg_tail" in ck and ck["vreg_tail"] is not None:
            vreg_tail.load_state_dict(strip_sd_keys(ck["vreg_tail"]), strict=True)
        del ck
    vreg_tail.eval().requires_grad_(False)
    ep_l, fr_l = [], []
    for i0 in range(0, len(imgs_224_u8), bs):
        xb = imgs_224_u8[i0:i0 + bs].to(dev)
        inp = preprocess_u8_to_dino224(xb, dm, ds)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h7 = dino_early(inp)
            rf, _ = repa_tail(h7)
            u_c, _ = vreg_tail(h7) if ckpt_path is not None else (rf, None)
        rf_f, u_f = rf.float(), u_c.float()
        if ckpt_path is not None and sc:
            mu_f, _, _ = apply_reference_rms_constraint(u_f, rf_f, eps=1e-6)
        else:
            mu_f = u_f
        ep_l.append(mu_f.cpu())
        fr_l.append(rf_f.cpu())
    del dino_early, repa_tail, vreg_tail
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(ep_l, 0), torch.cat(fr_l, 0)


def cmd_oracle_prep(a: argparse.Namespace) -> None:
    out_p = Path(a.out)
    if out_p.is_file():
        log(f"[skip] oracle cache exists: {out_p}")
        return
    eval_dir = Path(a.eval_dir)
    ext_val = eval_dir / "in1k_val_10k_bal.pt"
    src_p = ext_val if ext_val.is_file() else (eval_dir / "oracle_bal_10k.pt")
    blob = torch.load(str(src_p), map_location="cpu", weights_only=True)
    imgs, y = blob["rgb224_u8"], blob["y"].long()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c0, _ = _extract_evolved_c0(Path(a.checkpoint), imgs, dev, sc=not a.no_sc)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"c0": c0, "y": y, "source": str(src_p.name), "sc": not a.no_sc}, out_p)
    log(f"[oracle-prep] wrote {out_p} shape={tuple(c0.shape)} src={src_p.name}")


# ---------------------------------------------------------------------------
# Pure-PyTorch Spectral Anatomy, Image Probes, Eigenbands & Cross-Ridge R^2
# ---------------------------------------------------------------------------
def _compute_image_targets(imgs_256_hwc_u8: np.ndarray) -> dict[str, np.ndarray]:
    """Color (30d) + 4x4 Layout (48d) + Texture (32d) + App (110d) — exact P15 parity."""
    x = imgs_256_hwc_u8.astype(np.float32) / 255.0
    N = len(x)
    rgb_mean = x.mean(axis=(1, 2))
    rgb_std = x.std(axis=(1, 2))
    edges = np.linspace(0.0, 1.0, 9)
    hists = [np.stack([np.histogram(x[i, :, :, c], bins=edges)[0] for i in range(N)], 0).astype(np.float32) / (256 * 256) for c in range(3)]
    color = np.concatenate([rgb_mean, rgb_std] + hists, axis=1)
    layout = x.reshape(N, 4, 64, 4, 64, 3).mean(axis=(2, 4)).reshape(N, 48)
    gray = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    gx = np.abs(np.diff(gray, axis=2, prepend=gray[:, :, :1]))
    gy = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1, :]))
    gm = np.sqrt(gx * gx + gy * gy)
    texture = np.concatenate([gm.reshape(N, 4, 64, 4, 64).mean((2, 4)).reshape(N, 16), gm.reshape(N, 4, 64, 4, 64).std((2, 4)).reshape(N, 16)], axis=1)
    app = np.concatenate([color, layout, texture], axis=1)
    return {"color": color, "layout": layout, "texture": texture, "app": app}


def _safe_r2(yt: torch.Tensor, yp: torch.Tensor) -> float:
    num = float(((yt - yp) ** 2).sum().item())
    den = float(((yt - yt.mean(0, keepdim=True)) ** 2).sum().item())
    return float(1.0 - num / den) if den > 1e-12 else 0.0


def ridge_cv(
    X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, Y_te: np.ndarray,
    lambdas: tuple[float, ...] = (1e-1, 1.0, 10.0, 100.0, 1000.0),
    return_resid: bool = False,
) -> dict[str, Any]:
    Xt = torch.as_tensor(X_tr, dtype=torch.float64)
    Yt = torch.as_tensor(Y_tr, dtype=torch.float64)
    Xe = torch.as_tensor(X_te, dtype=torch.float64)
    Ye = torch.as_tensor(Y_te, dtype=torch.float64)
    mu_x = Xt.mean(0, keepdim=True)
    sd_x = Xt.std(0, keepdim=True).clamp_min(1e-6)
    mu_y = Yt.mean(0, keepdim=True)
    Xtn, Xen = (Xt - mu_x) / sd_x, (Xe - mu_x) / sd_x
    Ytn, Yen = Yt - mu_y, Ye - mu_y

    # 3-fold inner CV for lambda selection using dual/primal automatically
    N, D = Xtn.shape
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(42))
    folds = torch.chunk(perm, 3)
    best_l, best_s = lambdas[0], -1e9
    for lam in lambdas:
        r2s = []
        for fi in range(3):
            va_i = folds[fi]
            tr_i = torch.cat([folds[j] for j in range(3) if j != fi])
            Xa, Ya, Xv, Yv = Xtn[tr_i], Ytn[tr_i], Xtn[va_i], Ytn[va_i]
            if len(Xa) >= D:
                A = Xa.T @ Xa + lam * torch.eye(D, dtype=torch.float64)
                W = torch.linalg.solve(A, Xa.T @ Ya)
                Yp = Xv @ W
            else:
                K = Xa @ Xa.T + lam * torch.eye(len(Xa), dtype=torch.float64)
                Al = torch.linalg.solve(K, Ya)
                Yp = (Xv @ Xa.T) @ Al
            r2s.append(_safe_r2(Yv, Yp))
        sc = float(np.mean(r2s))
        if sc > best_s:
            best_s, best_l = sc, lam
    if N >= D:
        A = Xtn.T @ Xtn + best_l * torch.eye(D, dtype=torch.float64)
        W = torch.linalg.solve(A, Xtn.T @ Ytn)
        Yhat_tr, Yhat_te = Xtn @ W, Xen @ W
    else:
        K = Xtn @ Xtn.T + best_l * torch.eye(N, dtype=torch.float64)
        Al = torch.linalg.solve(K, Ytn)
        Yhat_tr, Yhat_te = (Xtn @ Xtn.T) @ Al, (Xen @ Xtn.T) @ Al
    r2 = _safe_r2(Yen, Yhat_te)
    out: dict[str, Any] = {"r2": round(r2, 5), "res_frac": round(1.0 - r2, 5), "lambda": best_l}
    if return_resid:
        out["resid_tr"] = (Ytn - Yhat_tr).float().numpy()
        out["resid_te"] = (Yen - Yhat_te).float().numpy()
    return out


def _linear_cls_acc(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=0).fit(sc.transform(X_tr), y_tr)
    return float((clf.predict(sc.transform(X_te)) == y_te).mean())


def _probe_suite(X_tr, X_te, y_tr, y_te, targets_tr, targets_te, include_class: bool = True) -> dict[str, float]:
    out: dict[str, float] = {}
    classes = np.unique(y_tr)
    mu_x = np.stack([X_tr[y_tr == c].mean(0) for c in classes], 0)
    idx_map = {int(c): i for i, c in enumerate(classes)}
    tr_ix = np.array([idx_map[int(c)] for c in y_tr])
    te_ix = np.array([idx_map[int(c)] for c in y_te])
    Xw_tr = X_tr - mu_x[tr_ix]
    Xw_te = X_te - mu_x[te_ix]
    for k in targets_tr:
        t_tr, t_te = targets_tr[k], targets_te[k]
        out[f"{k}_raw_r2"] = ridge_cv(X_tr, t_tr, X_te, t_te)["r2"]
        mu_t = np.stack([t_tr[y_tr == c].mean(0) for c in classes], 0)
        out[f"{k}_wc_r2"] = ridge_cv(Xw_tr, t_tr - mu_t[tr_ix], Xw_te, t_te - mu_t[te_ix])["r2"]
    if include_class:
        out["cls_lin"] = round(_linear_cls_acc(X_tr, y_tr, X_te, y_te), 4)
    return out


def _anova_and_spectra(C_np: np.ndarray, Y_np: np.ndarray) -> dict[str, Any]:
    X = C_np.astype(np.float64)
    Y = Y_np.astype(np.int64)
    N, D = X.shape
    mu_g = X.mean(0, keepdims=True)
    tot_e = float(np.mean(np.sum(X * X, axis=1)))
    mean_e = float(np.sum(mu_g * mu_g))
    classes, counts = np.unique(Y, return_counts=True)
    K = len(classes)
    ns = counts.astype(np.float64)
    n0 = (N - float(np.sum(ns * ns)) / max(N, 1)) / max(K - 1, 1)
    res_l, means_l, dof_w = [], [], 0
    for c in classes:
        Xc = X[Y == c]
        mc = Xc.mean(0)
        means_l.append(mc)
        if len(Xc) >= 2:
            res_l.append(Xc - mc[None, :])
            dof_w += len(Xc) - 1
    R = np.concatenate(res_l, 0)
    M = np.stack(means_l, 0)

    def _eigh(mat: np.ndarray):
        mat = 0.5 * (mat + mat.T)
        ev, V = np.linalg.eigh(mat)
        ev = np.maximum(ev[::-1], 0.0)
        V = V[:, ::-1]
        tr = float(ev.sum())
        er_pr = (tr * tr / max(float((ev * ev).sum()), 1e-30)) if tr > 1e-15 else 0.0
        p = ev / max(tr, 1e-30)
        pz = p[p > 1e-15]
        er_ent = float(np.exp(-np.sum(pz * np.log(pz)))) if len(pz) else 0.0
        top = {str(k): round(float(ev[:k].sum() / max(tr, 1e-30)), 5) for k in (1, 4, 16, 32, 64, 128)}
        return ev, V, tr, er_pr, er_ent, top

    Sw = (R.T @ R) / max(dof_w, 1)
    ew, Vw, tr_w, er_pr_w, er_ent_w, top_w = _eigh(Sw)
    Mc = (M - mu_g) * np.sqrt(ns)[:, None]
    MSB = (Mc.T @ Mc) / max(K - 1, 1)
    Sb = (MSB - Sw) / max(n0, 1e-12)
    eb, _, tr_b_clip, er_pr_b, er_ent_b, top_b = _eigh(Sb)
    tr_b = float(np.trace(Sb))
    Xc = X - mu_g
    Stot = (Xc.T @ Xc) / max(N - 1, 1)
    etot, _, tr_t, er_pr_t, er_ent_t, top_t = _eigh(Stot)

    def _gauss_ret(eigs, nfe, alpha):
        tr = float(eigs.sum())
        if tr <= 1e-30:
            return 0.0
        ts = np.linspace(1.0, 0.0, nfe + 1, dtype=np.float64)
        ss = ts if alpha == 1.0 else ts / (alpha + (1.0 - alpha) * ts)
        g = np.ones_like(eigs)
        for k in range(nfe):
            s, sn = ss[k], ss[k + 1]
            av = (s - (1.0 - s) * eigs) / np.maximum(((1.0 - s) ** 2) * eigs + s * s, 1e-30)
            g *= 1.0 + (sn - s) * av
        return float(np.sum(g * g * eigs) / tr)

    return {
        "stats": {
            "n": N, "k": K,
            "rms": round(math.sqrt(max(tot_e / D, 0.0)), 5),
            "crms": round(math.sqrt(max((tot_e - mean_e) / D, 0.0)), 5),
            "mEf": round(mean_e / max(tot_e, 1e-12), 5),
            "wc_frac": round(tr_w / max(tr_w + max(tr_b, 0.0), 1e-12), 5),
            "sigma_W": {"tr": round(tr_w, 3), "lambda1": round(float(ew[0]), 4), "eR_PR": round(er_pr_w, 2), "eR_ent": round(er_ent_w, 2), "top_k": top_w},
            "sigma_B": {"tr_unbiased": round(tr_b, 3), "tr_clip": round(tr_b_clip, 3), "lambda1": round(float(eb[0]), 4), "eR_PR": round(er_pr_b, 2), "eR_ent": round(er_ent_b, 2), "top_k": top_b},
            "sigma_tot": {"tr": round(tr_t, 3), "lambda1": round(float(etot[0]), 4), "eR_PR": round(er_pr_t, 2), "eR_ent": round(er_ent_t, 2), "top_k": top_t},
            "gauss_ret": {f"e{n}_a{a:g}": round(_gauss_ret(ew, n, a), 5) for n in (5, 250) for a in (1.0, 2.0, 4.0, 8.0)},
        },
        "Vw": Vw, "ew": ew, "eb": eb, "etot": etot,
    }


def _stratified_split(y: np.ndarray, n_train_per_cls: int):
    tr, te = [], []
    for c in np.unique(y):
        ii = np.where(y == c)[0]
        tr.append(ii[:n_train_per_cls])
        te.append(ii[n_train_per_cls:])
    return np.concatenate(tr), np.concatenate(te)


def cmd_anatomy(a: argparse.Namespace) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir = Path(a.eval_dir)
    bal5 = torch.load(eval_dir / "in1k_bal_5k.pt", map_location="cpu", weights_only=True)
    imgs224 = bal5["rgb224_u8"]
    imgs256 = bal5["rgb256_u8"].numpy()
    vae4x4 = bal5["vae4x4"].numpy()
    y5 = bal5["y"].numpy()
    targets = _compute_image_targets(imgs256)
    targets["vae4x4"] = vae4x4

    ckpt_p = None if a.checkpoint == "frozen" else Path(a.checkpoint)
    E_t, F_t = _extract_evolved_c0(ckpt_p, imgs224, dev, sc=not a.no_sc)
    E = E_t.numpy()
    F_np = F_t.numpy()
    cos_f = float(F.cosine_similarity(E_t, F_t, dim=-1).mean().item())

    an = _anova_and_spectra(E, y5)
    tr_i, te_i = _stratified_split(y5, 3)
    t_tr = {k: v[tr_i] for k, v in targets.items()}
    t_te = {k: v[te_i] for k, v in targets.items()}
    probes = _probe_suite(E[tr_i], E[te_i], y5[tr_i], y5[te_i], t_tr, t_te, include_class=True)

    # Eigenband probes (top 1-16, mid 17-64, extra 65-128, tail 129-768) in Sigma_W basis!
    Z_tr, Z_te = E[tr_i] @ an["Vw"], E[te_i] @ an["Vw"]
    tot_ew = float(an["ew"].sum())
    eigenbands: dict[str, Any] = {}
    for bname, s0, s1 in [("top_1_16", 0, 16), ("mid_17_64", 16, 64), ("extra_65_128", 64, 128), ("tail_129_768", 128, 768)]:
        bp = _probe_suite(Z_tr[:, s0:s1], Z_te[:, s0:s1], y5[tr_i], y5[te_i], t_tr, t_te, include_class=True)
        bp["wc_var_frac"] = round(float(an["ew"][s0:s1].sum() / max(tot_ew, 1e-12)), 4)
        eigenbands[bname] = bp

    res = {
        "label": a.label, "checkpoint": a.checkpoint, "sc": not a.no_sc,
        "cos_to_frozen": round(cos_f, 5), "stats": an["stats"],
        "probes": probes, "eigenbands": eigenbands,
    }
    write_json_atomic(Path(a.out), res)
    if a.save_emb:
        np.savez_compressed(a.save_emb, emb=E.astype(np.float32), y=y5.astype(np.int64), Vw=an["Vw"].astype(np.float32), ew=an["ew"].astype(np.float32))
    log(f"[anatomy {a.label}] lambda1={an['stats']['sigma_W']['lambda1']:.1f} eR_W={an['stats']['sigma_W']['eR_PR']:.1f}/{an['stats']['sigma_W']['eR_ent']:.1f} mEf={an['stats']['mEf']:.4f} WC%={100*an['stats']['wc_frac']:.1f}% cls={100*probes['cls_lin']:.1f}% tail_cls={100*eigenbands['tail_129_768']['cls_lin']:.1f}%")


def cmd_cross_ridge(a: argparse.Namespace) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir = Path(a.eval_dir)
    bal5 = torch.load(eval_dir / "in1k_bal_5k.pt", map_location="cpu", weights_only=True)
    imgs224 = bal5["rgb224_u8"]
    imgs256 = bal5["rgb256_u8"].numpy()
    vae4x4 = bal5["vae4x4"].numpy()
    y5 = bal5["y"].numpy()
    targets = _compute_image_targets(imgs256)
    targets["vae4x4"] = vae4x4
    tr_i, te_i = _stratified_split(y5, 3)
    t_tr = {k: v[tr_i] for k, v in targets.items()}
    t_te = {k: v[te_i] for k, v in targets.items()}

    embs: dict[str, np.ndarray] = {}
    bases: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for spec in a.encoders:
        name, path_s = spec.split("=", 1)
        is_nosc = name.endswith(":nosc")
        clean_name = name[:-5] if is_nosc else name
        ckpt_p = None if path_s == "frozen" else Path(path_s)
        E_t, _ = _extract_evolved_c0(ckpt_p, imgs224, dev, sc=not is_nosc)
        E = E_t.numpy()
        embs[clean_name] = E
        an = _anova_and_spectra(E, y5)
        bases[clean_name] = (an["Vw"], an["ew"])

    names = list(embs.keys())
    directional: dict[str, Any] = {}
    subspace_ov: dict[str, Any] = {}
    band_transfer: dict[str, Any] = {}
    classes = np.unique(y5)
    idx_map = {int(c): i for i, c in enumerate(classes)}
    tr_ix = np.array([idx_map[int(c)] for c in y5[tr_i]])
    te_ix = np.array([idx_map[int(c)] for c in y5[te_i]])

    for src in names:
        for dst in names:
            if src == dst:
                continue
            Xs, Xd = embs[src], embs[dst]
            r_raw = ridge_cv(Xs[tr_i], Xd[tr_i], Xs[te_i], Xd[te_i], return_resid=True)
            mu_s = np.stack([Xs[tr_i][y5[tr_i] == c].mean(0) for c in classes], 0)
            mu_d = np.stack([Xd[tr_i][y5[tr_i] == c].mean(0) for c in classes], 0)
            r_wc = ridge_cv(Xs[tr_i] - mu_s[tr_ix], Xd[tr_i] - mu_d[tr_ix], Xs[te_i] - mu_s[te_ix], Xd[te_i] - mu_d[te_ix])
            res_pr = _probe_suite(r_raw["resid_tr"], r_raw["resid_te"], y5[tr_i], y5[te_i], t_tr, t_te, include_class=True)
            # Eigenband transfer src -> dst basis
            Vd, ed = bases[dst]
            Zd_tr, Zd_te = Xd[tr_i] @ Vd, Xd[te_i] @ Vd
            bt = {}
            for bn, s0, s1 in [("top_1_16", 0, 16), ("mid_17_64", 16, 64), ("extra_65_128", 64, 128), ("tail_129_768", 128, 768)]:
                bt[bn] = ridge_cv(Xs[tr_i], Zd_tr[:, s0:s1], Xs[te_i], Zd_te[:, s0:s1])["r2"]
            key = f"{src}_to_{dst}"
            directional[key] = {"r2_raw": r_raw["r2"], "r2_wc": r_wc["r2"], "resid_probes": res_pr}
            band_transfer[key] = bt
            log(f"  [cross] {key:32s} R2_raw={r_raw['r2']:.4f} R2_wc={r_wc['r2']:.4f} tail={bt['tail_129_768']:.3f}")

    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            V1, V2 = bases[n1][0], bases[n2][0]
            subspace_ov[f"{n1}_vs_{n2}"] = {f"top{k}": round(float(np.sum((V1[:, :k].T @ V2[:, :k]) ** 2) / k), 4) for k in (1, 4, 16, 32, 64, 128)}

    write_json_atomic(Path(a.out), {"encoders": names, "directional": directional, "band_transfer": band_transfer, "subspace_overlap": subspace_ov})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fid")
    pf.add_argument("--checkpoint", required=True)
    pf.add_argument("--tag", required=True)
    pf.add_argument("--configs", required=True)
    pf.add_argument("--n", type=int, default=10_000)
    pf.add_argument("--alpha", type=float, default=1.0)
    pf.add_argument("--pick-best-alpha-from", default="")
    pf.add_argument("--pick-solver", default="sde")
    pf.add_argument("--pick-nfe", type=int, default=250)
    pf.add_argument("--skip-if-alpha-is-one", action="store_true")
    pf.add_argument("--guidance", default="none", choices=("none", "cfg_c", "cfg_y"))
    pf.add_argument("--cfg-scale", type=float, default=1.0)
    pf.add_argument("--cfg-tmax", type=float, default=1.0, help="guide only at t <= this value; put it in --tag, the CSV has no column for it")
    pf.add_argument("--head-ema", default="none", choices=("none", "ema_0999", "ema_09999"))
    pf.add_argument("--c0-override", default="")
    pf.add_argument("--clip-div", action="store_true")
    pf.add_argument("--batch", type=int, default=500)
    pf.add_argument("--shard-idx", type=int, default=-1)
    pf.add_argument("--num-shards", type=int, default=1)
    pf.add_argument("--merge-shards", type=int, default=0)
    pf.add_argument("--compile-eval", action="store_true")
    pf.add_argument("--keep-samples", action="store_true")
    pf.add_argument("--csv", required=True)
    pf.add_argument("--out", required=True)
    pf.add_argument("--repa-dir", required=True)
    pf.add_argument("--gd-dir", required=True)
    pf.add_argument("--adm-dir", required=True)
    pf.add_argument("--adm-cache", required=True)
    pf.add_argument("--adm-python", required=True)

    po = sub.add_parser("oracle-prep")
    po.add_argument("--checkpoint", required=True)
    po.add_argument("--eval-dir", required=True)
    po.add_argument("--out", required=True)
    po.add_argument("--no-sc", action="store_true")

    pa = sub.add_parser("anatomy")
    pa.add_argument("--checkpoint", required=True, help="path or 'frozen'")
    pa.add_argument("--label", required=True)
    pa.add_argument("--eval-dir", required=True)
    pa.add_argument("--out", required=True)
    pa.add_argument("--save-emb", default="")
    pa.add_argument("--no-sc", action="store_true")

    pc = sub.add_parser("cross-ridge")
    pc.add_argument("--encoders", nargs="+", required=True, help="name=ckpt_path (suffix :nosc for raw/non-SC)")
    pc.add_argument("--eval-dir", required=True)
    pc.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    {"fid": cmd_fid, "oracle-prep": cmd_oracle_prep, "anatomy": cmd_anatomy, "cross-ridge": cmd_cross_ridge}[a.cmd](a)


if __name__ == "__main__":
    main()
