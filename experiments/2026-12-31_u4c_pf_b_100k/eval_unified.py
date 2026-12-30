#!/usr/bin/env python3
"""FID scorer (sharded over GPUs) and real-token extraction. The image model gets clean tokens z (4 x 192, stored flat as 768 numbers) at every step."""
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
    Proj2x2,
    build_dino_stack,
    build_fast_reg_sit,
    infer_sit_size,
    make_z,
    pool_2x2,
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
def _extract_evolved_c0(ckpt_path: Path, imgs_224_u8: torch.Tensor, dev: torch.device, bs: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Real z0 of a checkpoint and its frozen-DINO reference, flat (N, 768) on the CPU."""
    dino_early, repa_tail, vreg_tail, dm, ds = build_dino_stack(dev); ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, mmap=True)
    vreg_tail.load_state_dict(strip_sd_keys(ck["vreg_tail"]), strict=True); vreg_tail.eval().requires_grad_(False); pca = Proj2x2(ck["pca_2x2_192"]).to(dev); z_l, r_l = [], []
    for i0 in range(0, len(imgs_224_u8), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h7 = dino_early(preprocess_u8_to_dino224(imgs_224_u8[i0:i0 + bs].to(dev), dm, ds)); _, hp = repa_tail(h7); u, _ = vreg_tail(h7)
        z, r, _, _ = make_z(pca, u, pool_2x2(hp)); z_l.append(z.cpu()); r_l.append(r.cpu())
    return torch.cat(z_l), torch.cat(r_l)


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
    c0, _ = _extract_evolved_c0(Path(a.checkpoint), imgs, dev)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"c0": c0, "y": y, "source": str(src_p.name)}, out_p)
    log(f"[oracle-prep] wrote {out_p} shape={tuple(c0.shape)} src={src_p.name}")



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

    a = ap.parse_args(argv)
    {"fid": cmd_fid, "oracle-prep": cmd_oracle_prep}[a.cmd](a)


if __name__ == "__main__":
    main()
