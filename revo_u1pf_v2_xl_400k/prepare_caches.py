#!/usr/bin/env python3
"""Offline caches in $EVAL_DIR: val_2048_rgb224_u8.pt (validation images) and oracle_bal_10k.pt (10 training images per class, y = index % 1000, for the real-CLS cells).

A file in1k_val_10k_bal.pt with held-out images (rgb224_u8 [10000, 3, 224, 224] uint8, y = index % 1000) is used instead when it is there.
"""
from __future__ import annotations

import argparse
import io
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import PIL.Image
import safetensors.torch  # noqa: F401
import torch
import torch.nn.functional as F

from models_fast import SD_VAE_DEC_REPO, SD_VAE_DEC_REV, SD_VAE_SCALE


def _atomic_save(obj, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, dst)


def decode_eval_latents(eval_dir: Path) -> None:
    todo = [
        (src, key, name)
        for src, key, name in (("val_2048_latents.pt", "x0", "val_2048"),)
        if not (eval_dir / f"{name}_rgb224_u8.pt").is_file()
    ]
    if not todo:
        print("[cache] val_2048 rgb224 already present", flush=True)
        return
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(SD_VAE_DEC_REPO, revision=SD_VAE_DEC_REV, use_safetensors=True).cuda().eval().requires_grad_(False)
    for src, key, name in todo:
        out = []
        with torch.no_grad():
            z_all = torch.load(eval_dir / src, map_location="cpu", weights_only=True)[key].float()
            for zb in z_all.split(32):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    im = ((vae.decode(zb.cuda() / SD_VAE_SCALE).sample.float() + 1.0) / 2.0).clamp(0.0, 1.0)
                im = F.interpolate(im, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                out.append((im * 255.0).round().to(torch.uint8).cpu())
        dst = eval_dir / f"{name}_rgb224_u8.pt"
        _atomic_save(torch.cat(out).contiguous(), dst)
        print(f"[cache] wrote {dst}", flush=True)
    del vae
    torch.cuda.empty_cache()


def build_oracle_cache(eval_dir: Path, data_dir: Path, seed: int = 20261223) -> None:
    orc10_p = eval_dir / "oracle_bal_10k.pt"
    if orc10_p.is_file() or (eval_dir / "in1k_val_10k_bal.pt").is_file():
        print("[cache] real-CLS images already present", flush=True)
        return

    index = np.load(data_dir / "index.npy")
    labels = np.load(data_dir / "labels.npy")
    rng = np.random.default_rng(seed)

    per_cls_10: list[tuple[int, int, int]] = []  # (slot, dataset_idx, label)
    by_cls: list[list[int]] = [[] for _ in range(1000)]
    for i, y in enumerate(labels.tolist()):
        if 0 <= y < 1000:
            by_cls[y].append(i)
    for y in range(1000):
        arr = np.asarray(by_cls[y], dtype=np.int64)
        # Pick deterministically from the tail so indices are maximally consistent & disjoint from step-0 batches
        pick_n = 15 if len(arr) >= 15 else len(arr)
        chosen = rng.choice(arr, size=pick_n, replace=False)
        orc_src = chosen[5:15] if pick_n >= 15 else chosen[: min(10, pick_n)]
        for slot in range(10):
            idx_v = int(orc_src[slot % len(orc_src)])
            per_cls_10.append((slot, idx_v, y))

    # Load all needed items sorted by shard for fast sequential I/O
    shard_cache: OrderedDict[int, dict] = OrderedDict()

    def _get_shard(sid: int) -> dict:
        hit = shard_cache.get(sid)
        if hit is not None:
            shard_cache.move_to_end(sid)
            return hit
        d = data_dir / "shards" / f"{sid:04d}"
        hit = {
            "off": np.load(d / "off.npy"),
            "jpg": np.memmap(d / "jpg.bin", dtype=np.uint8, mode="r"),
        }
        shard_cache[sid] = hit
        if len(shard_cache) > 16:
            shard_cache.popitem(last=False)
        return hit

    def _read_img(idx_v: int):
        sid, pos = (int(v) for v in index[idx_v])
        sh = _get_shard(sid)
        a, b = int(sh["off"][pos]), int(sh["off"][pos + 1])
        with PIL.Image.open(io.BytesIO(sh["jpg"][a:b].tobytes())) as im:
            rgb = im.convert("RGB")
            im224 = np.asarray(rgb.resize((224, 224), PIL.Image.BICUBIC) if rgb.size != (224, 224) else rgb, dtype=np.uint8)
        return im224.transpose(2, 0, 1).copy()

    # Strict ordering y = idx % 1000 matching eval_unified.py per-index noise protocol
    items_10 = sorted(
        [(int(index[idx_v][0]), int(index[idx_v][1]), slot * 1000 + y, idx_v, y) for slot, idx_v, y in per_cls_10]
    )
    rgb224_o = np.empty((10_000, 3, 224, 224), dtype=np.uint8)
    ys_o = np.arange(10_000, dtype=np.int64) % 1000
    for _sid, _pos, out_i, idx_v, y in items_10:
        assert out_i % 1000 == y
        im224 = _read_img(idx_v)
        rgb224_o[out_i] = im224
    _atomic_save(
        {
            "rgb224_u8": torch.from_numpy(rgb224_o),
            "y": torch.from_numpy(ys_o),
            "source": "in1k_wds_oracle_bal10k_seed20261223",
            "note": "Deterministic offline fallback. Drop held-out IN1K val at eval_assets/in1k_val_10k_bal.pt to override.",
        },
        orc10_p,
    )
    print(f"[cache] wrote {orc10_p} (10,000 imgs, ordered y=idx%1000)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--skip-decode", action="store_true")
    a = ap.parse_args()
    a.eval_dir.mkdir(parents=True, exist_ok=True)
    if not a.skip_decode:
        decode_eval_latents(a.eval_dir)
    if a.data_dir is not None and (a.data_dir / "index.npy").is_file():
        build_oracle_cache(a.eval_dir, a.data_dir)
    print("[cache OK]", flush=True)


if __name__ == "__main__":
    main()
