#!/usr/bin/env python3
"""Prepare 100% offline evaluation caches inside $EVAL_DIR.

1. Reuses/decodes val_2048_rgb224_u8.pt & in500_rgb224_u8.pt via offline SD-VAE-ft-ema.
2. Builds class-balanced deterministic caches from $DATA_DIR (in1k_wds) for:
   - in1k_bal_5k.pt   : 5/class x 1000 = 5,000 (rgb256_u8, rgb224_u8, vae4x4, y)
   - oracle_bal_10k.pt: 10/class x 1000 = 10,000 ordered y = idx % 1000 (rgb224_u8, y)
     If user places a held-out ImageNet-1K val file at $EVAL_DIR/in1k_val_10k_bal.pt
     (keys: rgb224_u8 [10000,3,224,224] uint8, y [10000] long ordered y=idx%1000), it is used directly.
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
        for src, key, name in (("val_2048_latents.pt", "x0", "val_2048"), ("imagenette500_probe.pt", "z0", "in500"))
        if not (eval_dir / f"{name}_rgb224_u8.pt").is_file()
    ]
    if not todo:
        print("[cache] val_2048 & in500 rgb224 already present", flush=True)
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


def build_wds_balanced_caches(eval_dir: Path, data_dir: Path, seed: int = 20261223) -> None:
    bal5_p = eval_dir / "in1k_bal_5k.pt"
    orc10_p = eval_dir / "oracle_bal_10k.pt"
    ext_val_p = eval_dir / "in1k_val_10k_bal.pt"

    need_bal5 = not bal5_p.is_file()
    need_orc10 = (not orc10_p.is_file()) and (not ext_val_p.is_file())
    if not need_bal5 and not need_orc10:
        src_note = "in1k_val_10k_bal.pt" if ext_val_p.is_file() else "oracle_bal_10k.pt"
        print(f"[cache] in1k_bal_5k.pt & {src_note} already present", flush=True)
        return

    index = np.load(data_dir / "index.npy")
    labels = np.load(data_dir / "labels.npy")
    rng = np.random.default_rng(seed)

    per_cls_5: list[tuple[int, int]] = []   # (dataset_idx, label)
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
        for idx_v in chosen[: min(5, pick_n)]:
            per_cls_5.append((int(idx_v), y))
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
            "lat": np.load(d / "lat.npy", mmap_mode="r"),
            "off": np.load(d / "off.npy"),
            "jpg": np.memmap(d / "jpg.bin", dtype=np.uint8, mode="r"),
        }
        shard_cache[sid] = hit
        if len(shard_cache) > 16:
            shard_cache.popitem(last=False)
        return hit

    def _read_img_and_lat(idx_v: int, need_256: bool, need_lat: bool):
        sid, pos = (int(v) for v in index[idx_v])
        sh = _get_shard(sid)
        a, b = int(sh["off"][pos]), int(sh["off"][pos + 1])
        with PIL.Image.open(io.BytesIO(sh["jpg"][a:b].tobytes())) as im:
            rgb = im.convert("RGB")
            im256 = np.asarray(rgb.resize((256, 256), PIL.Image.BICUBIC) if rgb.size != (256, 256) else rgb, dtype=np.uint8)
            im224 = np.asarray(rgb.resize((224, 224), PIL.Image.BICUBIC) if rgb.size != (224, 224) else rgb, dtype=np.uint8)
        v4 = None
        if need_lat:
            # lat.npy holds SD-VAE moments (8, 32, 32) fp16 (mean=[:4], logvar=[4:]) or (4, 32, 32)
            lat_raw = np.array(sh["lat"][pos], dtype=np.float32)
            z_mean = lat_raw[:4] if lat_raw.shape[0] == 8 else lat_raw
            zt = torch.from_numpy(z_mean * SD_VAE_SCALE).unsqueeze(0)
            v4 = F.adaptive_avg_pool2d(zt, (4, 4)).flatten().numpy().astype(np.float32)
        return (im256 if need_256 else None), im224.transpose(2, 0, 1).copy(), v4

    if need_bal5:
        items_5 = sorted(
            [(int(index[idx_v][0]), int(index[idx_v][1]), out_i, idx_v, y) for out_i, (idx_v, y) in enumerate(per_cls_5)]
        )
        n5 = len(items_5)
        rgb256 = np.empty((n5, 256, 256, 3), dtype=np.uint8)
        rgb224 = np.empty((n5, 3, 224, 224), dtype=np.uint8)
        vae4x4 = np.empty((n5, 64), dtype=np.float32)
        ys = np.empty((n5,), dtype=np.int64)
        for _sid, _pos, out_i, idx_v, y in items_5:
            im256, im224, v4 = _read_img_and_lat(idx_v, need_256=True, need_lat=True)
            rgb256[out_i] = im256
            rgb224[out_i] = im224
            vae4x4[out_i] = v4
            ys[out_i] = y
        _atomic_save(
            {
                "rgb256_u8": torch.from_numpy(rgb256),
                "rgb224_u8": torch.from_numpy(rgb224),
                "vae4x4": torch.from_numpy(vae4x4),
                "y": torch.from_numpy(ys),
                "source": "in1k_wds_bal5k_seed20261223",
            },
            bal5_p,
        )
        print(f"[cache] wrote {bal5_p} ({n5} imgs, 5/class)", flush=True)

    if need_orc10:
        # Strict ordering y = idx % 1000 matching eval_unified.py per-index noise protocol
        items_10 = sorted(
            [(int(index[idx_v][0]), int(index[idx_v][1]), slot * 1000 + y, idx_v, y) for slot, idx_v, y in per_cls_10]
        )
        rgb224_o = np.empty((10_000, 3, 224, 224), dtype=np.uint8)
        ys_o = np.arange(10_000, dtype=np.int64) % 1000
        for _sid, _pos, out_i, idx_v, y in items_10:
            assert out_i % 1000 == y
            _, im224, _ = _read_img_and_lat(idx_v, need_256=False, need_lat=False)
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
        build_wds_balanced_caches(a.eval_dir, a.data_dir)
    print("[cache OK]", flush=True)


if __name__ == "__main__":
    main()
