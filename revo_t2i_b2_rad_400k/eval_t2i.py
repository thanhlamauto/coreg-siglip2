#!/usr/bin/env python3
"""Multi-GPU sharded evaluation for REVO-T2I-B/2 (ADM FID against BLIP3o-9M ref50k + GenEval).

Subcommands:
  gen-fid    : shard-generate (N, 256, 256, 3) uint8 .npy for one cell
  merge-fid  : merge shard .npy files into one cell .npy
  (scoring is in score_adm.py)
  gen-geneval: shard-generate 553 x 4 GenEval PNG folders matching djghosh13/geneval layout
"""
from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from blip3o_data import Qwen3TextEncoder, SDVAEEncoder
from dino import apply_reference_rms_constraint, build_dino_stack, preprocess_u8_to_dino224, strip_sd_keys
from t2i_model import PriorGate, RevoSiTT2I, UnifiedPrior, sample_cls, sample_img


def _load_ckpt(ckpt_path: Path, dev: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mode = ck.get("mode", "revo")
    is_revo = mode == "revo"
    cfg = ck.get("cfg", {})
    net = RevoSiTT2I(
        encoder_depth=int(cfg.get("encoder_depth", 4)),
        max_text_len=int(cfg.get("max_text_len", 64)),
        use_cls=is_revo,
        qk_norm=bool(cfg.get("qk_norm", False)),
    ).to(dev).eval()
    net.load_state_dict(strip_sd_keys(ck["ema"]))
    prior = None
    vreg = None
    if is_revo:
        gate = PriorGate(d=net.hidden_size, cls_dim=net.cls_dim).to(dev).eval()
        gate.load_state_dict(strip_sd_keys(ck["ema_gate"]))
        prior = UnifiedPrior(net, gate)
        vreg = strip_sd_keys(ck["vreg"])
    return net, prior, vreg, mode, cfg


def _parse_shard(s: str) -> tuple[int, int]:
    a, b = s.split("/")
    return int(a), int(b)


def cmd_gen_fid(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank, world = _parse_shard(args.shard)
    net, prior, vreg_sd, mode, cfg = _load_ckpt(args.ckpt, dev)
    is_revo = mode == "revo"
    text_enc = Qwen3TextEncoder(dev, max_length=int(cfg.get("max_text_len", 64)), dtype=torch.bfloat16)
    vae = SDVAEEncoder(dev, dtype=torch.bfloat16)

    use_oracle = args.cls_src == "real"
    if use_oracle:
        assert is_revo and args.ref_imgs is not None
        early, repa_tail, vreg, dm, ds = build_dino_stack(dev, num_unfrozen=4)
        vreg.load_state_dict(vreg_sd)
        vreg.eval().requires_grad_(False)
        ref_imgs = np.load(str(args.ref_imgs), mmap_mode="r")

    prompts = [json.loads(ln)["caption"] for ln in args.prompts.read_text().splitlines() if ln.strip()][: args.n]
    indices = list(range(rank, len(prompts), world))
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / f"{args.cell}.shard{rank}.npy"
    if out_npy.is_file():
        print(f"[gen-fid] already exists: {out_npy}")
        return

    chunks = []
    t0 = time.time()
    for i in range(0, len(indices), args.bs):
        batch_idx = indices[i : i + args.bs]
        caps = [prompts[j] for j in batch_idx]
        m = len(batch_idx)
        th, tm = text_enc(caps)
        # Per-index deterministic noise so multi-GPU sharding matches single-GPU
        zs = [torch.randn((1, 4, 32, 32), device=dev, generator=torch.Generator(device=dev).manual_seed(args.seed + j)) for j in batch_idx]
        z = torch.cat(zs, dim=0)
        c_cls = None
        if is_revo:
            if use_oracle:
                u8 = torch.from_numpy(np.array(ref_imgs[batch_idx], copy=True)).permute(0, 3, 1, 2).to(dev)
                with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
                    h = early(preprocess_u8_to_dino224(u8, dm, ds))
                    ref, _ = repa_tail(h)
                    u, _ = vreg(h)
                c_cls, _, _ = apply_reference_rms_constraint(u.float(), ref.float())
            else:
                ns = [
                    torch.randn((1, net.cls_dim), device=dev, generator=torch.Generator(device=dev).manual_seed(args.seed + 10_000_000 + j))
                    for j in batch_idx
                ]
                c_noise = torch.cat(ns, dim=0)
                c_cls = sample_cls(prior, th, tm, c_noise, w=args.w_prior, n=args.prior_steps, amp=True)

        lat = sample_img(net, z, th, tm, c_cls=c_cls, n=args.steps, heun=args.heun, w_img=args.w_img, amp=True)
        chunks.append(vae.decode(lat))
        if (i // args.bs) % 10 == 0:
            print(f"[gen-fid {args.cell} r{rank}] {min(i + m, len(indices))}/{len(indices)} ({time.time() - t0:.1f}s)", flush=True)

    arr = np.concatenate(chunks, axis=0)
    tmp = out_dir / f".{args.cell}.shard{rank}.tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, out_npy)
    print(f"[gen-fid {args.cell} r{rank}] saved {out_npy} shape={arr.shape} ({time.time() - t0:.1f}s)", flush=True)


def cmd_merge_fid(args):
    shards = sorted(args.out_dir.glob(f"{args.cell}.shard*.npy"))
    assert shards, f"No shards found for {args.cell} in {args.out_dir}"
    arr = np.concatenate([np.load(str(s)) for s in shards], axis=0)
    assert not args.n or len(arr) == args.n, f"{args.cell}: {len(arr)} images, expected {args.n}"
    out = args.out_dir / f"{args.cell}.npy"
    np.save(out, arr)
    for s in shards:
        s.unlink()
    print(f"[merge-fid] {out} shape={arr.shape}")


def cmd_gen_geneval(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank, world = _parse_shard(args.shard)
    net, prior, _, mode, cfg = _load_ckpt(args.ckpt, dev)
    is_revo = mode == "revo"
    text_enc = Qwen3TextEncoder(dev, max_length=int(cfg.get("max_text_len", 64)), dtype=torch.bfloat16)
    vae = SDVAEEncoder(dev, dtype=torch.bfloat16)

    metas = [json.loads(ln) for ln in args.geneval_prompts.read_text().splitlines() if ln.strip()]
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_per = args.n_per_prompt
    picks = list(range(len(metas)))
    if args.max_prompts:  # smoke: evenly spaced, so several task types are covered
        picks = [int(k) for k in np.linspace(0, len(metas) - 1, args.max_prompts)]
    indices = picks[rank::world]
    t0 = time.time()
    for p_idx in indices:
        meta = metas[p_idx]
        pdir = out_dir / f"{p_idx:05d}"
        sdir = pdir / "samples"
        sdir.mkdir(parents=True, exist_ok=True)
        (pdir / "metadata.jsonl").write_text(json.dumps(meta))
        if all((sdir / f"{k:04d}.png").is_file() for k in range(n_per)):
            continue
        caps = [meta["prompt"]] * n_per
        th, tm = text_enc(caps)
        zs = [torch.randn((1, 4, 32, 32), device=dev, generator=torch.Generator(device=dev).manual_seed(args.seed + p_idx * 10 + k)) for k in range(n_per)]
        z = torch.cat(zs, dim=0)
        c_cls = None
        if is_revo:
            ns = [
                torch.randn((1, net.cls_dim), device=dev, generator=torch.Generator(device=dev).manual_seed(args.seed + 50_000_000 + p_idx * 10 + k))
                for k in range(n_per)
            ]
            c_cls = sample_cls(prior, th, tm, torch.cat(ns, dim=0), w=args.w_prior, n=args.prior_steps, amp=True)
        lat = sample_img(net, z, th, tm, c_cls=c_cls, n=args.steps, heun=args.heun, w_img=args.w_img, amp=True)
        imgs = vae.decode(lat)
        for k in range(n_per):
            Image.fromarray(imgs[k]).save(sdir / f"{k:04d}.png")
    print(f"[gen-geneval r{rank}] done {len(indices)} prompts ({time.time() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("gen-fid")
    pf.add_argument("--ckpt", type=Path, required=True)
    pf.add_argument("--prompts", type=Path, required=True)
    pf.add_argument("--out-dir", type=Path, required=True)
    pf.add_argument("--cell", required=True)
    pf.add_argument("--n", type=int, default=10_000)
    pf.add_argument("--bs", type=int, default=64)
    pf.add_argument("--steps", type=int, default=50)
    pf.add_argument("--heun", action="store_true")
    pf.add_argument("--prior-steps", type=int, default=10)
    pf.add_argument("--w-prior", type=float, default=1.0)
    pf.add_argument("--w-img", type=float, default=1.0)
    pf.add_argument("--cls-src", choices=["prior", "real"], default="prior")
    pf.add_argument("--ref-imgs", type=Path, default=None)
    pf.add_argument("--shard", default="0/1")
    pf.add_argument("--seed", type=int, default=0)

    pm = sub.add_parser("merge-fid")
    pm.add_argument("--out-dir", type=Path, required=True)
    pm.add_argument("--cell", required=True)
    pm.add_argument("--n", type=int, default=0)

    pg = sub.add_parser("gen-geneval")
    pg.add_argument("--ckpt", type=Path, required=True)
    pg.add_argument("--geneval-prompts", type=Path, required=True)
    pg.add_argument("--out-dir", type=Path, required=True)
    pg.add_argument("--n-per-prompt", type=int, default=4)
    pg.add_argument("--max-prompts", type=int, default=0)
    pg.add_argument("--steps", type=int, default=50)
    pg.add_argument("--heun", action="store_true")
    pg.add_argument("--prior-steps", type=int, default=10)
    pg.add_argument("--w-prior", type=float, default=1.0)
    pg.add_argument("--w-img", type=float, default=1.0)
    pg.add_argument("--shard", default="0/1")
    pg.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()
    {"gen-fid": cmd_gen_fid, "merge-fid": cmd_merge_fid, "gen-geneval": cmd_gen_geneval}[args.cmd](args)


if __name__ == "__main__":
    main()
