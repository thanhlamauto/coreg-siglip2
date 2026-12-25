#!/usr/bin/env python3
"""Ultra-Optimized Zero-Waste DDP Trainer for the 2026-12-23 No-L_sem + SC 100K Campaign.

Modes (--mode):
  stage1_nolsem_sc              Run 1 (SiT-B/2, 50K->100K resuming P17v2) & Run 1-XL (SiT-XL/2, 0->100K)
                                - 0->warmup: skips vreg_tail fwd/bwd completely (zero grad, empty Adam state).
                                - Post-warmup: 1 fwd / 1 bwd, compute_v_cls=False (skips final_linear_cls & L_sem).
  coreg_full_sc                 Run 2 (SiT-B/2, 0->100K): CoREG-Full + exact per-sample SC.
                                - 0->warmup: skips vreg_tail fwd/bwd completely.
                                - Post-warmup: 1 fwd / 1 bwd, skips log_sigma_head & double-backward; L_sem flows to DINO.
  stage1_nolsem_sc_norepa_dino  Run 3 (SiT-B/2, 0->100K): No-L_sem + SC + strictly 0.000 REPA grad to DINO.
                                - 0->warmup: single forward(return_proj=True, compute_v_cls=False).
                                - Post-warmup: 1 single backward()! Main pass (return_proj=False, compute_v_cls=False)
                                  + forward_repa_only(x_t, t, y, c_t.detach(), shared_cond) on blocks[0..k-1] only.
  stage2a                       Head-only (100K->105K from Stage 1 EMA): DINO & non-head SiT frozen under no_grad,
                                uses forward_cls_only (skips projectors[0], final_layer.linear, unpatchify!).
                                y_embedder stays in train() for exact 10% CFG dropout. Tracks raw / EMA(0.999) / EMA(0.9999).
  stage2b                       Freeze DINO + full SiT (100K->115K saving 105K/110K/115K, beta=0.03 or 0.10).
                                Transfers Stage 1 SiT AdamW state (avoids cold-Adam shock). DINO checksum diff == 0.0.

Single-node DDP via torchrun (1/2/4/8 GPUs) using explicit bucketed all-reduce (no DDP wrapper overhead,
exact global-batch-256 parity across GPU counts, auto microbatch backoff on OOM). 100% offline.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import datetime
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from m2_wds_dataset import DistributedResumableSampler, ResumableSampler, WdsLatents, worker_init_fn
from models_fast import (
    NULL_LABEL,
    SD_VAE_SCALE,
    SIGMAS,
    ClsTrunkWrapper,
    FastREGSiT,
    MainFullWrapper,
    MainNoClsWrapper,
    Run3CombinedWrapper,
    apply_reference_rms_constraint,
    build_dino_stack,
    build_fast_reg_sit,
    infer_sit_size,
    matrix_effective_rank,
    matrix_entropy_erank,
    mean_energy_frac,
    param_checksum,
    preprocess_u8_to_dino224,
    strip_sd_keys,
)

# torch 2.7.1: compiling a DDP-wrapped SiT with DDPOptimizer on returns wrong gradients (2-4x norm, loss spikes).
torch._dynamo.config.optimize_ddp = False

DENSE_DIAG_STEPS = {0, 5_000, 6_000, 7_000, 8_000, 9_000, 10_000, 12_500, 15_000, 25_000, 50_000, 75_000, 100_000}


def log(msg: str, is_main: bool = True) -> None:
    if is_main:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def allreduce_mean_grads_(params: list[torch.nn.Parameter], world: int, bucket_bytes: int = 256 * 2**20) -> int:
    """Bucketed in-place gradient mean across ranks (exact global batch equivalence, no DDP wrapper overhead)."""
    if world <= 1:
        return 0
    red = [p for p in params if p.grad is not None]
    if not red:
        return 0
    n_t = torch.tensor([len(red), -len(red)], device=red[0].grad.device, dtype=torch.int64)
    dist.all_reduce(n_t, op=dist.ReduceOp.MAX)
    assert int(n_t[0]) == len(red) == -int(n_t[1]), f"Ranks disagree on grad count: {len(red)} vs {n_t.tolist()}"
    bucket: list[torch.Tensor] = []
    nbytes = 0
    for p in red + [None]:
        if p is not None:
            bucket.append(p.grad)
            nbytes += p.grad.numel() * p.grad.element_size()
        if bucket and (p is None or nbytes >= bucket_bytes):
            flat = torch._utils._flatten_dense_tensors(bucket)
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.mul_(1.0 / world)
            for g_dst, g_src in zip(bucket, torch._utils._unflatten_dense_tensors(flat, bucket)):
                g_dst.copy_(g_src)
            bucket, nbytes = [], 0
    return len(red)


def transfer_sit_adam_state(old_opt_sd: dict[str, Any], new_opt: torch.optim.Optimizer) -> int:
    """Transfer ONLY optimizer group 0 ('sit') AdamW state from a Stage 1 checkpoint into Stage 2B."""
    old_sit_ids = old_opt_sd["param_groups"][0]["params"]
    new_sd = new_opt.state_dict()
    new_sit_ids = new_sd["param_groups"][0]["params"]
    if len(old_sit_ids) != len(new_sit_ids):
        raise ValueError(f"SiT param group length mismatch: {len(old_sit_ids)} vs {len(new_sit_ids)}")
    old_state = old_opt_sd.get("state", {})
    transferred = {
        nid: copy.deepcopy(old_state[oid])
        for oid, nid in zip(old_sit_ids, new_sit_ids)
        if oid in old_state
    }
    new_pg = copy.deepcopy(new_sd["param_groups"])
    new_opt.load_state_dict({"state": transferred, "param_groups": new_pg})
    return len(transferred)


def _decode_moments_to_z0(lat_raw: torch.Tensor, scale: float = SD_VAE_SCALE) -> torch.Tensor:
    """Sample SD-VAE latent z_0 from cached fp16 [mean, std] (B, 8, 32, 32) or (B, 4, 32, 32) directly."""
    lf = lat_raw.float()
    if lf.shape[1] == 8:
        mean, std = lf.chunk(2, dim=1)
        return (mean + std * torch.randn_like(mean)) * scale
    return lf * scale


def _parse_steps(s: str) -> set[int]:
    if not s.strip():
        return set()
    return {int(x.strip()) for x in s.split(",") if x.strip()}


def _wrap_ddp(mod: nn.Module, local_rank: int, is_ddp: bool, use_bf16_hook: bool = True, find_unused: bool = False) -> nn.Module:
    """Wrap module in DDP for bucketed comm/compute overlap + optional bf16 gradient compression."""
    if not is_ddp:
        return mod
    is_cuda = torch.cuda.is_available() and dist.get_backend() == "nccl"
    ddp = DDP(
        mod,
        device_ids=[local_rank] if is_cuda else None,
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        find_unused_parameters=find_unused,
    )
    if use_bf16_hook and is_cuda:
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        ddp.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)
    return ddp


def _default_microbatch(arch: str, local_bs: int) -> int:
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 24.0
    if arch == "XL":
        cap = 64 if vram_gb >= 75 else (32 if vram_gb >= 35 else 16)
    elif arch == "L":
        cap = 96 if vram_gb >= 75 else (48 if vram_gb >= 35 else 24)
    else:
        cap = 256 if vram_gb >= 75 else (128 if vram_gb >= 35 else 64)
    mb = min(local_bs, cap)
    while local_bs % mb != 0 and mb > 1:
        mb //= 2
    return max(1, mb)


def _load_eval_assets(eval_dir: Path, dev: torch.device):
    val_b = torch.load(eval_dir / "val_2048_latents.pt", map_location="cpu", weights_only=True)
    in500_b = torch.load(eval_dir / "imagenette500_probe.pt", map_location="cpu", weights_only=True)
    val_rgb = torch.load(eval_dir / "val_2048_rgb224_u8.pt", map_location="cpu", weights_only=True)
    in500_rgb = torch.load(eval_dir / "in500_rgb224_u8.pt", map_location="cpu", weights_only=True)
    g_val = torch.Generator().manual_seed(2_234_567)
    val_eps_c = torch.randn((len(val_b["x0"]), 768), generator=g_val)
    g_in = torch.Generator().manual_seed(3_234_567)
    in500_eps_c = torch.randn((len(in500_b["z0"]), 768), generator=g_in)
    return val_b, in500_b, val_rgb, in500_rgb, val_eps_c, in500_eps_c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=(
        "stage1_nolsem_sc", "coreg_full_sc", "stage1_nolsem_sc_norepa_dino", "stage2a", "stage2b"
    ))
    ap.add_argument("--arch", default="B", choices=("B", "L", "XL"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--repa-dir", required=True)
    ap.add_argument("--state-dir", default="", help="Optional $OUT/train_state directory for live heartbeats")
    ap.add_argument("--init-from", default="", help="Optional checkpoint path (e.g. P17v2 50K or Stage 1 100K)")
    ap.add_argument("--stop-step", type=int, default=100_000)
    ap.add_argument("--warmup-steps", type=int, default=5_000)
    ap.add_argument("--global-bs", type=int, default=256)
    ap.add_argument("--micro-bs", type=int, default=0, help="0 = auto by VRAM (backoff on OOM)")
    ap.add_argument("--lr-sit", type=float, default=1e-4)
    ap.add_argument("--lr-dino", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.03, help="Semantic loss weight (coreg_full_sc / stage2b only)")
    ap.add_argument("--lam-repa", type=float, default=0.5)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--num-unfrozen", type=int, default=4)
    ap.add_argument("--save-steps", default="25000,50000,75000,100000")
    ap.add_argument("--ckpt-every", type=int, default=2_500)
    ap.add_argument("--diag-steps", default="")
    ap.add_argument("--diag-every", type=int, default=0, help=">0 overrides fixed dense schedule (e.g. 1000 for stage2)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-ddp-overlap", action="store_true", help="Fallback to manual post-backward all-reduce")
    ap.add_argument("--no-bf16-comm", action="store_true", help="Disable bf16 DDP gradient compression hook")
    ap.add_argument("--stop-on-collapse", action="store_true", help="Exit cleanly if mEf > 0.50 (optional guardrail for Run 2)")
    ap.add_argument("--skip-init-diag", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    # Distributed setup (works transparently for 1 GPU or torchrun 2/4/8 GPUs)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world > 1
    is_main = rank == 0
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
        dev = torch.device("cuda", local_rank)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    assert args.global_bs % world == 0, f"global_bs={args.global_bs} not divisible by world={world}"
    local_bs = args.global_bs // world
    micro_bs = args.micro_bs if args.micro_bs > 0 else _default_microbatch(args.arch, local_bs)
    if local_bs % micro_bs != 0:
        micro_bs = min(micro_bs, local_bs)
        while local_bs % micro_bs != 0 and micro_bs > 1:
            micro_bs //= 2

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_dir = Path(args.state_dir) if args.state_dir else None
    if state_dir and is_main:
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / f"{args.run_name}.alive").touch()

    mode = args.mode
    if args.smoke:
        args.log_every = 5
        args.ckpt_every = 1_000_000
        args.skip_init_diag = True

    is_stage1_nolsem = mode in ("stage1_nolsem_sc", "stage1_nolsem_sc_norepa_dino")
    uses_sem_loss = mode in ("coreg_full_sc", "stage2a", "stage2b")
    uses_repa_loss = mode != "stage2a"
    save_steps = _parse_steps(args.save_steps)
    diag_steps = _parse_steps(args.diag_steps) if args.diag_steps else set(DENSE_DIAG_STEPS)

    if is_main:
        cfg_save = {**vars(args), "world_size": world, "local_bs": local_bs, "micro_bs_init": micro_bs}
        (run_dir / "config.json").write_text(json.dumps(cfg_save, indent=2))
        log(f"[start] run={args.run_name} mode={mode} arch={args.arch} world={world} local_bs={local_bs} mb={micro_bs} stop={args.stop_step}")

    # Build DINOv2-B/14 stack
    dino_early, repa_tail, vreg_tail, dino_mean, dino_std = build_dino_stack(dev, num_unfrozen=args.num_unfrozen)
    vreg_trainable_flag = mode in ("stage1_nolsem_sc", "coreg_full_sc", "stage1_nolsem_sc_norepa_dino")
    for p in vreg_tail.parameters():
        p.requires_grad = vreg_trainable_flag
    for p in vreg_tail.log_sigma_head.parameters():
        p.requires_grad = False  # NEVER used in forward()

    # Build SiT + EMA
    raw_model = build_fast_reg_sit(args.repa_dir, size=args.arch, seed=args.seed).to(dev)
    ema_model = build_fast_reg_sit(args.repa_dir, size=args.arch, seed=args.seed).to(dev).eval().requires_grad_(False)
    ema_model.load_state_dict(raw_model.state_dict(), strict=True)

    # Resolve checkpoint to load (resume latest.pt > --init-from)
    cur_step = 0
    local_latest = ckpt_dir / "latest.pt"
    src_ckpt: Path | None = None
    if (not args.smoke) and local_latest.is_file() and local_latest.stat().st_size > 100_000_000:
        src_ckpt = local_latest
    elif args.init_from:
        cand = Path(args.init_from)
        if not cand.is_file():
            raise FileNotFoundError(f"--init-from not found: {cand}")
        src_ckpt = cand

    ck = None
    if src_ckpt is not None:
        ck = torch.load(str(src_ckpt), map_location="cpu", weights_only=False)
        ck_model_sd = strip_sd_keys(ck["model"])
        ck_ema_sd = strip_sd_keys(ck["ema"]) if "ema" in ck else ck_model_sd
        assert infer_sit_size(ck_model_sd) == args.arch, f"Checkpoint arch {infer_sit_size(ck_model_sd)} != --arch {args.arch}"
        if "vreg_tail" in ck and ck["vreg_tail"] is not None:
            vreg_tail.load_state_dict(strip_sd_keys(ck["vreg_tail"]), strict=True)
        # Stage 2A branches from Stage 1 EMA so h_mod[:, 0] matches FID backbone 100%!
        if mode == "stage2a" and src_ckpt != local_latest:
            raw_model.load_state_dict(ck_ema_sd, strict=True)
            ema_model.load_state_dict(ck_ema_sd, strict=True)
        else:
            raw_model.load_state_dict(ck_model_sd, strict=True)
            ema_model.load_state_dict(ck_ema_sd, strict=True)
        cur_step = int(ck.get("steps", 0))
        log(f"[load] {src_ckpt} step={cur_step} mode={ck.get('mode', '?')}", is_main)

    if args.smoke:
        args.stop_step = cur_step + 20

    # Parameter groups — EXACT parity with P17v2 train_p17_2stage.py (group 0: sit_all_params, group 1: dino_no_sig_params)
    sit_all_params = list(raw_model.parameters())
    head_c_params = list(raw_model.final_linear_cls.parameters())
    head_c_ids = {id(p) for p in head_c_params}
    non_head_sit_params = [p for p in sit_all_params if id(p) not in head_c_ids]
    dino_no_sig_params = [p for n, p in vreg_tail.named_parameters() if not n.startswith("log_sigma_head.")]
    dino_all_params = list(vreg_tail.parameters())

    use_fused = dev.type == "cuda"
    opt_note = "fresh"
    if mode in ("stage1_nolsem_sc", "coreg_full_sc", "stage1_nolsem_sc_norepa_dino"):
        opt = torch.optim.AdamW(
            [
                {"params": sit_all_params, "lr": args.lr_sit, "name": "sit"},
                {"params": dino_no_sig_params, "lr": args.lr_dino, "name": "dino_vreg"},
            ],
            betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=use_fused,
        )
        if ck is not None and ck.get("opt") is not None:
            try:
                opt.load_state_dict(ck["opt"])
                opt_note = "loaded_exact_from_ckpt"
            except Exception as e:
                if not args.smoke:
                    raise RuntimeError(f"Exact AdamW restore failed: {e}") from e
                opt_note = f"smoke_fresh({e})"
        opt.param_groups[0]["lr"] = args.lr_sit
        opt.param_groups[1]["lr"] = args.lr_dino
        if is_stage1_nolsem:
            for p in head_c_params:
                p.requires_grad = False
            sit_trainable = non_head_sit_params
        else:
            for p in head_c_params:
                p.requires_grad = True
            sit_trainable = sit_all_params
        dino_trainable = dino_no_sig_params
    elif mode == "stage2a":
        for p in non_head_sit_params:
            p.requires_grad = False
        for p in head_c_params:
            p.requires_grad = True
        for p in dino_all_params:
            p.requires_grad = False
        opt = torch.optim.AdamW(
            [{"params": head_c_params, "lr": args.lr_sit, "name": "head_c"}],
            betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=use_fused,
        )
        if ck is not None and src_ckpt == local_latest and ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
            opt_note = "resumed_head_c"
        else:
            opt_note = "fresh_head_c_only"
        sit_trainable = head_c_params
        dino_trainable = []
    else:  # stage2b
        for p in sit_all_params:
            p.requires_grad = True
        for p in dino_all_params:
            p.requires_grad = False
        opt = torch.optim.AdamW(
            [{"params": sit_all_params, "lr": args.lr_sit, "name": "sit"}],
            betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=use_fused,
        )
        if ck is not None and ck.get("opt") is not None:
            if src_ckpt == local_latest:
                opt.load_state_dict(ck["opt"])
                opt_note = "resumed_stage2b_opt"
            else:
                try:
                    n_tr = transfer_sit_adam_state(ck["opt"], opt)
                    opt_note = f"transferred_sit_group({n_tr}/{len(sit_all_params)})"
                except Exception as e:
                    opt_note = f"fresh_fallback({e})"
                    log(f"[warn] Stage 1 AdamW transfer failed: {e}", is_main)
        opt.param_groups[0]["lr"] = args.lr_sit
        sit_trainable = sit_all_params
        dino_trainable = []

    # Restore RNG if resuming exact same world_size
    resumed_rng = False
    if ck is not None and (src_ckpt == local_latest or mode in ("stage1_nolsem_sc", "coreg_full_sc", "stage1_nolsem_sc_norepa_dino")):
        rng_pr = ck.get("rng_per_rank")
        if is_ddp and isinstance(rng_pr, dict) and str(rank) in rng_pr and int(ck.get("world_size", 0)) == world:
            torch.set_rng_state(rng_pr[str(rank)]["cpu"])
            torch.cuda.set_rng_state(rng_pr[str(rank)]["cuda"], device=dev)
            np.random.set_state(rng_pr[str(rank)]["numpy"])
            resumed_rng = True
        elif (not is_ddp) and ck.get("rng_cpu") is not None:
            torch.set_rng_state(ck["rng_cpu"])
            if torch.cuda.is_available() and ck.get("rng_cuda") is not None:
                torch.cuda.set_rng_state(ck["rng_cuda"], device=dev)
            np.random.set_state(ck["rng_numpy"])
            resumed_rng = True
    # Restore head EMA trackers if resuming stage2a/2b
    ema_0999_head = (
        {k: v.to(dev).clone() for k, v in ck["ema_0999_head"].items()}
        if (ck is not None and src_ckpt == local_latest and "ema_0999_head" in ck)
        else {k: v.detach().clone() for k, v in raw_model.final_linear_cls.state_dict().items()}
    )
    ema_09999_head = (
        {k: v.to(dev).clone() for k, v in ck["ema_09999_head"].items()}
        if (ck is not None and src_ckpt == local_latest and "ema_09999_head" in ck)
        else {k: v.detach().clone() for k, v in raw_model.final_linear_cls.state_dict().items()}
    )
    del ck
    gc.collect()

    if not resumed_rng:
        torch.manual_seed(args.seed + cur_step + rank * 1009)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + cur_step + rank * 1009)
        np.random.seed(args.seed + cur_step + rank * 1009)

    if is_ddp:
        with torch.no_grad():
            for p in sit_all_params + dino_all_params:
                dist.broadcast(p.data, src=0)

    # Immutable checksums
    repa_tail_cs0 = param_checksum(repa_tail.parameters())
    dino_early_cs0 = param_checksum(dino_early.parameters())
    head_c_cs0 = param_checksum(head_c_params)
    non_head_sit_cs0 = param_checksum(non_head_sit_params)
    vreg_tail_cs0 = param_checksum(vreg_tail.parameters())
    log_sigma_cs0 = param_checksum(vreg_tail.log_sigma_head.parameters())

    if is_stage1_nolsem and cur_step == 0:
        assert head_c_cs0 == 0.0, f"Stage 1 step 0 final_linear_cls must be exact zero init (got {head_c_cs0})"
    if mode in ("stage2a", "stage2b") and src_ckpt != local_latest and cur_step <= 100_000:
        if head_c_cs0 != 0.0:
            log(f"[warn] {mode} starting with non-zero head_c checksum={head_c_cs0:.4f}", is_main)

    # EMA pairs
    raw_named = dict(raw_model.named_parameters())
    if is_stage1_nolsem:
        ema_pairs = [(ep, raw_named[en]) for en, ep in ema_model.named_parameters() if not en.startswith("final_linear_cls.")]
    else:
        ema_pairs = [(ep, raw_named[en]) for en, ep in ema_model.named_parameters()]
    ema_d = float(args.ema_decay)

    @torch.no_grad()
    def update_ema() -> None:
        if mode == "stage2a":
            for k, p in raw_model.final_linear_cls.named_parameters():
                ema_0999_head[k].mul_(0.999).add_(p.detach(), alpha=0.001)
                ema_09999_head[k].mul_(0.9999).add_(p.detach(), alpha=0.0001)
            for k, p in ema_model.final_linear_cls.named_parameters():
                p.copy_(ema_0999_head[k])
        else:
            eps_l = [ep for ep, _ in ema_pairs]
            mps_l = [mp.detach() for _, mp in ema_pairs]
            torch._foreach_mul_(eps_l, ema_d)
            torch._foreach_add_(eps_l, mps_l, alpha=1.0 - ema_d)
            if mode == "stage2b":
                for k, p in raw_model.final_linear_cls.named_parameters():
                    ema_0999_head[k].mul_(0.999).add_(p.detach(), alpha=0.001)
                    ema_09999_head[k].mul_(0.9999).add_(p.detach(), alpha=0.0001)

    log(
        f"[params] opt={opt_note} sit_train={sum(p.numel() for p in sit_trainable)/1e6:.3f}M "
        f"dino_train={sum(p.numel() for p in dino_trainable)/1e6:.3f}M "
        f"repa_depth={raw_model.sit.encoder_depth}/{len(raw_model.sit.blocks)}",
        is_main,
    )

    # Train/eval modes: preserve exact 10% CFG label dropout in stage2a via y_embedder.train()!
    if mode == "stage2a":
        raw_model.eval()
        raw_model.sit.y_embedder.train()
        raw_model.final_linear_cls.train()
    else:
        raw_model.train()

    # Static-graph DDP + torch.compile wrappers per fast path (true bucketed comm/compute overlap + bf16 comm).
    use_ddp_overlap = is_ddp and (not args.no_ddp_overlap)
    use_bf16_comm = not args.no_bf16_comm
    can_compile = (not args.no_compile) and dev.type == "cuda"

    def _compile_if(m: nn.Module, label: str) -> nn.Module:
        if not can_compile:
            return m
        try:
            cm = torch.compile(m)
            log(f"[compile] enabled for {label}", is_main)
            return cm
        except Exception as e:
            log(f"[compile] skipped for {label} ({e})", is_main)
            return m

    fwd_dino_early: nn.Module = _compile_if(dino_early, "dino_early")
    fwd_repa_tail: nn.Module = _compile_if(repa_tail, "repa_tail")

    # Eagerly wrap active model for step 0; lazily wrap post-warmup modules (Run 3 / vreg_tail) at step == warmup_steps
    ddp_sit_active: nn.Module | None = None
    ddp_vreg_active: nn.Module | None = None
    fwd_sit_exec: nn.Module | None = None
    fwd_vreg_exec: nn.Module | None = None
    fwd_cls_trunk: nn.Module | None = None
    ddp_head_c: nn.Module | None = None
    run3_post_ready = False

    def _setup_post_warmup_ddp() -> None:
        nonlocal ddp_sit_active, ddp_vreg_active, fwd_sit_exec, fwd_vreg_exec, run3_post_ready
        if run3_post_ready:
            return
        if use_ddp_overlap:
            # Wrap vreg_tail on first post-warmup step (unused during warmup => zero DDP stall!)
            ddp_vreg_active = _wrap_ddp(vreg_tail, local_rank, True, use_bf16_hook=use_bf16_comm)
            fwd_vreg_exec = _compile_if(ddp_vreg_active, "vreg_tail_ddp")
            if mode == "stage1_nolsem_sc_norepa_dino":
                ddp_sit_active = _wrap_ddp(Run3CombinedWrapper(raw_model), local_rank, True, use_bf16_hook=use_bf16_comm)
                fwd_sit_exec = _compile_if(ddp_sit_active, "run3_combined_ddp")
        else:
            fwd_vreg_exec = _compile_if(vreg_tail, "vreg_tail")
            if mode == "stage1_nolsem_sc_norepa_dino":
                fwd_sit_exec = _compile_if(Run3CombinedWrapper(raw_model), "run3_combined")
        run3_post_ready = True

    if mode == "stage2a":
        fwd_cls_trunk = _compile_if(ClsTrunkWrapper(raw_model), "stage2a_cls_trunk")
        if use_ddp_overlap:
            ddp_head_c = _wrap_ddp(raw_model.final_linear_cls, local_rank, True, use_bf16_hook=use_bf16_comm)
        else:
            ddp_head_c = raw_model.final_linear_cls
    elif mode in ("coreg_full_sc", "stage2b"):
        raw_w = MainFullWrapper(raw_model)
        ddp_sit_active = _wrap_ddp(raw_w, local_rank, use_ddp_overlap, use_bf16_hook=use_bf16_comm)
        fwd_sit_exec = _compile_if(ddp_sit_active, f"{mode}_ddp" if use_ddp_overlap else mode)
    else:  # stage1_nolsem_sc or stage1_nolsem_sc_norepa_dino
        raw_w = MainNoClsWrapper(raw_model)
        if mode == "stage1_nolsem_sc" or cur_step < args.warmup_steps:
            ddp_sit_active = _wrap_ddp(raw_w, local_rank, use_ddp_overlap, use_bf16_hook=use_bf16_comm)
            fwd_sit_exec = _compile_if(ddp_sit_active, f"{mode}_warmup_ddp" if use_ddp_overlap else mode)
        if cur_step >= args.warmup_steps:
            _setup_post_warmup_ddp()

    # Eval assets (rank 0 only)
    val_b = in500_b = val_rgb = in500_rgb = val_eps_c = in500_eps_c = None
    if is_main and not args.smoke:
        val_b, in500_b, val_rgb, in500_rgb, val_eps_c, in500_eps_c = _load_eval_assets(Path(args.eval_dir), dev)

    @torch.no_grad()
    def extract_cls(rgb_u8: torch.Tensor) -> dict[str, Any]:
        cls_l, raw_l, ref_l = [], [], []
        for b0 in range(0, len(rgb_u8), 128):
            b1 = min(b0 + 128, len(rgb_u8))
            inp = preprocess_u8_to_dino224(rgb_u8[b0:b1].to(dev), dino_mean, dino_std)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h7 = dino_early(inp)
                h_cls_froz, _ = repa_tail(h7)
                u_cur, _ = vreg_tail(h7)
            r_f, u_f = h_cls_froz.float(), u_cur.float()
            mu_f, _, _ = apply_reference_rms_constraint(u_f, r_f, eps=1e-6)
            cls_l.append(mu_f.cpu())
            raw_l.append(u_f.cpu())
            ref_l.append(r_f.cpu())
        c0 = torch.cat(cls_l, 0)
        rw = torch.cat(raw_l, 0)
        rf = torch.cat(ref_l, 0)
        rms_sc = c0.pow(2).mean(-1).sqrt()
        rms_rf = rf.pow(2).mean(-1).sqrt()
        return {
            "c0": c0,
            "raw_global_rms": round(float(rw.pow(2).mean().sqrt().item()), 5),
            "norm_global_rms": round(float(c0.pow(2).mean().sqrt().item()), 5),
            "ref_global_rms": round(float(rf.pow(2).mean().sqrt().item()), 5),
            "rms_norm_to_ref_max_diff": round(float((rms_sc - rms_rf).abs().max().item()), 7),
            "mEf": round(mean_energy_frac(c0), 5),
            "raw_mEf": round(mean_energy_frac(rw), 5),
            "mu_effective_rank": round(matrix_effective_rank(c0), 2),
            "mu_erank_entropy": round(matrix_entropy_erank(c0), 2),
            "cos_to_frozen_mean": round(float(F.cosine_similarity(c0, rf, dim=-1).mean().item()), 5),
        }

    @torch.no_grad()
    def eval_val_vloss(net: FastREGSiT, c0_val: torch.Tensor) -> dict[str, Any]:
        was_train = net.training
        net.eval()
        x0, eps, y_v = val_b["x0"].float(), val_b["eps"].float(), val_b["y"]
        res_img, res_null, res_orc, res_sem, res_sem_n = {}, {}, {}, {}, {}
        for sig in SIGMAS:
            ti = tn = ts = tst = 0.0
            for b0 in range(0, len(x0), 128):
                b1 = min(b0 + 128, len(x0))
                x0b, epb, yb = x0[b0:b1].to(dev), eps[b0:b1].to(dev), y_v[b0:b1].to(dev)
                c0b, epcb = c0_val[b0:b1].to(dev), val_eps_c[b0:b1].to(dev)
                xt = (1.0 - sig) * x0b + sig * epb
                ct = (1.0 - sig) * c0b + sig * epcb
                tt = torch.full((b1 - b0,), sig, device=dev, dtype=torch.float32)
                vz_tgt, vc_tgt = epb - x0b, epcb - c0b
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vz, vc, _ = net(xt, tt, yb, cls_token=ct, return_proj=False, compute_v_cls=True)
                    vz_null, _, _ = net(xt, tt, yb, cls_token=epcb, return_proj=False, compute_v_cls=False)
                nb = float(b1 - b0)
                ti += float(((vz.float() - vz_tgt) ** 2).mean().item()) * nb
                tn += float(((vz_null.float() - vz_tgt) ** 2).mean().item()) * nb
                ts += float(((vc.float() - vc_tgt) ** 2).mean().item()) * nb
                tst += float((vc_tgt ** 2).mean().item()) * nb
            N = float(len(x0))
            ri, rn, rs = ti / N, tn / N, ts / N
            res_img[f"s{sig:.1f}"] = round(ri, 5)
            res_null[f"s{sig:.1f}"] = round(rn, 5)
            res_orc[f"s{sig:.1f}"] = round(rn - ri, 5)
            res_sem[f"s{sig:.1f}"] = round(rs, 5)
            res_sem_n[f"s{sig:.1f}"] = round(rs / max(tst / N, 1e-12), 5)
        for d in (res_img, res_null, res_orc, res_sem, res_sem_n):
            d["mean"] = round(float(np.mean(list(d.values()))), 5)
        if was_train:
            net.train()
        return {"img": res_img, "img_null": res_null, "oracle_utility": res_orc, "sem": res_sem, "sem_norm": res_sem_n}

    diag_p = run_dir / "diag.jsonl"
    csv_p = run_dir / "train_log.csv"
    fields = [
        "step", "mode", "loss_img", "loss_sem", "loss_repa", "loss_total",
        "grad_norm_sit", "grad_norm_dino", "raw_rms", "norm_rms", "ref_rms",
        "mEf_batch", "cos_frozen", "micro_bs", "steps_per_sec", "elapsed_sec", "peak_vram_gb",
    ]
    if is_main and not csv_p.exists():
        with open(csv_p, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    def run_diag(st: int) -> dict[str, Any]:
        assert is_main and val_rgb is not None and in500_rgb is not None
        ci = extract_cls(val_rgb)
        i5 = extract_cls(in500_rgb)
        c_i = i5["c0"].double()
        yl = in500_b["y_local"].long()
        cls_m = torch.stack([c_i[yl == c].mean(0) for c in range(10)], 0)
        wc_var = float((c_i - cls_m[yl]).var(0, unbiased=False).mean().item())
        tot_var = float(c_i.var(0, unbiased=False).mean().item())
        vl_ema = eval_val_vloss(ema_model, ci["c0"])
        rec: dict[str, Any] = {
            "step": st, "mode": mode,
            "val_vloss_img": vl_ema["img"],
            "val_vloss_img_null": vl_ema["img_null"],
            "oracle_utility_img": vl_ema["oracle_utility"],
            "val_vloss_sem": vl_ema["sem"],
            "val_vloss_sem_norm": vl_ema["sem_norm"],
            "raw_global_rms": ci["raw_global_rms"],
            "norm_global_rms": ci["norm_global_rms"],
            "ref_global_rms": ci["ref_global_rms"],
            "rms_norm_to_ref_max_diff": ci["rms_norm_to_ref_max_diff"],
            "mEf": ci["mEf"],
            "raw_mEf": ci["raw_mEf"],
            "mu_effective_rank": ci["mu_effective_rank"],
            "mu_erank_entropy": ci["mu_erank_entropy"],
            "cos_to_frozen_mean": ci["cos_to_frozen_mean"],
            "in500_wc_var_frac": round(wc_var / max(tot_var, 1e-12), 4),
            "collapse_alert": bool(ci["mEf"] > 0.50),
        }
        if mode in ("stage2a", "stage2b"):
            for tag, hsd in (("ema_0999", ema_0999_head), ("ema_09999", ema_09999_head)):
                mt = copy.deepcopy(ema_model).eval().requires_grad_(False)
                mt.final_linear_cls.load_state_dict(hsd, strict=True)
                vt = eval_val_vloss(mt, ci["c0"])
                rec[f"val_vloss_sem_norm_{tag}"] = vt["sem_norm"]["mean"]
                del mt
        with open(diag_p, "a") as f:
            f.write(json.dumps(rec) + "\n")
        alert = " [COLLAPSE_ALERT mEf>0.50!]" if rec["collapse_alert"] else ""
        log(
            f"[diag {st:>7d}] ema_img={vl_ema['img']['mean']:.4f} orcU={vl_ema['oracle_utility']['mean']:+.4f} "
            f"semN={vl_ema['sem_norm']['mean']:.4f} mEf={ci['mEf']:.4f} (raw {ci['raw_mEf']:.4f}) "
            f"eR={ci['mu_effective_rank']:.1f}/{ci['mu_erank_entropy']:.1f} cosF={ci['cos_to_frozen_mean']:.4f} "
            f"wcF={rec['in500_wc_var_frac']:.3f}{alert}",
            is_main,
        )
        return rec

    def save_ckpt(st: int, name: str) -> Path:
        cp = ckpt_dir / name
        rng_pr = None
        if is_ddp:
            rng_local = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(dev), "numpy": np.random.get_state()}
            rl = [None for _ in range(world)]
            dist.all_gather_object(rl, rng_local)
            rng_pr = {str(i): rl[i] for i in range(world)}
        if is_main:
            tmp = cp.with_suffix(".tmp")
            payload: dict[str, Any] = {
                "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                "ema": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
                "ema_0999_head": {k: v.detach().cpu() for k, v in ema_0999_head.items()},
                "ema_09999_head": {k: v.detach().cpu() for k, v in ema_09999_head.items()},
                "vreg_tail": {k: v.detach().cpu() for k, v in vreg_tail.state_dict().items()},
                "opt": opt.state_dict(),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                "rng_numpy": np.random.get_state(),
                "rng_per_rank": rng_pr,
                "world_size": world,
                "steps": st,
                "mode": mode,
                "arch": args.arch,
                "run_name": args.run_name,
                "cfg": vars(args),
            }
            torch.save(payload, tmp)
            os.replace(tmp, cp)
            log(f"[ckpt] saved {cp} (step={st})", is_main)
        if is_ddp:
            dist.barrier()
        return cp

    if (not args.smoke) and (not args.skip_init_diag) and cur_step in diag_steps:
        if is_main:
            run_diag(cur_step)
        if is_ddp:
            dist.barrier()

    # DataLoader
    dataset = WdsLatents(Path(args.data_dir), cache=48)
    sampler = (
        DistributedResumableSampler(len(dataset), args.global_bs, args.seed, cur_step, rank, world)
        if is_ddp
        else ResumableSampler(len(dataset), args.global_bs, args.seed, cur_step)
    )
    loader = DataLoader(
        dataset, batch_size=local_bs, sampler=sampler,
        num_workers=args.num_workers, pin_memory=(dev.type == "cuda"),
        persistent_workers=(args.num_workers > 0), prefetch_factor=(4 if args.num_workers > 0 else None),
        multiprocessing_context=("spawn" if args.num_workers > 0 else None),
        worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(args.seed + 13579 + rank * 7919),
    )
    data_iter = iter(loader)

    # Fixed batch for Stage 2A v_img invariance check
    inv_batch = None
    inv_v_img0 = None
    if mode == "stage2a" and is_main:
        g_inv = torch.Generator().manual_seed(999)
        inv_x = torch.randn((4, 4, 32, 32), generator=g_inv, device=dev)
        inv_t = torch.full((4,), 0.5, device=dev)
        inv_y = torch.full((4,), NULL_LABEL, dtype=torch.long, device=dev)
        inv_c = torch.randn((4, 768), generator=g_inv, device=dev)
        inv_batch = (inv_x, inv_t, inv_y, inv_c)
        with torch.no_grad():
            was_y = raw_model.sit.y_embedder.training
            raw_model.sit.y_embedder.eval()
            inv_v_img0, _, _ = raw_model(inv_x, inv_t, inv_y, inv_c, return_proj=False, compute_v_cls=False)
            raw_model.sit.y_embedder.train(was_y)

    t_start = time.time()
    t_last_log = t_start
    steps_since_log = 0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Persistent GPU scalar accumulators (ZERO per-microbatch .item() CUDA-CPU syncs!)
    acc_keys = ("img", "sem", "repa", "tot", "raw_rms", "norm_rms", "ref_rms", "cos")
    acc_t = {k: torch.zeros((), device=dev, dtype=torch.float32) for k in acc_keys}
    zero_t = torch.zeros((), device=dev, dtype=torch.float32)

    while cur_step < args.stop_step:
        imgs_u8, lat_raw, y_all = next(data_iter)
        in_warmup = (mode in ("stage1_nolsem_sc", "coreg_full_sc", "stage1_nolsem_sc_norepa_dino")) and (cur_step < args.warmup_steps)
        if (not in_warmup) and mode in ("stage1_nolsem_sc", "coreg_full_sc", "stage1_nolsem_sc_norepa_dino") and (not run3_post_ready):
            _setup_post_warmup_ddp()
        want_log = ((cur_step + 1) % args.log_every == 0) or ((cur_step + 1) == args.stop_step)
        opt.zero_grad(set_to_none=True)

        # Auto microbatch backoff loop (if OOM, shrink micro_bs and retry this exact batch)
        while True:
            try:
                for k in acc_keys:
                    acc_t[k].zero_()
                last_c0_for_mef: torch.Tensor | None = None
                for m0 in range(0, local_bs, micro_bs):
                    m1 = m0 + micro_bs
                    is_last_mb = (m1 >= local_bs)
                    scale_mb = float(micro_bs) / float(local_bs)
                    img_b = imgs_u8[m0:m1].to(dev, non_blocking=True)
                    z0_b = _decode_moments_to_z0(lat_raw[m0:m1].to(dev, non_blocking=True))
                    y_b = y_all[m0:m1].to(dev, non_blocking=True, dtype=torch.long)

                    inp_dino = preprocess_u8_to_dino224(img_b, dino_mean, dino_std)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        h7 = fwd_dino_early(inp_dino)
                        h_cls_f, h_patch_f = fwd_repa_tail(h7)
                    h_cls_f_f32 = h_cls_f.float()
                    h_patch_norm = F.normalize(h_patch_f.float(), dim=-1) if uses_repa_loss else None

                    # DDP no_sync() on non-final microbatches for true overlap on the final microbatch!
                    sit_sync_ctx = (
                        ddp_sit_active.no_sync()
                        if (use_ddp_overlap and not is_last_mb and ddp_sit_active is not None)
                        else contextlib.nullcontext()
                    )
                    vreg_sync_ctx = (
                        ddp_vreg_active.no_sync()
                        if (use_ddp_overlap and not is_last_mb and ddp_vreg_active is not None and not in_warmup)
                        else contextlib.nullcontext()
                    )
                    head_sync_ctx = (
                        ddp_head_c.no_sync()
                        if (use_ddp_overlap and not is_last_mb and mode == "stage2a" and isinstance(ddp_head_c, DDP))
                        else contextlib.nullcontext()
                    )

                    with sit_sync_ctx, vreg_sync_ctx, head_sync_ctx:
                        if in_warmup:
                            # Physically skip vreg_tail fwd & bwd during warmup!
                            c0 = h_cls_f_f32.detach()
                            raw_rms_b = ref_rms_b = h_cls_f_f32.pow(2).mean(-1).sqrt()
                            cos_b = torch.ones_like(raw_rms_b)
                        elif mode in ("stage2a", "stage2b"):
                            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                                u_cur, _ = vreg_tail(h7)
                            c0, raw_rms_b, ref_rms_b = apply_reference_rms_constraint(u_cur.float(), h_cls_f_f32, eps=1e-6)
                            c0 = c0.detach()
                            cos_b = F.cosine_similarity(c0, h_cls_f_f32, dim=-1)
                        else:
                            # Post-warmup co-evolution (1 fwd / 1 bwd, skips log_sigma_head completely!)
                            assert fwd_vreg_exec is not None
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                                u_cur, _ = fwd_vreg_exec(h7)
                            c0, raw_rms_b, ref_rms_b = apply_reference_rms_constraint(u_cur.float(), h_cls_f_f32, eps=1e-6)
                            cos_b = F.cosine_similarity(c0.detach(), h_cls_f_f32, dim=-1)

                        if want_log and is_last_mb:
                            last_c0_for_mef = c0.detach()

                        # Shared Flow Matching noise & timesteps
                        t_b = torch.rand((micro_bs,), device=dev, dtype=torch.float32)
                        t_img = t_b.view(-1, 1, 1, 1)
                        t_cls = t_b.view(-1, 1)
                        eps_x = torch.randn_like(z0_b)
                        eps_c = torch.randn_like(c0)
                        x_t = (1.0 - t_img) * z0_b + t_img * eps_x
                        c_t = (1.0 - t_cls) * c0 + t_cls * eps_c
                        v_x_tgt = eps_x - z0_b

                        l_img_t = l_sem_t = l_repa_t = zero_t
                        if mode == "stage2a":
                            assert fwd_cls_trunk is not None and ddp_head_c is not None
                            v_c_tgt = eps_c - c0
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                                h_cls_mod = fwd_cls_trunk(x_t, t_b, y_b, c_t)
                                v_c = ddp_head_c(h_cls_mod)
                            loss_sem = ((v_c.float() - v_c_tgt) ** 2).mean()
                            loss = loss_sem
                            l_sem_t = loss_sem.detach()
                        elif mode in ("stage1_nolsem_sc", "stage1_nolsem_sc_norepa_dino"):
                            # Zero L_sem: skips final_linear_cls, eps_c - c0, and L_sem completely!
                            # Run 3 post-warmup uses Run3CombinedWrapper (shared x_tok & cond, 1 bwd, 0.0 REPA->DINO)!
                            assert fwd_sit_exec is not None and h_patch_norm is not None
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                                v_img, h_proj = fwd_sit_exec(x_t, t_b, y_b, c_t)
                            loss_img = ((v_img.float() - v_x_tgt) ** 2).mean()
                            loss_repa = -(F.normalize(h_proj.float(), dim=-1) * h_patch_norm).sum(dim=-1).mean()
                            loss = loss_img + args.lam_repa * loss_repa
                            l_img_t, l_repa_t = loss_img.detach(), loss_repa.detach()
                        else:  # coreg_full_sc or stage2b
                            assert fwd_sit_exec is not None and h_patch_norm is not None
                            v_c_tgt = eps_c - c0
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                                v_img, v_c, h_proj = fwd_sit_exec(x_t, t_b, y_b, c_t)
                            loss_img = ((v_img.float() - v_x_tgt) ** 2).mean()
                            loss_sem = ((v_c.float() - v_c_tgt) ** 2).mean()
                            loss_repa = -(F.normalize(h_proj.float(), dim=-1) * h_patch_norm).sum(dim=-1).mean()
                            loss = loss_img + args.beta * loss_sem + args.lam_repa * loss_repa
                            l_img_t, l_sem_t, l_repa_t = loss_img.detach(), loss_sem.detach(), loss_repa.detach()

                        (loss * scale_mb).backward()

                    with torch.no_grad():
                        acc_t["img"].add_(l_img_t, alpha=scale_mb)
                        acc_t["sem"].add_(l_sem_t, alpha=scale_mb)
                        acc_t["repa"].add_(l_repa_t, alpha=scale_mb)
                        acc_t["tot"].add_(loss.detach(), alpha=scale_mb)
                        acc_t["raw_rms"].add_(raw_rms_b.detach().mean(), alpha=scale_mb)
                        acc_t["norm_rms"].add_(c0.detach().pow(2).mean(-1).sqrt().mean(), alpha=scale_mb)
                        acc_t["ref_rms"].add_(ref_rms_b.detach().mean(), alpha=scale_mb)
                        acc_t["cos"].add_(cos_b.detach().mean(), alpha=scale_mb)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if micro_bs <= 4:
                    raise
                new_mb = micro_bs // 2
                while local_bs % new_mb != 0 and new_mb > 1:
                    new_mb //= 2
                log(f"[OOM backoff] micro_bs {micro_bs} -> {new_mb} at step {cur_step}", is_main)
                micro_bs = new_mb

        # Sync gradients manually ONLY when --no-ddp-overlap fallback is requested
        active_params = sit_trainable + (dino_trainable if not in_warmup else [])
        if is_ddp and not use_ddp_overlap:
            allreduce_mean_grads_(active_params, world)

        # Keep clip_grad_norm_ tensors on GPU (no .item() sync except on want_log steps!)
        gn_sit_t = torch.nn.utils.clip_grad_norm_(sit_trainable, 1.0, foreach=True) if sit_trainable else zero_t
        gn_dino_t = torch.nn.utils.clip_grad_norm_(dino_trainable, 1.0, foreach=True) if (dino_trainable and not in_warmup) else zero_t

        opt.step()
        update_ema()
        cur_step += 1
        steps_since_log += 1

        # Exact warmup exit assertion (step == warmup_steps)
        if cur_step == args.warmup_steps and mode in ("stage1_nolsem_sc", "coreg_full_sc", "stage1_nolsem_sc_norepa_dino"):
            assert param_checksum(vreg_tail.parameters()) == vreg_tail_cs0, "vreg_tail moved during warmup!"
            vreg_opt_entries = sum(1 for p in dino_no_sig_params if p in opt.state)
            assert vreg_opt_entries == 0, f"vreg_tail AdamW state not empty after warmup: {vreg_opt_entries}"
            log(f"[audit warmup end {cur_step}] vreg_tail diff=0.0, AdamW entries=0 OK", is_main)

        if want_log:
            gn_sit = float(gn_sit_t.item())
            gn_dino = float(gn_dino_t.item())
            vals = {k: float(acc_t[k].item()) for k in acc_keys}
            if not (math.isfinite(vals["tot"]) and math.isfinite(gn_sit) and math.isfinite(gn_dino)):
                if is_main:
                    (run_dir / "nonfinite_failure.json").write_text(
                        json.dumps({"step": cur_step, "loss": vals["tot"], "gn_sit": gn_sit, "gn_dino": gn_dino}, indent=2)
                    )
                raise RuntimeError(f"Non-finite loss/grad at step {cur_step}: loss={vals['tot']} gn_sit={gn_sit} gn_dino={gn_dino}")
            mef_b = mean_energy_frac(last_c0_for_mef) if last_c0_for_mef is not None else 0.0
            now = time.time()
            sps = steps_since_log / max(now - t_last_log, 1e-6)
            vram = torch.cuda.max_memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
            if is_main:
                with open(csv_p, "a", newline="") as f:
                    csv.writer(f).writerow([
                        cur_step, mode, round(vals["img"], 5), round(vals["sem"], 5), round(vals["repa"], 5), round(vals["tot"], 5),
                        round(gn_sit, 4), round(gn_dino, 4), round(vals["raw_rms"], 4), round(vals["norm_rms"], 4), round(vals["ref_rms"], 4),
                        round(mef_b, 5), round(vals["cos"], 4), micro_bs, round(sps, 3), round(now - t_start, 1), round(vram, 2),
                    ])
                if state_dir:
                    (state_dir / f"{args.run_name}.alive").touch()
                log(
                    f"[{args.run_name}] {cur_step:>6d}/{args.stop_step} img={vals['img']:.4f} sem={vals['sem']:.4f} "
                    f"repa={vals['repa']:.4f} gn={gn_sit:.2f}/{gn_dino:.2f} rms={vals['raw_rms']:.3f}/{vals['norm_rms']:.3f} "
                    f"mEf={mef_b:.4f} cos={vals['cos']:.3f} mb={micro_bs} {sps:.2f} it/s vram={vram:.1f}G",
                    is_main,
                )
            t_last_log = now
            steps_since_log = 0

        # Periodic / dense diagnostics
        want_diag = (not args.smoke) and (
            (args.diag_every > 0 and cur_step % args.diag_every == 0)
            or (args.diag_every == 0 and cur_step in diag_steps)
            or cur_step == args.stop_step
        )
        if want_diag:
            collapse = False
            if is_main:
                rec = run_diag(cur_step)
                collapse = bool(rec["collapse_alert"])
            if is_ddp:
                flag_t = torch.tensor([1 if collapse else 0], device=dev)
                dist.broadcast(flag_t, src=0)
                collapse = bool(flag_t.item())
                dist.barrier()
            if collapse and args.stop_on_collapse:
                save_ckpt(cur_step, f"collapse_{cur_step:07d}.pt")
                if is_main and state_dir:
                    (state_dir / f"{args.run_name}.ended").write_text(f"stopped_collapse@{cur_step}\n")
                log(f"[STOP ON COLLAPSE] mEf > 0.50 at step {cur_step}", is_main)
                if is_ddp:
                    dist.destroy_process_group()
                return

        # Milestone & resumable checkpoints
        if (not args.smoke) and (cur_step in save_steps):
            save_ckpt(cur_step, f"{cur_step:07d}.pt")
        if (not args.smoke) and (cur_step % args.ckpt_every == 0 or cur_step == args.stop_step):
            save_ckpt(cur_step, "latest.pt")

    # Final invariant audits
    assert param_checksum(repa_tail.parameters()) == repa_tail_cs0, "repa_tail drifted!"
    assert param_checksum(dino_early.parameters()) == dino_early_cs0, "dino_early drifted!"
    assert param_checksum(vreg_tail.log_sigma_head.parameters()) == log_sigma_cs0, "log_sigma_head drifted!"
    if is_stage1_nolsem:
        assert param_checksum(head_c_params) == 0.0, "final_linear_cls must stay exact 0.0 in Stage 1!"
    if mode in ("stage2a", "stage2b"):
        assert param_checksum(vreg_tail.parameters()) == vreg_tail_cs0, "DINO drifted in Stage 2!"
    if mode == "stage2a":
        assert param_checksum(non_head_sit_params) == non_head_sit_cs0, "Non-head SiT drifted in Stage 2A!"
        if is_main and inv_batch is not None and inv_v_img0 is not None:
            with torch.no_grad():
                raw_model.sit.y_embedder.eval()
                inv_v_img1, _, _ = raw_model(*inv_batch, return_proj=False, compute_v_cls=False)
            max_diff = float((inv_v_img1 - inv_v_img0).abs().max().item())
            assert max_diff == 0.0, f"Stage 2A altered v_img: max_diff={max_diff}"
            log(f"[audit stage2a] non_head_sit diff=0.0, DINO diff=0.0, v_img diff={max_diff} OK", is_main)

    if args.smoke:
        save_ckpt(cur_step, f"{cur_step:07d}.pt")
    elif cur_step not in save_steps:
        save_ckpt(cur_step, f"{cur_step:07d}.pt")

    if is_main and state_dir:
        (state_dir / f"{args.run_name}.ended").write_text(f"finished@{cur_step}\n")
    log(f"[DONE] {args.run_name} mode={mode} reached step {cur_step} in {(time.time() - t_start)/60:.1f} min", is_main)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
