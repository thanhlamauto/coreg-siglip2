#!/usr/bin/env python3
"""1-Stage Decoupled Co-Evolution DDP Trainer (Option 1 + 13.53M Online Detached Prior).

Single training stage (NO Stage 2A/2B/2C post-hoc wait!):
  - Adaptive Encoder (DINOv2-B/14 last 4 blocks + exact per-sample SC):
      * 0 -> warmup_steps (default 5K): vreg_tail fwd/bwd physically skipped (0 grad, 0 Adam state).
      * Post-warmup: updated ONLY by L_img (plus indirect REPA as in P17v2). ZERO L_sem, ZERO L_prior.
  - Generator (SiT-B/2 or SiT-XL/2 REG backbone):
      * final_linear_cls & L_sem physically skipped via MainNoClsWrapper (compute_v_cls=False).
      * p_drop_c = 0.0 (Option 1 default; clean optional ablation hook ready).
  - Online Detached Flow Prior (13,526,528-param AdaLNResMLPPrior):
      * Input is strictly c0.detach() -> 0.000 gradient to DINO or SiT.
      * class_dropout_prob = 0.10 -> unlocks Prior-CFG (+0 SiT NFEs!) at every checkpoint.
      * Multi-time sampling k_times = 4 -> bs_prior = global_bs * 4 (= 1024/step).
      * Separate optimizer AdamW(lr=3e-4 constant, wd=1e-4, clip=1.0) & separate EMA (0.999).
      * Separate DDP wrapper + separate backward() call (zero unused-param conflicts).

100% offline. Single-node DDP via torchrun (1/2/4/8 GPUs) or single GPU.
"""
from __future__ import annotations

import argparse
import concurrent.futures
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

from m2_wds_dataset import DistributedResumableSampler, ResumableSampler, WdsLatents, raise_nofile, worker_init_fn
from models_fast import (
    SD_VAE_SCALE,
    SIGMAS,
    FastREGSiT,
    MainNoClsWrapper,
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
from unified import PriorGate, UnifiedPrior, UnifiedWrapper, drift, grad_alignment, lam_prior_at, pf_prob_at, prior_forcing
from online_prior import (
    AdaLNResMLPPrior,
    eval_prior_val_loss,
    prior_fm_loss,
    sample_prior_euler,
)

# torch 2.7.1: compiling a DDP-wrapped SiT with DDPOptimizer on returns wrong gradients (2-4x norm, loss spikes).
torch._dynamo.config.optimize_ddp = False

DENSE_DIAG_STEPS = {0, 5_000, 10_000, 15_000, 20_000, 25_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000, 90_000, 100_000}


def log(msg: str, is_main: bool = True) -> None:
    if is_main:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _wandb_log(wb_run: Any, data: dict[str, Any], step: int) -> None:
    if wb_run is None:
        return
    try:
        wb_run.log(data, step=step)
    except Exception as e:
        log(f"[wandb warn] log failed at step {step}: {e}", True)


def _cosine_lr(step_1based: int, total_steps: int, base_lr: float, min_lr: float) -> float:
    frac = min(max(float(step_1based) / float(max(total_steps, 1)), 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * frac))


def _decode_moments_to_z0(lat_raw: torch.Tensor, scale: float = SD_VAE_SCALE) -> torch.Tensor:
    """Sample SD-VAE latent z_0 from cached fp16 [mean, std] (B, 8, 32, 32) or (B, 4, 32, 32) directly."""
    lf = lat_raw.float()
    if lf.shape[1] == 8:
        mean, std = lf.chunk(2, dim=1)
        return (mean + std * torch.randn_like(mean)) * scale
    return lf * scale


def cls_noise_scale(cur_step: int, mode: str, dino_freeze_step: int, ramp_steps: int) -> float:
    """t_cls = scale * t_b. clean_ramp: 1 before the DINO freeze, then linear 1 -> 0 over ramp_steps, then exactly 0."""
    if mode == "clean":  # clean CLS from step 0
        return 0.0
    if mode == "none" or cur_step < dino_freeze_step:
        return 1.0
    if mode == "clean_ramp":
        return max(0.0, 1.0 - (cur_step - dino_freeze_step) / max(1, ramp_steps))
    raise ValueError(f"Unknown --async-cls-mode: {mode}")


def _compute_main_losses(
    v_img: torch.Tensor,
    v_x_tgt: torch.Tensor,
    h_proj: torch.Tensor,
    h_patch_f: torch.Tensor,
    lam_repa: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused image velocity MSE + cosine REPA alignment loss without 100MB fp32 temporaries."""
    loss_img = ((v_img.float() - v_x_tgt) ** 2).mean()
    loss_repa = -(F.normalize(h_proj.float(), dim=-1) * F.normalize(h_patch_f.float(), dim=-1)).sum(dim=-1).mean()
    return loss_img, loss_repa, loss_img + lam_repa * loss_repa


def _cpu_copy_tree(obj: Any) -> Any:
    """Deep-copy state_dict / optimizer trees into independent CPU memory for race-free async saving."""
    if torch.is_tensor(obj):
        return obj.detach().to(device="cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_copy_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_copy_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_copy_tree(v) for v in obj)
    return copy.deepcopy(obj)


def _parse_steps(s: str) -> set[int]:
    if not s.strip():
        return set()
    return {int(x.strip()) for x in s.split(",") if x.strip()}


def _wrap_ddp(mod: nn.Module, local_rank: int, is_ddp: bool, use_bf16_hook: bool = True) -> nn.Module:
    if not is_ddp:
        return mod
    is_cuda = torch.cuda.is_available() and dist.get_backend() == "nccl"
    ddp = DDP(
        mod,
        device_ids=[local_rank] if is_cuda else None,
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        find_unused_parameters=False,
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


def _load_eval_assets(eval_dir: Path):
    val_b = torch.load(eval_dir / "val_2048_latents.pt", map_location="cpu", weights_only=True)
    in500_b = torch.load(eval_dir / "imagenette500_probe.pt", map_location="cpu", weights_only=True)
    val_rgb = torch.load(eval_dir / "val_2048_rgb224_u8.pt", map_location="cpu", weights_only=True)
    in500_rgb = torch.load(eval_dir / "in500_rgb224_u8.pt", map_location="cpu", weights_only=True)
    g_val = torch.Generator().manual_seed(2_234_567)
    val_eps_c = torch.randn((len(val_b["x0"]), 768), generator=g_val)
    return val_b, in500_b, val_rgb, in500_rgb, val_eps_c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="B", choices=("B", "L", "XL"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--repa-dir", required=True)
    ap.add_argument("--state-dir", default="")
    ap.add_argument("--init-from", default="", help="Optional Stage 1 checkpoint to resume/branch from")
    ap.add_argument("--stop-step", type=int, default=100_000)
    ap.add_argument("--warmup-steps", type=int, default=5_000)
    ap.add_argument("--global-bs", type=int, default=256)
    ap.add_argument("--micro-bs", type=int, default=int(os.environ.get("MICRO_BS") or 0), help="0 = auto by VRAM (backoff on OOM)")
    ap.add_argument("--lr-sit", type=float, default=1e-4)
    ap.add_argument("--lr-dino", type=float, default=2e-5)
    ap.add_argument("--lam-repa", type=float, default=0.5)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--num-unfrozen", type=int, default=4)
    ap.add_argument("--p-drop-c", type=float, default=0.0, help="Option 1 default = 0.0 (disabled)")
    ap.add_argument("--dino-freeze-step", type=int, default=0, help="If > 0, freeze vreg_tail (eval, no_grad, no DDP) at cur_step >= this")
    ap.add_argument("--async-cls-mode", default="none", choices=("none", "clean", "clean_ramp"), help="none: t_c = t. clean: t_c = 0 from step 0. clean_ramp: t_c = t until the DINO freeze, then ramps to clean CLS (t_c = 0)")
    ap.add_argument("--cls-ramp-steps", type=int, default=5_000, help="clean_ramp: steps after --dino-freeze-step for t_c to go from t to 0")
    # Online Detached Flow Prior (default = exact 13,526,528 params)
    ap.add_argument("--prior-hidden", type=int, default=1024)
    ap.add_argument("--prior-cond", type=int, default=256)
    ap.add_argument("--prior-mlp", type=int, default=512)
    ap.add_argument("--prior-depth", type=int, default=6)
    ap.add_argument("--prior-drop-y", type=float, default=0.10)
    ap.add_argument("--prior-k-times", type=int, default=4)
    ap.add_argument("--lr-prior", type=float, default=3e-4)
    ap.add_argument("--wd-prior", type=float, default=1e-4)
    ap.add_argument("--ema-prior", type=float, default=0.999)
    ap.add_argument("--prior-start-step", type=int, default=0)
    ap.add_argument("--reset-prior", action="store_true", help="With --init-from: ignore the checkpoint's prior, so every arm trains the same fresh prior")
    ap.add_argument("--prior-cooldown-steps", type=int, default=0, help="Extra frozen-DINO prior-only cosine cooldown steps after stop-step")
    ap.add_argument("--prior-cooldown-min-lr", type=float, default=1e-5)
    ap.add_argument("--unified", action="store_true", help="No separate prior: SiT predicts the CLS velocity on one token through a 1.77M gate, trained jointly")
    ap.add_argument("--lam-prior", type=float, default=0.05, help="weight of the prior loss while DINO is trained")
    ap.add_argument("--lam-prior-frozen", type=float, default=0.20, help="weight of the prior loss after --dino-freeze-step")
    ap.add_argument("--lam-prior-frozen-ramp", type=int, default=5_000)
    ap.add_argument("--prior-ramp-steps", type=int, default=1_000, help="linear ramp of lam-prior and of the gate lr from step 0")
    # Optional fault-tolerant rank-0 W&B logging
    ap.add_argument("--wandb-project", default="")
    ap.add_argument("--wandb-entity", default="")
    ap.add_argument("--wandb-run-name", default="")
    ap.add_argument("--wandb-id", default="")
    # Schedule & logging
    ap.add_argument("--save-steps", default="25000,50000,75000,100000")
    ap.add_argument("--ckpt-every", type=int, default=2_500)
    ap.add_argument("--diag-steps", default="")
    ap.add_argument("--diag-every", type=int, default=5_000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--num-workers", type=int, default=int(os.environ.get("NUM_WORKERS") or 4))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--compile-mode", default=os.environ.get("COMPILE_MODE") or "model", choices=("model", "block"),
        help="block: compile each transformer block and leave DDP eager, so gradients are sent while backward runs",
    )
    ap.add_argument("--no-bf16-comm", action="store_true")
    ap.add_argument("--skip-init-diag", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="extra gradient assertions at every step")
    ap.add_argument("--pf-prob", type=float, default=0.0, help="Prior-Forcing: after the DINO freeze this share of samples gets a 1-step EMA prior prediction as CLS")
    ap.add_argument("--pf-ramp", type=int, default=5000)
    ap.add_argument("--pf-smin", type=float, default=0.05)
    ap.add_argument("--pf-smax", type=float, default=0.30)
    args = ap.parse_args()
    if not args.unified or args.dino_freeze_step <= 0 or args.prior_cooldown_steps > 0 or args.prior_start_step > 0:
        ap.error("this trainer needs --unified and --dino-freeze-step > 0, without a cooldown or --prior-start-step")
    selfcheck, args.smoke = args.smoke, False
    if args.async_cls_mode == "clean_ramp" and args.dino_freeze_step <= 0:
        ap.error("--async-cls-mode clean_ramp needs --dino-freeze-step > 0")

    # Distributed setup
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

    if args.smoke:
        args.log_every = min(args.log_every, 5)
        args.ckpt_every = 1_000_000
        args.skip_init_diag = True

    prior_cfg: dict[str, Any] = {
        "cls_dim": 768,
        "hidden_dim": args.prior_hidden,
        "cond_dim": args.prior_cond,
        "mlp_dim": args.prior_mlp,
        "depth": args.prior_depth,
        "num_classes": 1000,
        "class_dropout_prob": args.prior_drop_y,
    }
    save_steps = _parse_steps(args.save_steps)
    diag_steps = _parse_steps(args.diag_steps) if args.diag_steps else set(DENSE_DIAG_STEPS)

    # Build DINOv2-B/14 stack
    dino_early, repa_tail, vreg_tail, dino_mean, dino_std = build_dino_stack(dev, num_unfrozen=args.num_unfrozen)
    for p in vreg_tail.parameters():
        p.requires_grad = True
    for p in vreg_tail.log_sigma_head.parameters():
        p.requires_grad = False  # NEVER used

    # Build SiT + EMA
    raw_model = build_fast_reg_sit(args.repa_dir, size=args.arch, seed=args.seed).to(dev)
    ema_model = build_fast_reg_sit(args.repa_dir, size=args.arch, seed=args.seed).to(dev).eval().requires_grad_(False)
    ema_model.load_state_dict(raw_model.state_dict(), strict=True)

    # Build Online Detached Flow Prior + EMA (0.999)
    torch.manual_seed(args.seed + 777)
    if args.unified:
        prior_cfg = {"unified": True, "k_tokens": 1}
        prior_model = PriorGate(int(raw_model.sit.x_embedder.proj.out_channels)).to(dev).train()
        ema_prior = PriorGate(int(raw_model.sit.x_embedder.proj.out_channels)).to(dev).eval().requires_grad_(False)
    else:
        prior_model = AdaLNResMLPPrior(**prior_cfg).to(dev).train()
        ema_prior = AdaLNResMLPPrior(**prior_cfg).to(dev).eval().requires_grad_(False)
    ema_prior.load_state_dict(prior_model.state_dict(), strict=True)
    n_prior_params = sum(p.numel() for p in prior_model.parameters())

    if is_main:
        cfg_save = {
            **vars(args),
            "prior_cfg": prior_cfg,
            "n_prior_params": n_prior_params,
            "world_size": world,
            "local_bs": local_bs,
            "micro_bs_init": micro_bs,
        }
        (run_dir / "config.json").write_text(json.dumps(cfg_save, indent=2))
        log(
            f"[start] run={args.run_name} arch={args.arch} world={world} local_bs={local_bs} mb={micro_bs} "
            f"stop={args.stop_step} dino_freeze={args.dino_freeze_step} async_cls={args.async_cls_mode} "
            f"cls_ramp={args.cls_ramp_steps} p_drop_c={args.p_drop_c} prior={n_prior_params/1e6:.2f}M "
            f"k={args.prior_k_times} lr_prior={args.lr_prior:.1e} ema_prior={args.ema_prior} "
            f"cooldown={args.prior_cooldown_steps}",
            is_main,
        )

    wb_run: Any = None
    if is_main and args.wandb_project:
        try:
            import wandb

            wb_run = wandb.init(
                project=args.wandb_project,
                entity=(args.wandb_entity or None),
                name=(args.wandb_run_name or args.run_name),
                id=(args.wandb_id or None),
                resume="allow",
                allow_val_change=True,  # stop_step differs between milestone segments
                config=cfg_save,
            )
            log(f"[wandb] initialized project={args.wandb_project} name={args.wandb_run_name or args.run_name} id={getattr(wb_run, 'id', None)}", is_main)
        except Exception as e:
            wb_run = None
            log(f"[wandb warn] init skipped: {e}", is_main)

    # Resolve checkpoint (resume latest.pt > --init-from)
    cur_step = 0
    prior_cooldown_done = 0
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
        if args.reset_prior and src_ckpt != local_latest:  # a resume from latest.pt keeps its own prior
            for k in ("prior", "ema_prior", "opt_prior", "prior_cooldown_done"):
                ck.pop(k, None)
        ck_model_sd = strip_sd_keys(ck["model"])
        ck_ema_sd = strip_sd_keys(ck["ema"]) if "ema" in ck else ck_model_sd
        assert infer_sit_size(ck_model_sd) == args.arch, f"Checkpoint arch != {args.arch}"
        raw_model.load_state_dict(ck_model_sd, strict=True)
        ema_model.load_state_dict(ck_ema_sd, strict=True)
        if ck.get("vreg_tail") is not None:
            vreg_tail.load_state_dict(strip_sd_keys(ck["vreg_tail"]), strict=True)
        if ck.get("prior") is not None:
            prior_model.load_state_dict(strip_sd_keys(ck["prior"]), strict=True)
        if ck.get("ema_prior") is not None:
            ema_prior.load_state_dict(strip_sd_keys(ck["ema_prior"]), strict=True)
        if args.unified and ck.get("prior") is None:
            prior_model.init_from(raw_model)
            ema_prior.load_state_dict(prior_model.state_dict(), strict=True)
        cur_step = int(ck.get("steps", 0))
        prior_cooldown_done = int(ck.get("prior_cooldown_done", 0))
        log(
            f"[load] {src_ckpt} step={cur_step} has_prior={ck.get('prior') is not None} "
            f"cooldown_done={prior_cooldown_done}",
            is_main,
        )
    else:
        prior_model.init_from(raw_model)
        ema_prior.load_state_dict(prior_model.state_dict(), strict=True)
        assert torch.equal(prior_model.prior_in_proj.weight, raw_model.cls_projectors2.weight) and torch.equal(prior_model.prior_skip.weight, torch.eye(768, device=dev))
        log("[init] fresh start: gate input projection copied from the SiT CLS projection, skip = I, output head = 0", is_main)

    if args.smoke:
        args.stop_step = cur_step + 20
        target_cooldown_steps = min(max(0, args.prior_cooldown_steps), 5)
    else:
        target_cooldown_steps = max(0, args.prior_cooldown_steps)

    # Parameter groups (strictly separate optimizers for main vs online prior!)
    sit_all_params = list(raw_model.parameters())
    head_c_params = list(raw_model.final_linear_cls.parameters())
    head_c_ids = {id(p) for p in head_c_params}
    non_head_sit_params = [p for p in sit_all_params if id(p) not in head_c_ids]
    dino_no_sig_params = [p for n, p in vreg_tail.named_parameters() if not n.startswith("log_sigma_head.")]
    dino_all_params = list(vreg_tail.parameters())
    prior_params = list(prior_model.parameters())

    for p in head_c_params:
        p.requires_grad = False  # ZERO L_sem -> final_linear_cls strictly unused & stays exact 0.0

    use_fused = dev.type == "cuda"
    opt = torch.optim.AdamW(
        [
            {"params": sit_all_params, "lr": args.lr_sit, "name": "sit"},
            {"params": dino_no_sig_params, "lr": args.lr_dino, "name": "dino_vreg"},
        ],
        betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=use_fused,
    )
    opt_prior = torch.optim.AdamW(
        prior_params, lr=args.lr_prior, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.wd_prior, fused=use_fused,
    )
    opt_note = "fresh"
    if ck is not None and ck.get("opt") is not None:
        try:
            opt.load_state_dict(ck["opt"])
            opt_note = "loaded_main"
        except Exception as e:
            if not args.smoke:
                raise RuntimeError(f"Main AdamW restore failed: {e}") from e
            opt_note = f"smoke_fresh({e})"
    if ck is not None and ck.get("opt_prior") is not None:
        try:
            opt_prior.load_state_dict(ck["opt_prior"])
            opt_note += "+prior"
        except Exception as e:
            log(f"[warn] opt_prior restore skipped: {e}", is_main)
    opt.param_groups[0]["lr"] = args.lr_sit
    opt.param_groups[1]["lr"] = args.lr_dino
    opt_prior.param_groups[0]["lr"] = args.lr_prior

    # Restore RNG if resuming exact same world_size
    resumed_rng = False
    if ck is not None:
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
    del ck
    gc.collect()

    if not resumed_rng:
        torch.manual_seed(args.seed + cur_step + rank * 1009)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + cur_step + rank * 1009)
        np.random.seed(args.seed + cur_step + rank * 1009)

    if is_ddp:
        with torch.no_grad():
            for p in sit_all_params + dino_all_params + prior_params:
                dist.broadcast(p.data, src=0)

    # Immutable checksums
    repa_tail_cs0 = param_checksum(repa_tail.parameters())
    dino_early_cs0 = param_checksum(dino_early.parameters())
    head_c_cs0 = param_checksum(head_c_params)
    vreg_tail_cs0 = param_checksum(vreg_tail.parameters())
    log_sigma_cs0 = param_checksum(vreg_tail.log_sigma_head.parameters())
    assert head_c_cs0 == 0.0, f"final_linear_cls must remain exact zero init (got {head_c_cs0})"

    # EMA parameter pairs (skip frozen final_linear_cls in SiT EMA)
    raw_named = dict(raw_model.named_parameters())
    ema_pairs = [(ep, raw_named[en]) for en, ep in ema_model.named_parameters() if not en.startswith("final_linear_cls.")]
    ema_eps_l = [ep for ep, _ in ema_pairs]
    ema_mps_l = [mp for _, mp in ema_pairs]
    ema_prior_l = list(ema_prior.parameters())
    ema_d = float(args.ema_decay)
    ema_pd = float(args.ema_prior)

    @torch.no_grad()
    def update_ema() -> None:
        torch._foreach_mul_(ema_eps_l, ema_d)
        torch._foreach_add_(ema_eps_l, [p.detach() for p in ema_mps_l], alpha=1.0 - ema_d)

    @torch.no_grad()
    def update_ema_prior() -> None:
        torch._foreach_mul_(ema_prior_l, ema_pd)
        torch._foreach_add_(ema_prior_l, [p.detach() for p in prior_params], alpha=1.0 - ema_pd)

    log(
        f"[params] opt={opt_note} sit_train={sum(p.numel() for p in non_head_sit_params)/1e6:.3f}M "
        f"dino_train={sum(p.numel() for p in dino_no_sig_params)/1e6:.3f}M prior={n_prior_params/1e6:.3f}M",
        is_main,
    )

    raw_model.train()
    prior_model.train()
    ema_prior_fn = UnifiedPrior(ema_model, ema_prior).eval() if args.unified else ema_prior
    raw_prior_fn = UnifiedPrior(raw_model, prior_model) if args.unified else prior_model

    pf_fn = None
    if args.pf_prob > 0:
        pf_fn = UnifiedPrior(ema_model, ema_prior).eval(); pf_gen = torch.Generator(device=dev).manual_seed(args.seed + 7_000_003 + cur_step + rank * 1009)   # own stream: the other random draws do not depend on prior-forcing
        if (not args.no_compile) and dev.type == "cuda":
            pf_fn.compile(dynamic=False)

    use_bf16_comm = not args.no_bf16_comm
    can_compile = (not args.no_compile) and dev.type == "cuda"

    def _compile_if(m: nn.Module, label: str, blocks: Any = None) -> nn.Module:
        """`blocks` (trained modules only): in block mode compile these in place and return the DDP module itself."""
        if not can_compile:
            return m
        if blocks is not None and args.compile_mode == "block":
            for b in blocks:
                b.compile(dynamic=False)  # in place: parameter names and state_dict keys do not change
            log(f"[compile] {len(blocks)} blocks of {label}", is_main)
            return m
        try:
            cm = torch.compile(m)
            log(f"[compile] enabled for {label}", is_main)
            return cm
        except Exception as e:
            log(f"[compile] skipped for {label} ({e})", is_main)
            return m

    fwd_dino_early = _compile_if(dino_early, "dino_early")
    fwd_repa_tail = _compile_if(repa_tail, "repa_tail")
    sit_submods = list(raw_model.sit.blocks) + list(raw_model.sit.projectors)
    if args.unified:
        uni_wrap = UnifiedWrapper(raw_model, prior_model, args.prior_k_times, dev.type == "cuda")
        if can_compile:
            uni_wrap.prior.compile(dynamic=False)
    ddp_sit_active = _wrap_ddp(uni_wrap if args.unified else MainNoClsWrapper(raw_model), local_rank, is_ddp, use_bf16_hook=use_bf16_comm)
    fwd_sit_exec = _compile_if(ddp_sit_active, "sit_nocls_ddp" if is_ddp else "sit_nocls", sit_submods)
    if not args.unified:
        ddp_prior = _wrap_ddp(prior_model, local_rank, is_ddp, use_bf16_hook=use_bf16_comm)
        fwd_prior_exec = _compile_if(ddp_prior, "online_prior_ddp" if is_ddp else "online_prior", prior_model.blocks)
    fwd_dino_prep = torch.compile(preprocess_u8_to_dino224) if can_compile else preprocess_u8_to_dino224
    fwd_main_losses = torch.compile(_compute_main_losses) if can_compile else _compute_main_losses

    ddp_vreg_active: nn.Module | None = None
    fwd_vreg_exec: nn.Module | None = None

    def _setup_vreg_ddp() -> None:
        nonlocal ddp_vreg_active, fwd_vreg_exec
        if fwd_vreg_exec is not None:
            return
        ddp_vreg_active = _wrap_ddp(vreg_tail, local_rank, is_ddp, use_bf16_hook=use_bf16_comm)
        fwd_vreg_exec = _compile_if(ddp_vreg_active, "vreg_tail_ddp" if is_ddp else "vreg_tail", vreg_tail.blocks)

    vreg_is_frozen = False
    vreg_freeze_cs0: float | None = None

    def _freeze_vreg_tail(st: int) -> None:
        nonlocal vreg_is_frozen, vreg_freeze_cs0
        if vreg_is_frozen:
            return
        vreg_tail.eval()
        for p in vreg_tail.parameters():
            p.requires_grad = False
            p.grad = None
        opt.param_groups[1]["lr"] = 0.0
        vreg_freeze_cs0 = param_checksum(vreg_tail.parameters())
        vreg_is_frozen = True
        cs_p = run_dir / "dino_freeze_checksum.json"
        if is_main and not cs_p.exists():
            cs_p.write_text(json.dumps({"step": st, "checksum": vreg_freeze_cs0}))
        elif is_main:
            old = json.loads(cs_p.read_text())
            assert old["checksum"] == vreg_freeze_cs0, f"frozen DINO differs from step {old['step']}: {old['checksum']} vs {vreg_freeze_cs0}"
        log(f"[dino-freeze] step={st} vreg_tail frozen (eval, no_grad, 0 grad/comm)", is_main)

    if args.dino_freeze_step > 0 and cur_step >= args.dino_freeze_step:
        _freeze_vreg_tail(cur_step)
    elif cur_step >= args.warmup_steps:
        _setup_vreg_ddp()

    # Eval assets (rank 0 only)
    val_b = in500_b = val_rgb = in500_rgb = val_eps_c = None
    if is_main and not args.smoke:
        val_b, in500_b, val_rgb, in500_rgb, val_eps_c = _load_eval_assets(Path(args.eval_dir))

    @torch.no_grad()
    def extract_cls(rgb_u8: torch.Tensor) -> dict[str, Any]:
        cls_l, raw_l, ref_l = [], [], []
        for b0 in range(0, len(rgb_u8), 128):
            b1 = min(b0 + 128, len(rgb_u8))
            inp = preprocess_u8_to_dino224(rgb_u8[b0:b1].to(dev), dino_mean, dino_std)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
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
        res_img, res_null, res_orc, res_clean = {}, {}, {}, {}
        for sig in SIGMAS:
            ti = tn = tc = 0.0
            for b0 in range(0, len(x0), 128):
                b1 = min(b0 + 128, len(x0))
                x0b, epb, yb = x0[b0:b1].to(dev), eps[b0:b1].to(dev), y_v[b0:b1].to(dev)
                c0b, epcb = c0_val[b0:b1].to(dev), val_eps_c[b0:b1].to(dev)
                xt = (1.0 - sig) * x0b + sig * epb
                ct = (1.0 - sig) * c0b + sig * epcb
                tt = torch.full((b1 - b0,), sig, device=dev, dtype=torch.float32)
                vz_tgt = epb - x0b
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    vz, _, _ = net(xt, tt, yb, cls_token=ct, return_proj=False, compute_v_cls=False)
                    vz_null, _, _ = net(xt, tt, yb, cls_token=epcb, return_proj=False, compute_v_cls=False)
                    vz_clean, _, _ = net(xt, tt, yb, cls_token=c0b, return_proj=False, compute_v_cls=False)
                nb = float(b1 - b0)
                ti += float(((vz.float() - vz_tgt) ** 2).mean().item()) * nb
                tn += float(((vz_null.float() - vz_tgt) ** 2).mean().item()) * nb
                tc += float(((vz_clean.float() - vz_tgt) ** 2).mean().item()) * nb
            N = float(len(x0))
            ri, rn = ti / N, tn / N
            res_img[f"s{sig:.1f}"] = round(ri, 5)
            res_null[f"s{sig:.1f}"] = round(rn, 5)
            res_orc[f"s{sig:.1f}"] = round(rn - ri, 5)
            res_clean[f"s{sig:.1f}"] = round(tc / N, 5)
        for d in (res_img, res_null, res_orc, res_clean):
            d["mean"] = round(float(np.mean(list(d.values()))), 5)
        if was_train:
            net.train()
        return {"img": res_img, "img_null": res_null, "oracle_utility": res_orc, "img_clean": res_clean}

    diag_p = run_dir / "diag.jsonl"
    csv_p = run_dir / "train_log.csv"
    fields = [
        "step", "loss_img", "loss_repa", "loss_main", "loss_prior",
        "grad_norm_sit", "grad_norm_dino", "grad_norm_prior",
        "raw_rms", "norm_rms", "ref_rms", "mEf_batch", "cos_frozen",
        "micro_bs", "steps_per_sec", "elapsed_sec", "peak_vram_gb", "cls_scale", "t_cls_max", "lam_prior", "pf_prob",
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
        val_lp = eval_prior_val_loss(ema_prior_fn, ci["c0"], val_b["y"].long(), device=dev)
        y_sample = torch.arange(1000, dtype=torch.long)
        cg = sample_prior_euler(ema_prior_fn, y_sample, n_steps=50, cfg_scale=1.0, seed=3_234_567, batch_size=1000, device=dev)
        uni_rec: dict[str, Any] = {}
        if args.unified:
            uni_rec["val_loss_prior_raw"] = round(eval_prior_val_loss(raw_prior_fn, ci["c0"], val_b["y"].long(), device=dev), 5)
            vl_raw = eval_val_vloss(raw_model, ci["c0"]); uni_rec["val_vloss_img_clean_raw"] = vl_raw["img_clean"]["mean"]
            uni_rec.update(grad_alignment(raw_model, raw_prior_fn, val_b["x0"], val_b["eps"], val_b["y"], ci["c0"], val_eps_c,
                                          cls_noise_scale(st, args.async_cls_mode, args.dino_freeze_step, args.cls_ramp_steps), dev))
            lam_st = lam_prior_at(st, args.lam_prior, args.prior_ramp_steps, args.lam_prior_frozen, args.dino_freeze_step, args.lam_prior_frozen_ramp)
            uni_rec["grad_ratio_eff"] = round(lam_st * uni_rec["grad_norm_ratio_prior_over_img"], 4)   # what the optimizer sees: after lambda
            if uni_rec["grad_ratio_eff"] >= 1.0:
                log(f"[WARN] step {st}: the prior gradient is {uni_rec['grad_ratio_eff']:.2f}x the image gradient on the shared blocks", True)
            uni_rec["val_vloss_img_noisy_raw"] = vl_raw["img"]["mean"]
            uni_rec["lr_dino"] = opt.param_groups[1]["lr"]
            uni_rec.update(drift(run_dir, st, ci["c0"], val_b["y"]))
            _wandb_log(wb_run, {f"diag/{k}": v for k, v in uni_rec.items() if not isinstance(v, list)}, step=st)
        rec: dict[str, Any] = {
            "step": st,
            "prior_cooldown_done": prior_cooldown_done,
            "val_vloss_img": vl_ema["img"],
            "val_vloss_img_null": vl_ema["img_null"],
            "val_vloss_img_clean": vl_ema["img_clean"],
            "oracle_utility_img": vl_ema["oracle_utility"],
            "val_loss_prior": round(val_lp, 5),
            **uni_rec,
            "prior_gen_rms": round(float(cg.pow(2).mean().sqrt().item()), 5),
            "prior_gen_mef": round(mean_energy_frac(cg), 5),
            "prior_gen_erank_pr": round(matrix_effective_rank(cg), 2),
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
        with open(diag_p, "a") as f:
            f.write(json.dumps(rec) + "\n")
        _wandb_log(
            wb_run,
            {
                "diag/val_vloss_img": vl_ema["img"]["mean"],
                "diag/val_vloss_img_null": vl_ema["img_null"]["mean"],
                "diag/val_vloss_img_clean": vl_ema["img_clean"]["mean"],
                "diag/oracle_utility_img": vl_ema["oracle_utility"]["mean"],
                "diag/val_loss_prior": rec["val_loss_prior"],
                "diag/prior_gen_rms": rec["prior_gen_rms"],
                "diag/prior_gen_mef": rec["prior_gen_mef"],
                "diag/prior_gen_erank_pr": rec["prior_gen_erank_pr"],
                "diag/raw_global_rms": ci["raw_global_rms"],
                "diag/norm_global_rms": ci["norm_global_rms"],
                "diag/mEf": ci["mEf"],
                "diag/mu_effective_rank": ci["mu_effective_rank"],
                "diag/cos_to_frozen_mean": ci["cos_to_frozen_mean"],
                "diag/in500_wc_var_frac": rec["in500_wc_var_frac"],
            },
            step=st + prior_cooldown_done,
        )
        log(
            f"[diag {st:>7d}] img={vl_ema['img']['mean']:.4f} val_img_clean={vl_ema['img_clean']['mean']:.4f} null={vl_ema['img_null']['mean']:.4f} "
            f"orcU={vl_ema['oracle_utility']['mean']:+.4f} priorV={val_lp:.4f} {({k: v for k, v in uni_rec.items() if not isinstance(v, list)} or '')} "
            f"pGen(rms={rec['prior_gen_rms']:.3f} eR={rec['prior_gen_erank_pr']:.1f}) "
            f"dino(mEf={ci['mEf']:.4f} eR={ci['mu_effective_rank']:.1f} cosF={ci['cos_to_frozen_mean']:.4f} wcF={rec['in500_wc_var_frac']:.3f})",
            is_main,
        )
        return rec

    ckpt_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1) if is_main else None
    pending_ckpt_fut: concurrent.futures.Future | None = None

    def _flush_async_ckpt() -> None:
        nonlocal pending_ckpt_fut
        if pending_ckpt_fut is not None:
            pending_ckpt_fut.result()
            pending_ckpt_fut = None

    def _write_ckpt_file(payload: dict[str, Any], cp: Path, st: int) -> None:
        tmp = cp.with_suffix(f".{os.getpid()}.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, cp)
        log(f"[ckpt] saved {cp} (step={st})", True)

    def save_ckpt(st: int, name: str, async_write: bool = False) -> Path:
        nonlocal pending_ckpt_fut
        cp = ckpt_dir / name
        rng_pr = None
        if is_ddp:
            rng_local = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(dev), "numpy": np.random.get_state()}
            rl = [None for _ in range(world)]
            dist.all_gather_object(rl, rng_local)
            rng_pr = {str(i): rl[i] for i in range(world)}
        if is_main:
            _flush_async_ckpt()
            payload: dict[str, Any] = {
                "model": _cpu_copy_tree(raw_model.state_dict()),
                "ema": _cpu_copy_tree(ema_model.state_dict()),
                "vreg_tail": _cpu_copy_tree(vreg_tail.state_dict()),
                "prior": _cpu_copy_tree(prior_model.state_dict()),
                "ema_prior": _cpu_copy_tree(ema_prior.state_dict()),
                "prior_cfg": copy.deepcopy(prior_cfg),
                "opt": _cpu_copy_tree(opt.state_dict()),
                "opt_prior": _cpu_copy_tree(opt_prior.state_dict()),
                "rng_cpu": torch.get_rng_state().clone(),
                "rng_cuda": torch.cuda.get_rng_state(dev).clone() if dev.type == "cuda" else None,
                "rng_numpy": copy.deepcopy(np.random.get_state()),
                "rng_per_rank": _cpu_copy_tree(rng_pr),
                "world_size": world,
                "steps": st,
                "prior_cooldown_done": prior_cooldown_done,
                "mode": "1stage_online_prior",
                "arch": args.arch,
                "run_name": args.run_name,
                "cfg": copy.deepcopy(vars(args)),
            }
            if async_write and ckpt_pool is not None:
                pending_ckpt_fut = ckpt_pool.submit(_write_ckpt_file, payload, cp, st)
            else:
                _write_ckpt_file(payload, cp, st)
        if is_ddp and not async_write:
            dist.barrier()
        return cp

    if (not args.smoke) and (not args.skip_init_diag) and cur_step in diag_steps:
        if is_main:
            run_diag(cur_step)
        if is_ddp:
            dist.barrier()

    soft_nofile = raise_nofile()
    wds_cache = int(os.environ.get("WDS_CACHE") or (1024 if soft_nofile >= 16_384 else 48))
    dataset = WdsLatents(Path(args.data_dir), cache=wds_cache)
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

    t_start = time.time()
    t_last_log = t_start
    steps_since_log = 0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    acc_keys = ("img", "repa", "main", "prior", "raw_rms", "norm_rms", "ref_rms", "cos")
    acc_t = {k: torch.zeros((), device=dev, dtype=torch.float32) for k in acc_keys}
    zero_t = torch.zeros((), device=dev, dtype=torch.float32)

    while cur_step < args.stop_step:
        imgs_u8, lat_raw, y_all = next(data_iter)
        in_warmup = cur_step < args.warmup_steps
        dino_frozen = args.dino_freeze_step > 0 and cur_step >= args.dino_freeze_step
        cls_scale = cls_noise_scale(cur_step, args.async_cls_mode, args.dino_freeze_step, args.cls_ramp_steps)
        run_prior_step = cur_step >= args.prior_start_step
        prior_ramp = min(1.0, (cur_step + 1) / max(1, args.prior_ramp_steps))
        lam_eff = lam_prior_at(cur_step, args.lam_prior, args.prior_ramp_steps, args.lam_prior_frozen, args.dino_freeze_step, args.lam_prior_frozen_ramp)
        if args.unified:
            opt_prior.param_groups[0]["lr"] = args.lr_prior * prior_ramp
        if dino_frozen and not vreg_is_frozen:
            _freeze_vreg_tail(cur_step)
        if (not in_warmup) and (not dino_frozen) and (fwd_vreg_exec is None):
            _setup_vreg_ddp()
        want_log = ((cur_step + 1) % args.log_every == 0) or ((cur_step + 1) == args.stop_step)
        opt.zero_grad(set_to_none=True)
        if run_prior_step:
            opt_prior.zero_grad(set_to_none=True)

        while True:
            try:
                for k in acc_keys:
                    acc_t[k].zero_()
                last_c0_for_mef: torch.Tensor | None = None
                last_t_cls_max = zero_t
                for m0 in range(0, local_bs, micro_bs):
                    m1 = m0 + micro_bs
                    is_last_mb = m1 >= local_bs
                    scale_mb = float(micro_bs) / float(local_bs)
                    img_b = imgs_u8[m0:m1].to(dev, non_blocking=True)
                    z0_b = _decode_moments_to_z0(lat_raw[m0:m1].to(dev, non_blocking=True))
                    y_b = y_all[m0:m1].to(dev, non_blocking=True, dtype=torch.long)

                    inp_dino = fwd_dino_prep(img_b, dino_mean, dino_std)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        h7 = fwd_dino_early(inp_dino)
                        h_cls_f, h_patch_f = fwd_repa_tail(h7)
                    h_cls_f_f32 = h_cls_f.float()

                    sit_sync_ctx = (
                        ddp_sit_active.no_sync() if (is_ddp and not is_last_mb) else contextlib.nullcontext()
                    )
                    vreg_sync_ctx = (
                        ddp_vreg_active.no_sync()
                        if (is_ddp and not is_last_mb and not in_warmup and not dino_frozen and ddp_vreg_active is not None)
                        else contextlib.nullcontext()
                    )
                    prior_sync_ctx = (
                        ddp_prior.no_sync() if (is_ddp and not is_last_mb and run_prior_step and not args.unified) else contextlib.nullcontext()
                    )

                    with sit_sync_ctx, vreg_sync_ctx:
                        if in_warmup:
                            c0 = h_cls_f_f32.detach()
                            raw_rms_b = ref_rms_b = h_cls_f_f32.pow(2).mean(-1).sqrt()
                            cos_b = torch.ones_like(raw_rms_b)
                        elif dino_frozen:
                            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                                u_cur, _ = vreg_tail(h7)
                            c0, raw_rms_b, ref_rms_b = apply_reference_rms_constraint(u_cur.float(), h_cls_f_f32, eps=1e-6)
                            c0 = c0.detach()
                            cos_b = F.cosine_similarity(c0, h_cls_f_f32, dim=-1)
                        else:
                            assert fwd_vreg_exec is not None
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                                u_cur, _ = fwd_vreg_exec(h7)
                            c0, raw_rms_b, ref_rms_b = apply_reference_rms_constraint(u_cur.float(), h_cls_f_f32, eps=1e-6)
                            cos_b = F.cosine_similarity(c0.detach(), h_cls_f_f32, dim=-1)

                        c0_det = c0.detach()
                        if want_log and is_last_mb:
                            last_c0_for_mef = c0_det

                        t_b = torch.rand((micro_bs,), device=dev, dtype=torch.float32)
                        t_img = t_b.view(-1, 1, 1, 1)
                        t_cls = (cls_scale * t_b).view(-1, 1)
                        if want_log and is_last_mb:
                            last_t_cls_max = t_cls.max()
                        eps_x = torch.randn_like(z0_b)
                        eps_c = torch.randn_like(c0)
                        x_t = (1.0 - t_img) * z0_b + t_img * eps_x
                        c_in = (1.0 - t_cls) * c0 + t_cls * eps_c
                        pf_p = pf_prob_at(cur_step, args.pf_prob, args.dino_freeze_step, args.pf_ramp) if pf_fn is not None else 0.0
                        if pf_p > 0:
                            c_hat, pf_rms = prior_forcing(pf_fn, c0_det, y_b, args.pf_smin, args.pf_smax, pf_gen, dev.type == "cuda")
                            take = torch.rand((micro_bs, 1), device=dev, generator=pf_gen) < pf_p
                            c_in = torch.where(take, c_hat, c_in)
                            if want_log and is_last_mb:
                                pf_stat = (take.float().mean(), (c_hat - c0_det).pow(2).mean().sqrt(), pf_rms)   # share, error, RMS before renormalisation
                        if args.p_drop_c > 0.0:
                            drop_c = torch.rand((micro_bs,), device=dev) < args.p_drop_c
                            c_in = torch.where(drop_c.view(-1, 1), eps_c, c_in)
                        v_x_tgt = eps_x - z0_b

                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                            if args.unified:
                                v_img, h_proj, loss_prior_u = fwd_sit_exec(x_t, t_b, y_b, c_in, c0_det)
                            else:
                                v_img, h_proj = fwd_sit_exec(x_t, t_b, y_b, c_in)
                        loss_img, loss_repa, loss_main = fwd_main_losses(
                            v_img, v_x_tgt, h_proj, h_patch_f, args.lam_repa
                        )
                        ((loss_main + lam_eff * loss_prior_u if args.unified else loss_main) * scale_mb).backward()

                    # Strictly detached Online Flow Prior step (0.000 grad to DINO/SiT!)
                    loss_prior_det = zero_t
                    if args.unified:
                        loss_prior_det = loss_prior_u.detach()
                    elif run_prior_step:
                        with prior_sync_ctx:
                            loss_prior = prior_fm_loss(
                                fwd_prior_exec, c0_det, y_b, k_times=args.prior_k_times, amp_enabled=(dev.type == "cuda")
                            )
                            (loss_prior * scale_mb).backward()
                            loss_prior_det = loss_prior.detach()

                    with torch.no_grad():
                        acc_t["img"].add_(loss_img.detach(), alpha=scale_mb)
                        acc_t["repa"].add_(loss_repa.detach(), alpha=scale_mb)
                        acc_t["main"].add_(loss_main.detach(), alpha=scale_mb)
                        acc_t["prior"].add_(loss_prior_det, alpha=scale_mb)
                        acc_t["raw_rms"].add_(raw_rms_b.detach().mean(), alpha=scale_mb)
                        acc_t["norm_rms"].add_(c0_det.pow(2).mean(-1).sqrt().mean(), alpha=scale_mb)
                        acc_t["ref_rms"].add_(ref_rms_b.detach().mean(), alpha=scale_mb)
                        acc_t["cos"].add_(cos_b.detach().mean(), alpha=scale_mb)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                opt_prior.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if micro_bs <= 4:
                    raise
                new_mb = micro_bs // 2
                while local_bs % new_mb != 0 and new_mb > 1:
                    new_mb //= 2
                log(f"[OOM backoff] micro_bs {micro_bs} -> {new_mb} at step {cur_step}", is_main)
                micro_bs = new_mb

        gn_sit_t = torch.nn.utils.clip_grad_norm_(non_head_sit_params, 1.0, foreach=True)
        if selfcheck and dino_frozen:
            assert all(p.grad is None for p in dino_all_params), f"vreg_tail got a gradient at step {cur_step} after the freeze"
        gn_dino_t = (
            torch.nn.utils.clip_grad_norm_(dino_no_sig_params, 1.0, foreach=True)
            if (not in_warmup and not dino_frozen)
            else zero_t
        )
        if selfcheck:
            miss = [n for n, p in list(raw_model.named_parameters()) + list(prior_model.named_parameters()) if p.requires_grad and p.grad is None]
            assert not miss, f"no gradient: {miss}"
        gn_prior_t = torch.nn.utils.clip_grad_norm_(prior_params, 1.0, foreach=True) if run_prior_step else zero_t

        opt.step()
        update_ema()
        if run_prior_step:
            opt_prior.step()
            update_ema_prior()
        cur_step += 1
        steps_since_log += 1

        if cur_step == args.warmup_steps:
            assert param_checksum(vreg_tail.parameters()) == vreg_tail_cs0, "vreg_tail moved during warmup!"
            vreg_opt_entries = sum(1 for p in dino_no_sig_params if p in opt.state)
            assert vreg_opt_entries == 0, f"vreg_tail AdamW state not empty after warmup: {vreg_opt_entries}"
            log(f"[audit warmup end {cur_step}] vreg_tail diff=0.0, AdamW entries=0 OK", is_main)

        if want_log and pf_p > 0:
            log(f"[pf] step {cur_step} p={pf_p:.3f} taken={float(pf_stat[0]):.3f} rms_err={float(pf_stat[1]):.4f} rms_chat={float(pf_stat[2]):.4f}", is_main and (selfcheck or cur_step % 1000 == 0))
        if want_log:
            gn_sit = float(gn_sit_t.item())
            gn_dino = float(gn_dino_t.item())
            gn_prior = float(gn_prior_t.item())
            vals = {k: float(acc_t[k].item()) for k in acc_keys}
            if not (math.isfinite(vals["main"]) and math.isfinite(vals["prior"]) and math.isfinite(gn_sit) and math.isfinite(gn_prior)):
                raise RuntimeError(f"Non-finite loss/grad at step {cur_step}: main={vals['main']} prior={vals['prior']}")
            mef_b = mean_energy_frac(last_c0_for_mef) if last_c0_for_mef is not None else 0.0
            now = time.time()
            sps = steps_since_log / max(now - t_last_log, 1e-6)
            vram = torch.cuda.max_memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
            if is_main:
                with open(csv_p, "a", newline="") as f:
                    csv.writer(f).writerow([
                        cur_step, round(vals["img"], 5), round(vals["repa"], 5), round(vals["main"], 5), round(vals["prior"], 5),
                        round(gn_sit, 4), round(gn_dino, 4), round(gn_prior, 4),
                        round(vals["raw_rms"], 4), round(vals["norm_rms"], 4), round(vals["ref_rms"], 4),
                        round(mef_b, 5), round(vals["cos"], 4), micro_bs, round(sps, 3), round(now - t_start, 1), round(vram, 2),
                        round(cls_scale, 6), round(float(last_t_cls_max.item()), 6), round(lam_eff, 6), round(pf_p, 4),
                    ])
                if state_dir:
                    (state_dir / f"{args.run_name}.alive").touch()
                _wandb_log(
                    wb_run,
                    {
                        "train/loss_img": vals["img"],
                        "train/loss_repa": vals["repa"],
                        "train/loss_main": vals["main"],
                        "train/loss_prior": vals["prior"],
                        "train/grad_norm_sit": gn_sit,
                        "train/grad_norm_dino": gn_dino,
                        "train/grad_norm_prior": gn_prior,
                        "train/raw_rms": vals["raw_rms"],
                        "train/norm_rms": vals["norm_rms"],
                        "train/ref_rms": vals["ref_rms"],
                        "train/mEf_batch": mef_b,
                        "train/cos_frozen": vals["cos"],
                        "train/steps_per_sec": sps,
                        "train/cls_scale": cls_scale,
                        "train/lam_prior_eff": lam_eff, "train/pf_prob": pf_p,
                        "train/lr_dino": opt.param_groups[1]["lr"],
                        "train/peak_vram_gb": vram,
                    },
                    step=cur_step,
                )
                log(
                    f"[{args.run_name}] {cur_step:>6d}/{args.stop_step} img={vals['img']:.4f} repa={vals['repa']:.4f} "
                    f"prior={vals['prior']:.4f} gn={gn_sit:.2f}/{gn_dino:.2f}/{gn_prior:.2f} "
                    f"rms={vals['raw_rms']:.3f}/{vals['norm_rms']:.3f} mEf={mef_b:.4f} cos={vals['cos']:.3f} "
                    f"cls={cls_scale:.3f} lam={lam_eff:.4f} pf={pf_p:.2f} lrD={opt.param_groups[1]['lr']:.1e} mb={micro_bs} {sps:.2f} it/s vram={vram:.1f}G",
                    is_main,
                )
            t_last_log = now
            steps_since_log = 0

        if vreg_is_frozen and cur_step % args.diag_every == 0:
            assert param_checksum(vreg_tail.parameters()) == vreg_freeze_cs0, f"vreg_tail moved after the freeze (step {cur_step})"
        want_diag = (not args.smoke) and (
            (args.diag_every > 0 and cur_step % args.diag_every == 0)
            or cur_step in diag_steps
            or cur_step == args.stop_step
        )
        if want_diag:
            if is_main:
                run_diag(cur_step)
            if is_ddp:
                dist.barrier()

        saved_ms_p: Path | None = None
        if (not args.smoke) and (cur_step in save_steps):
            if cur_step == args.stop_step and target_cooldown_steps > 0 and prior_cooldown_done < target_cooldown_steps:
                saved_ms_p = save_ckpt(cur_step, f"{cur_step:07d}_precooldown.pt")
            else:
                saved_ms_p = save_ckpt(cur_step, f"{cur_step:07d}.pt")
        if (not args.smoke) and (cur_step % args.ckpt_every == 0 or cur_step == args.stop_step):
            if saved_ms_p is not None:
                if is_main:
                    lp_tmp = ckpt_dir / f"latest.{os.getpid()}.tmp"
                    lp_tmp.unlink(missing_ok=True)
                    os.link(saved_ms_p, lp_tmp)
                    os.replace(lp_tmp, ckpt_dir / "latest.pt")
                    log(f"[ckpt] linked {ckpt_dir / 'latest.pt'} -> {saved_ms_p.name}", True)
                if is_ddp:
                    dist.barrier()
            else:
                save_ckpt(cur_step, "latest.pt", async_write=(cur_step != args.stop_step))

    # Optional end-of-run frozen-DINO prior-only cosine cooldown
    if target_cooldown_steps > 0 and prior_cooldown_done < target_cooldown_steps:
        remaining_cd = target_cooldown_steps - prior_cooldown_done
        log(
            f"[cooldown] starting frozen-DINO prior cooldown: {prior_cooldown_done} -> {target_cooldown_steps} "
            f"({remaining_cd} steps, lr {args.lr_prior:.1e} -> {args.prior_cooldown_min_lr:.1e})",
            is_main,
        )
        sit_cd_cs0 = param_checksum(raw_model.parameters())
        ema_cd_cs0 = param_checksum(ema_model.parameters())
        vreg_cd_cs0 = param_checksum(vreg_tail.parameters())
        vreg_tail.eval()
        prior_model.train()
        t_cd_log = time.time()
        cd_since_log = 0
        cd_loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        cd_csv = run_dir / "cooldown_log.csv"
        if is_main and not cd_csv.exists():
            cd_csv.write_text("cooldown_step,loss_prior,lr_prior,grad_norm_prior,steps_per_sec\n")

        for cd_idx in range(prior_cooldown_done, target_cooldown_steps):
            try:
                imgs_u8, _, y_all = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                imgs_u8, _, y_all = next(data_iter)
            lr_now = _cosine_lr(cd_idx + 1, target_cooldown_steps, args.lr_prior, args.prior_cooldown_min_lr)
            opt_prior.param_groups[0]["lr"] = lr_now
            opt_prior.zero_grad(set_to_none=True)
            cd_loss_acc.zero_()

            for m0 in range(0, local_bs, micro_bs):
                m1 = m0 + micro_bs
                is_last_mb = m1 >= local_bs
                scale_mb = float(micro_bs) / float(local_bs)
                img_b = imgs_u8[m0:m1].to(dev, non_blocking=True)
                y_b = y_all[m0:m1].to(dev, non_blocking=True, dtype=torch.long)

                inp_dino = fwd_dino_prep(img_b, dino_mean, dino_std)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    h7 = fwd_dino_early(inp_dino)
                    h_cls_f, _ = fwd_repa_tail(h7)
                    u_cur, _ = vreg_tail(h7)
                c0, _, _ = apply_reference_rms_constraint(u_cur.float(), h_cls_f.float(), eps=1e-6)

                prior_sync_ctx = ddp_prior.no_sync() if (is_ddp and not is_last_mb) else contextlib.nullcontext()
                with prior_sync_ctx:
                    loss_p = prior_fm_loss(
                        fwd_prior_exec, c0.detach(), y_b, k_times=args.prior_k_times, amp_enabled=(dev.type == "cuda")
                    )
                    (loss_p * scale_mb).backward()
                cd_loss_acc.add_(loss_p.detach(), alpha=scale_mb)

            gn_p_cd_t = torch.nn.utils.clip_grad_norm_(prior_params, 1.0, foreach=True)
            opt_prior.step()
            update_ema_prior()
            prior_cooldown_done = cd_idx + 1
            cd_since_log += 1

            want_cd_log = (prior_cooldown_done % args.log_every == 0) or (prior_cooldown_done == target_cooldown_steps)
            if want_cd_log:
                lp_val = float(cd_loss_acc.item())
                gn_p_cd = float(gn_p_cd_t.item())
                if not (math.isfinite(lp_val) and math.isfinite(gn_p_cd)):
                    raise RuntimeError(f"Non-finite cooldown loss/grad at cd_step={prior_cooldown_done}: lp={lp_val} gn={gn_p_cd}")
                now = time.time()
                sps_cd = cd_since_log / max(now - t_cd_log, 1e-6)
                if is_main:
                    if state_dir:
                        (state_dir / f"{args.run_name}.alive").touch()
                    with open(cd_csv, "a") as f:
                        f.write(f"{prior_cooldown_done},{lp_val:.5f},{lr_now:.3e},{gn_p_cd:.4f},{sps_cd:.3f}\n")
                    _wandb_log(
                        wb_run,
                        {
                            "cooldown/loss_prior": lp_val,
                            "cooldown/lr_prior": lr_now,
                            "cooldown/grad_norm_prior": gn_p_cd,
                            "cooldown/steps_per_sec": sps_cd,
                        },
                        step=cur_step + prior_cooldown_done,
                    )
                    log(
                        f"[cooldown {prior_cooldown_done:>5d}/{target_cooldown_steps}] prior={lp_val:.4f} "
                        f"lr={lr_now:.2e} gn={gn_p_cd:.2f} {sps_cd:.2f} it/s",
                        is_main,
                    )
                t_cd_log = now
                cd_since_log = 0

            if (not args.smoke) and remaining_cd > args.ckpt_every and (prior_cooldown_done % args.ckpt_every == 0) and (prior_cooldown_done < target_cooldown_steps):
                save_ckpt(cur_step, "latest.pt", async_write=True)

        vreg_tail.train()
        assert param_checksum(raw_model.parameters()) == sit_cd_cs0, "SiT moved during prior cooldown!"
        assert param_checksum(ema_model.parameters()) == ema_cd_cs0, "EMA SiT moved during prior cooldown!"
        assert param_checksum(vreg_tail.parameters()) == vreg_cd_cs0, "vreg_tail moved during prior cooldown!"
        log(f"[audit cooldown end {prior_cooldown_done}] SiT/EMA/vreg_tail diff=0.0 OK", is_main)

        if not args.smoke:
            if is_main:
                run_diag(cur_step)
            if is_ddp:
                dist.barrier()
            ms_end = save_ckpt(cur_step, f"{cur_step:07d}.pt")
            if is_main:
                lp_tmp = ckpt_dir / f"latest.{os.getpid()}.tmp"
                lp_tmp.unlink(missing_ok=True)
                os.link(ms_end, lp_tmp)
                os.replace(lp_tmp, ckpt_dir / "latest.pt")
            if is_ddp:
                dist.barrier()

    assert param_checksum(repa_tail.parameters()) == repa_tail_cs0, "repa_tail drifted!"
    assert param_checksum(dino_early.parameters()) == dino_early_cs0, "dino_early drifted!"
    assert param_checksum(vreg_tail.log_sigma_head.parameters()) == log_sigma_cs0, "log_sigma_head drifted!"
    assert param_checksum(head_c_params) == 0.0, "final_linear_cls must remain exact 0.0!"

    if vreg_freeze_cs0 is not None:
        assert param_checksum(vreg_tail.parameters()) == vreg_freeze_cs0, "vreg_tail moved after the DINO freeze!"
    if args.smoke or (cur_step not in save_steps):
        save_ckpt(cur_step, f"{cur_step:07d}.pt")
    if is_main:
        _flush_async_ckpt()
        if ckpt_pool is not None:
            ckpt_pool.shutdown(wait=True)
    if is_ddp:
        dist.barrier()
    if is_main and state_dir:
        (state_dir / f"{args.run_name}.ended").write_text(f"finished@{cur_step}+cd{prior_cooldown_done}\n")
    log(
        f"[DONE] {args.run_name} reached step {cur_step} (cooldown={prior_cooldown_done}) in {(time.time() - t_start)/60:.1f} min",
        is_main,
    )
    if is_ddp:
        dist.destroy_process_group()
    if wb_run is not None:
        try:
            wb_run.finish()
        except Exception as e:
            log(f"[wandb warn] finish failed: {e}", True)


if __name__ == "__main__":
    main()
