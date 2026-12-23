#!/usr/bin/env python3
"""REG (Baseline) vs. V-REG (Variational Co-Evolving DINO) Trainer & Evaluator for SiT-B/2.

Exact 1-to-1 protocol parity with workspace ImageNet-256 SiT-B/2 baselines (M1 / M2 / ORVD):
  - Backbone: REPA/models/sit.py @ commit 67f7145 wrapped with official Martinser/REG
    cls-entanglement (cls_projectors2 + wg_norm + final_linear_cls, K=1, encoder_depth=4).
  - Flow Matching convention (REPA): t=0 clean data, t=1 pure noise, t ~ Uniform(0, 1),
    z_t = (1 - t) z_0 + t eps_z, v_z = eps_z - z_0;
    c_t = (1 - t) c   + t eps_c, v_c = eps_c - c.
  - Mode `reg`  : Frozen DINOv2-B/14 (timm/vit_base_patch14_dinov2.lvd142m @ 224px).
  - Mode `vreg` : Blocks [0..7] strictly frozen (torch.no_grad); last 4 blocks [8..11] + norm
    + residual zero-init mu_delta + log_sigma_head (bias=log(sigma_0), clamp [-6, 0]) unfrozen
    after warmup_steps=5000 with lr_dino=2e-5; frozen tail copy provides REPA h_patch targets;
    exact Variational ELBO loss L_img + beta*L_sem + lambda*L_REPA - tau*mean(log_sigma),
    tau = (pi * beta / 2) * sigma_0 (no stop-grad on L_sem, no ad-hoc regularizers).
  - Eval: val_2048 val_vloss (s=0.1..0.9), imagenette500 5-fold null probe (blocks[2,3,7]),
    and isolated subprocess ADM Cond FID-10K at 10K/25K/50K for both NFE=250 and NFE=15.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import importlib.util
import json
import math
import netrc
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import safetensors.torch  # noqa: F401  diffusers 0.32 uses safetensors.torch without importing it
import torch.nn as nn
import torch.nn.functional as F
from encoders import MATCH_SCALE, SPECS as ENCODERS, FrozenPatchTeacher, cls_attention, load_encoder, pool_attention, preprocess as enc_preprocess
from routing import FULL as GRAD_FULL_MODES, IO as GRAD_IO_MODES, MODES as GRAD_MODES, encoder_cotangent

OUT_REPO = "LamTNguyen/m2-cont-probe-100k-150k"
SD_VAE_SCALE = 0.18215
SD_VAE_DEC_REPO = "stabilityai/sd-vae-ft-ema"
SD_VAE_DEC_REV = "f04b2c4b98319346dad8c65879f680b1997b204a"
DINOV2_MODEL_ID = "timm/vit_base_patch14_dinov2.lvd142m"
NULL_LABEL = 1000
NOISE_SEED = 1_234_567
CLS_NOISE_SEED = 2_234_567
GRID_SEED = 7_654_321
GRID_CLS_SEED = 8_654_321
SIGMAS = (0.1, 0.3, 0.5, 0.7, 0.9)


# P3.2: torchrun single-node DDP. Gradients are averaged with an explicit all-reduce after the local
# microbatch loop (no DDP wrapper), so the CoREG-Full one-forward / one-combined-backward path is untouched and the
# update equals the single-GPU global-batch-256 update. Rank 0 owns every side effect (logs, W&B, HF, files).
RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
IS_MAIN = RANK == 0

SIT_SIZES = {  # REPA/REG SiT configs (patch 2, 256px / SD-VAE latents 32x32); encoder_depth = REPA alignment depth
    "B": dict(hidden_size=768, depth=12, num_heads=12, encoder_depth=4),
    "L": dict(hidden_size=1024, depth=24, num_heads=16, encoder_depth=8),
    "XL": dict(hidden_size=1152, depth=28, num_heads=16, encoder_depth=8),
}


def allreduce_mean_grads_(params: list, world: int, bucket_bytes: int = 256 * 2**20) -> int:
    """Average .grad over ranks in place (bucketed). Every rank holds the mean loss of its equal-size shard, so the
    average equals the gradient of the global-batch mean loss. Returns the number of reduced tensors."""
    import torch.distributed as dist
    red = [p for p in params if p.grad is not None]
    n_t = torch.tensor([len(red), -len(red)], device=red[0].grad.device if red else "cpu", dtype=torch.int64)
    dist.all_reduce(n_t, op=dist.ReduceOp.MAX)
    assert int(n_t[0]) == len(red) == -int(n_t[1]), "ranks disagree on which parameters received gradients"
    bucket, nbytes = [], 0
    for p in red + [None]:
        if p is not None:
            bucket.append(p.grad)
            nbytes += p.grad.numel() * p.grad.element_size()
        if bucket and (p is None or nbytes >= bucket_bytes):
            flat = torch._utils._flatten_dense_tensors(bucket)
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.mul_(1.0 / world)
            for g_, v_ in zip(bucket, torch._utils._unflatten_dense_tensors(flat, bucket)):
                g_.copy_(v_)
            bucket, nbytes = [], 0
    return len(red)


def dist_barrier() -> None:
    if WORLD > 1:
        import torch.distributed as dist
        dist.barrier()


def log(msg: str) -> None:
    if IS_MAIN:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def retry_op(fn, label: str, attempts: int = 5, wait_s: float = 5.0):
    last_err = None
    for k in range(attempts):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if k + 1 < attempts:
                log(f"[retry {k + 1}/{attempts}] {label}: {type(e).__name__}: {e}")
                time.sleep(wait_s * (k + 1))
    raise RuntimeError(f"Failed {label} after {attempts} attempts: {last_err}") from last_err


def strip_sd_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        kk = k
        while True:
            if kk.startswith("module."):
                kk = kk[len("module.") :]
            elif kk.startswith("_orig_mod."):
                kk = kk[len("_orig_mod.") :]
            else:
                break
        kk = kk.replace("._orig_mod.", ".")
        out[kk] = v
    return out


def matrix_effective_rank(x: torch.Tensor) -> float:
    """Participation ratio (effective rank) of (N, D) feature matrix."""
    xf = x.detach().float()
    xc = xf - xf.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc).double() / float(max(xc.shape[0], 1))
    ev = torch.linalg.eigvalsh(0.5 * (cov + cov.T)).clamp_min(0.0)
    s1 = float(ev.sum().item())
    s2 = float(ev.pow(2).sum().item())
    return (s1 * s1 / max(s2, 1e-30)) if s1 > 1e-12 else 0.0


def matrix_entropy_erank(x: torch.Tensor) -> float:
    """Shannon-entropy effective rank exp(H(p)) of centered (N, D) feature covariance eigenvalues."""
    xf = x.detach().float()
    xc = xf - xf.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc).double() / float(max(xc.shape[0], 1))
    ev = torch.linalg.eigvalsh(0.5 * (cov + cov.T)).clamp_min(0.0)
    s = ev.sum().clamp_min(1e-30)
    p = ev / s
    p_nz = p[p > 1e-12]
    return float(torch.exp(-(p_nz * p_nz.log()).sum()).item()) if len(p_nz) > 0 else 0.0


def get_wandb_key() -> str:
    key = (os.environ.get("WANDB_API_KEY") or "").strip()
    if key:
        return key
    for p in (Path("/workspace/.wandb_api_key"), Path("/root/.wandb_api_key")):
        if p.is_file():
            k = p.read_text().strip()
            if k:
                return k
    try:
        nr = netrc.netrc()
        hosts = []
        env_u = (os.environ.get("WANDB_BASE_URL") or "").strip()
        if env_u:
            hosts.append(env_u.replace("https://", "").replace("http://", "").split("/")[0])
        hosts.extend(["api.forge.coreweave.com", "forge.coreweave.com", "api.wandb.ai"])
        for host in hosts:
            auth = nr.authenticators(host)
            if auth and auth[2]:
                return auth[2].strip()
    except Exception:
        pass
    return ""


def init_wandb_run(args: argparse.Namespace, run_dir: Path, cfg: dict[str, Any]):
    if args.no_wandb or args.smoke_mode:
        return None, None
    import requests

    key = get_wandb_key()
    if not key:
        log("[wandb] WANDB_API_KEY missing; W&B disabled.")
        return None, None

    base_url = None
    for cand, timeout_s in ((os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai"), 12),):
        try:
            r = requests.post(
                f"{cand}/graphql",
                auth=("api", key),
                json={"query": "{ viewer { username } }"},
                timeout=timeout_s,
            )
            if r.status_code == 200 and r.json().get("data", {}).get("viewer"):
                user = r.json()["data"]["viewer"]["username"]
                base_url = cand
                log(f"[wandb] authenticated user={user} via {cand}")
                break
        except Exception as exc:
            log(f"[wandb] probe {cand} failed: {exc}")
    if base_url is None:
        log("[wandb] WARNING: all W&B hosts unreachable; continuing without W&B.")
        return None, None

    try:
        os.environ["WANDB_API_KEY"] = key
        os.environ["WANDB_BASE_URL"] = base_url
        os.environ.setdefault("WANDB_SILENT", "true")
        import wandb

        wdir = run_dir / "_wandb"
        wdir.mkdir(parents=True, exist_ok=True)
        wandb.login(key=key, host=base_url, relogin=True)
        run = wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            name=args.run_name,
            id=args.run_name,
            resume="allow",
            group=args.wandb_group,
            tags=[f"sit-{args.model_size.lower()}2", "sd-vae", args.sem_encoder, f"teacher-{args.repa_teacher}", "reg-vs-vreg", args.mode],
            config=cfg,
            dir=str(wdir),
            settings=wandb.Settings(console="off", save_code=False, disable_git=True),
        )
        run.define_metric("train_step")
        run.define_metric("*", step_metric="train_step")
        log(f"[wandb] active run url: {run.url}")
        return run, wandb
    except Exception as exc:
        log(f"[wandb] WARNING: wandb.init failed ({exc}); continuing without W&B.")
        return None, None


def wb_log(wb_run, payload: dict[str, Any], step: int) -> None:
    if wb_run is None:
        return
    try:
        d = dict(payload)
        d["train_step"] = int(step)
        wb_run.log(d)
    except Exception as exc:
        log(f"[wandb] log error at step {step}: {exc}")
        raise


class REGSiT(nn.Module):
    """Official Martinser/REG cls-token entanglement built cleanly over REPA/models/sit.py."""

    def __init__(self, base_sit: nn.Module, modulate_fn, cls_token_dim: int = 768):
        super().__init__()
        self.sit = base_sit
        self._modulate = modulate_fn
        hidden_size = int(base_sit.x_embedder.proj.out_channels)
        self.cls_token_dim = int(cls_token_dim)

        # Exact REG cls input embedding (cls_projectors2 + wg_norm)
        self.cls_projectors2 = nn.Linear(cls_token_dim, hidden_size, bias=True)
        nn.init.xavier_uniform_(self.cls_projectors2.weight)
        nn.init.constant_(self.cls_projectors2.bias, 0.0)
        self.wg_norm = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)

        # Exact REG zero-init cls velocity output head
        self.final_linear_cls = nn.Linear(hidden_size, cls_token_dim, bias=True)
        nn.init.constant_(self.final_linear_cls.weight, 0.0)
        nn.init.constant_(self.final_linear_cls.bias, 0.0)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cls_token: torch.Tensor,
        return_proj: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        # Image patch tokens get exact 2D sin-cos pos_embed; prepended cls token gets 0 pos_embed (exact REG)
        x_tok = self.sit.x_embedder(x) + self.sit.pos_embed  # (B, 256, D)
        cls_emb = self.wg_norm(self.cls_projectors2(cls_token)).unsqueeze(1)  # (B, 1, D)
        h = torch.cat([cls_emb, x_tok], dim=1)  # (B, 257, D)

        t_emb = self.sit.t_embedder(t)
        y_emb = self.sit.y_embedder(y, self.training)
        cond = t_emb + y_emb

        h_proj = None
        for i, blk in enumerate(self.sit.blocks):
            h = blk(h, cond)
            if return_proj and (i + 1) == self.sit.encoder_depth:
                h_patches = h[:, 1:]  # (B, 256, D) spatial tokens aligned to DINOv2 h_patch
                B, T_p, D = h_patches.shape
                h_proj = self.sit.projectors[0](h_patches.reshape(-1, D)).reshape(B, T_p, -1)

        # Exact REG FinalLayer split on shared norm_final + adaLN_modulation
        shift, scale = self.sit.final_layer.adaLN_modulation(cond).chunk(2, dim=-1)
        h_mod = self._modulate(self.sit.final_layer.norm_final(h), shift, scale)
        v_cls = self.final_linear_cls(h_mod[:, 0])
        v_img = self.sit.unpatchify(self.sit.final_layer.linear(h_mod[:, 1:]))
        return v_img, v_cls, h_proj


class DINOEarlyTrunk(nn.Module):
    """Frozen blocks [0 : split_idx] of timm DINOv2-B/14 via native forward_features."""

    def __init__(self, dino: nn.Module, split_idx: int):
        super().__init__()
        # Mutate dino in-place to keep only blocks[:split_idx] and Identity norm -> 100% timm-native & compile-safe
        dino.blocks = nn.Sequential(*list(dino.blocks[:split_idx]))
        dino.norm = nn.Identity()
        self.dino = dino

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dino.forward_features(x)


class DINOFrozenTail(nn.Module):
    """Frozen copy of blocks [split_idx : N] + norm (+ MAP head for SigLIP2) producing (semantic token, h_patch)."""

    def __init__(self, blocks: list[nn.Module], norm: nn.Module, attn_pool: nn.Module | None = None, sem_scale: float = 1.0):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm
        self.attn_pool = attn_pool
        self.sem_scale = float(sem_scale)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "stem"):
            h = self.stem(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        if self.attn_pool is not None:
            return self.attn_pool(h) * self.sem_scale, h
        return h[:, 0] * self.sem_scale, h[:, 1:]


class VariationalDINOTail(nn.Module):
    """Trainable last L blocks + norm (+ MAP head for SigLIP2) + zero-init residual mu_delta & log_sigma_head."""

    def __init__(self, blocks: list[nn.Module], norm: nn.Module, embed_dim: int, sigma_0: float,
                 attn_pool: nn.Module | None = None, sem_scale: float = 1.0):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm
        if attn_pool is not None:
            self.attn_pool = attn_pool
        self.sem_scale = float(sem_scale)

        self.mu_delta = nn.Linear(embed_dim, embed_dim, bias=True)
        nn.init.zeros_(self.mu_delta.weight)
        nn.init.zeros_(self.mu_delta.bias)

        self.log_sigma_head = nn.Linear(embed_dim, embed_dim, bias=True)
        nn.init.zeros_(self.log_sigma_head.weight)
        nn.init.constant_(self.log_sigma_head.bias, math.log(sigma_0))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hasattr(self, "stem"):
            h = self.stem(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        h_cls = (self.attn_pool(h) if hasattr(self, "attn_pool") else h[:, 0]) * self.sem_scale
        delta_mu = self.mu_delta(h_cls)
        mu = h_cls + delta_mu
        log_sigma = self.log_sigma_head(h_cls).clamp(min=-6.0, max=0.0)
        return mu, log_sigma, delta_mu


def load_timm_dinov2_b14(dev: torch.device) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    import timm

    m = None
    for cid in (f"hf-hub:{DINOV2_MODEL_ID}", "vit_base_patch14_dinov2.lvd142m"):
        for kw in (
            dict(pretrained=True, num_classes=0, img_size=224, dynamic_img_size=True),
            dict(pretrained=True, num_classes=0),
        ):
            try:
                m = timm.create_model(cid, **kw)
                break
            except Exception:
                pass
        if m is not None:
            break
    assert m is not None, f"Failed to load {DINOV2_MODEL_ID}"
    n_pref = int(getattr(m, "num_prefix_tokens", -1))
    assert n_pref == 1, f"Expected num_prefix_tokens == 1, got {n_pref}"
    assert len(m.blocks) == 12, f"Expected 12 DINOv2-B blocks, got {len(m.blocks)}"
    cfg = timm.data.resolve_model_data_config(m)
    mean_t = torch.tensor(cfg["mean"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(cfg["std"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    m = m.eval().requires_grad_(False).to(dev)
    log(f"[dino] Loaded {DINOV2_MODEL_ID} (blocks={len(m.blocks)}, pref={n_pref}, mean={cfg['mean']}, std={cfg['std']})")
    return m, mean_t, std_t


def preprocess_u8_to_dino224(imgs_u8: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    x = imgs_u8.float() / 255.0
    if x.shape[-1] != 224 or x.shape[-2] != 224:
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
    return (x - mean_t) / std_t


def apply_reference_rms_constraint(
    u_phi: torch.Tensor, r_frozen: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample reference RMS projection over channel dim=-1 (keepdim=True, shape [B, 1]):
        mu = u_phi * RMS(r_frozen.detach()) / (RMS(u_phi) + eps)
    Batch-independent (no BN!), frozen reference strictly detached.
    """
    rms_raw = u_phi.pow(2).mean(dim=-1, keepdim=True).clamp_min(0.0).sqrt()
    rms_ref = r_frozen.detach().pow(2).mean(dim=-1, keepdim=True).clamp_min(0.0).sqrt()
    mu = u_phi * (rms_ref / (rms_raw + eps))
    return mu, rms_raw.squeeze(-1), rms_ref.squeeze(-1)


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    from diffusers import AutoencoderKL
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader

    assert args.mode in (
        "reg", "vreg", "coreg", "reg_fixed_noise",
        "coreg_imgonly", "vreg_imgonly", "coreg_sc", "coreg_sc_noise", "coreg_sg", "coreg_io", "vreg_sg", "vreg_io", "vreg_full",
    )
    is_trainable_dino = args.mode in ("vreg", "coreg", "coreg_imgonly", "vreg_imgonly", "coreg_sc", "coreg_sc_noise", "coreg_sg", "coreg_io", "vreg_sg", "vreg_io", "vreg_full")
    is_variational = args.mode in ("vreg", "vreg_imgonly", "vreg_sg", "vreg_io", "vreg_full")
    is_imgonly_routing = args.mode in ("coreg_imgonly", "vreg_imgonly", "coreg_sc", "coreg_sc_noise")
    is_scale_constrained = args.mode in ("coreg_sc", "coreg_sc_noise")
    is_sc_fixed_noise = args.mode == "coreg_sc_noise"
    rms_eps = float(args.rms_eps)
    sem_size = int(ENCODERS[args.sem_encoder]["size"])
    sem_scale = MATCH_SCALE[args.sem_encoder] if args.sem_scale == "match" else float(args.sem_scale)
    separate_teacher = args.repa_teacher != args.sem_encoder
    assert args.sem_encoder == "dinov2" or (args.mode in ("coreg", "reg") and not args.full_dino), "SigLIP2 is implemented for CoREG-Full and frozen REG"
    assert 256 % (args.grad_accum * WORLD) == 0, "global batch 256 must split over WORLD x grad_accum"
    assert not args.full_dino or (args.mode in ("coreg", "vreg_full") and args.num_unfrozen == 12)

    code_dir = str(Path(__file__).resolve().parent)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    prev_pp = os.environ.get("PYTHONPATH", "")
    if code_dir not in prev_pp.split(":"):
        os.environ["PYTHONPATH"] = f"{code_dir}:{prev_pp}" if prev_pp else code_dir
    from m2_wds_dataset import ResumableSampler, WdsLatents, worker_init_fn

    # Mandatory sys.modules registration BEFORE exec_module for torch.compile compatibility!
    repa_root = Path(args.repa_dir)
    if str(repa_root) not in sys.path:
        sys.path.insert(0, str(repa_root))
    spec_r = importlib.util.spec_from_file_location("repa_sit", str(repa_root / "models" / "sit.py"))
    assert spec_r and spec_r.loader
    repa_sit = importlib.util.module_from_spec(spec_r)
    sys.modules["repa_sit"] = repa_sit
    spec_r.loader.exec_module(repa_sit)

    assert torch.cuda.is_available(), "CUDA required"
    if WORLD > 1:
        import datetime
        import torch.distributed as dist
        torch.cuda.set_device(LOCAL_RANK)
        if not dist.is_initialized():
            dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
        assert not {int(x) for x in args.fid_steps.split(",") if x.strip()}, "in-loop FID is single-process only; use --fid-steps ''"
    dev = torch.device("cuda", LOCAL_RANK)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("DATA_HF_TOKEN") or "").strip() or None
    for p_tok in (Path("/workspace/.hf_token"), Path.home() / ".cache" / "huggingface" / "token", Path("/root/.cache/huggingface/token")):
        if not tok_hf and p_tok.is_file():
            tok_hf = p_tok.read_text().strip() or None
    if args.local_only:  # P3.3: no credentials, no uploads, no downloads; every result stays on disk
        tok_hf, args.no_hf_push, args.resume_from_hf, args.no_wandb, args.allow_no_wandb = None, True, False, True, True
    api = HfApi(token=tok_hf) if tok_hf else None

    stop_step = 20 if args.smoke_mode else int(args.stop_step)
    warmup_steps = 5 if args.smoke_mode else int(args.warmup_steps)
    ga = int(args.grad_accum)
    local_bs = 256 // WORLD
    micro_bs = local_bs // ga
    log_every = 5 if args.smoke_mode else (int(args.log_every) if int(args.log_every) > 0 else 100)
    diag_every = 10 if args.smoke_mode else int(args.diag_every)
    fid_steps = set() if args.smoke_mode else {int(x) for x in args.fid_steps.split(",") if x.strip()}
    fixed_ckpt_steps = set() if args.smoke_mode else {int(x) for x in args.fixed_ckpt_steps.split(",") if x.strip()}
    local_ckpt_every = 0 if args.smoke_mode else int(args.local_ckpt_every)
    beta = float(args.beta)
    lambda_repa = float(args.lambda_repa)
    sigma_0 = float(args.sigma_0)
    tau = (math.pi * beta / 2.0) * sigma_0

    remote_prefix = f"{args.remote_root}/{args.run_name}"
    wroot = Path(args.work_root)
    run_dir = wroot / "runs" / args.run_name
    ckpt_dir = run_dir / "checkpoints"
    grids_dir = run_dir / "grids"
    adm_work_dir = run_dir / "adm_work"
    for d in (run_dir, ckpt_dir, grids_dir, adm_work_dir):
        d.mkdir(parents=True, exist_ok=True)

    log(
        f"[init] run={args.run_name} mode={args.mode} gpu={torch.cuda.get_device_name(0)} "
        f"vram={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB stop={stop_step} "
        f"world={WORLD} local_bs={local_bs} ga={ga} micro_bs={micro_bs} model=SiT-{args.model_size}/2 sem={args.sem_encoder} x{sem_scale:g} teacher={args.repa_teacher} beta={beta} lambda_repa={lambda_repa} "
        f"sigma_0={sigma_0} tau={tau:.6f} warmup={warmup_steps} lr_sit={args.lr_sit} lr_dino={args.lr_dino}"
    )

    if IS_MAIN:
        (run_dir / "config.json").write_text(json.dumps({**vars(args), "world_size": WORLD, "sem_scale_value": sem_scale}, indent=2, default=str))
    wb_run, wb_mod = (None, None) if not IS_MAIN else init_wandb_run(args, run_dir, {"world_size": WORLD, "global_bs": 256, "local_bs": local_bs, **vars(args), "tau_computed": tau if is_variational else 0.0, "sem_scale_value": sem_scale, "repa_to_encoder": bool(args.repa_to_encoder) if args.mode in GRAD_MODES else None})
    if args.mode in GRAD_MODES and not args.smoke_mode and not args.allow_no_wandb:
        assert os.environ.get("WANDB_MODE", "online") == "online"
    if args.mode in GRAD_MODES and not args.smoke_mode and IS_MAIN:
        assert args.local_only or (api is not None and (not args.no_hf_push or args.bench_steps > 0 or args.init_diag_only)), "HF write access required (or --local-only)"
        assert args.allow_no_wandb or (wb_run is not None and not args.no_wandb), "Online W&B required"

    # None = push every checkpoint; otherwise only these numbered ones (latest.pt stays local): HF private quota
    hf_ckpts = {f"checkpoints/{int(x):07d}.pt" for x in args.hf_ckpt_steps.split(",") if x.strip()} or None

    import concurrent.futures as _cf
    _hf_pool = _cf.ThreadPoolExecutor(max_workers=1) if args.async_hf else None
    _hf_futs: list = []

    def _verify_remote(local_p: Path, remote_rel: str) -> None:
        info = list(api.get_paths_info(args.repo, [f"{remote_prefix}/{remote_rel}"], repo_type="model"))
        rsz = int(getattr(info[0], "size", -1)) if info else -1
        ok = rsz == local_p.stat().st_size
        with open(run_dir / "upload_manifest.jsonl", "a") as fh:
            fh.write(json.dumps({"remote": f"{args.repo}/{remote_prefix}/{remote_rel}", "local": str(local_p), "bytes": local_p.stat().st_size, "remote_bytes": rsz, "verified": ok, "time": time.time()}) + "\n")
        if not ok:
            raise RuntimeError(f"[hf verify FAIL] {remote_rel}: remote {rsz} != local {local_p.stat().st_size}")
        log(f"[hf verify OK] {remote_rel} ({rsz/1e6:.1f} MB)")

    def hf_push(local_p: Path, remote_rel: str, msg: str) -> None:
        if not IS_MAIN:
            return
        if args.no_hf_push or args.smoke_mode or api is None or args.bench_steps > 0:
            return
        if args.async_hf and remote_rel == "checkpoints/latest.pt":
            # P3.1: rolling remote latest only from immutable numbered milestones (safe for background upload)
            # Only milestones that are pushed anyway: the same content is deduplicated, while a latest.pt from any other
            # step adds ~11 GB each time (old revisions count towards the 100 GB private quota).
            name = Path(local_p).name
            if not re.fullmatch(r"\d{7}\.pt", name) or (hf_ckpts is not None and f"checkpoints/{name}" not in hf_ckpts):
                return
        elif hf_ckpts is not None and remote_rel.startswith("checkpoints/") and remote_rel not in hf_ckpts:
            return
        if _hf_pool is not None and remote_rel.startswith("checkpoints/"):
            def _job(lp=Path(local_p), rr=remote_rel, m=msg):
                try:
                    _hf_push_sync(lp, rr, m)
                    _verify_remote(lp, rr)
                except Exception as exc:  # never kill training for an upload; recorded and re-raised at the end
                    log(f"[hf ASYNC UPLOAD FAILED] {rr}: {type(exc).__name__}: {exc}")
                    (run_dir / "UPLOAD_FAILED").write_text(f"{rr}\n{exc}\n")
                    raise
            _hf_futs.append(_hf_pool.submit(_job))
            log(f"[hf push queued] {remote_rel}")
            return
        _hf_push_sync(local_p, remote_rel, msg)

    def _hf_push_sync(local_p: Path, remote_rel: str, msg: str) -> None:
        retry_op(
            lambda: api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=f"{remote_prefix}/{remote_rel}",
                repo_id=args.repo,
                repo_type="model",
                commit_message=msg,
            ),
            label=f"push:{remote_rel}",
        )
        log(f"[hf push] {args.repo}/{remote_prefix}/{remote_rel} ({local_p.stat().st_size / 1e6:.2f} MB)")

    # 1. Load eval assets + ADM assets
    val_b = torch.load(str(Path(args.eval_dir) / "val_2048_latents.pt"), map_location="cpu", weights_only=True)
    in500_b = torch.load(str(Path(args.eval_dir) / "imagenette500_probe.pt"), map_location="cpu", weights_only=True)
    ref_npz_vol = Path(args.adm_dir) / "VIRTUAL_imagenet256_labeled.npz"
    pb_vol = Path(args.adm_dir) / "classify_image_graph_def.pb"
    pb_local = adm_work_dir / "classify_image_graph_def.pb"
    if (not args.smoke_mode) and pb_vol.is_file() and (not pb_local.is_file()):
        shutil.copyfile(pb_vol, pb_local)

    # Decode val_2048 & in500 latents ONCE to 224px uint8 RGB for synchronized val_vloss & within-class variance
    # (P3.3: at the semantic encoder's own input size, 224 px for DINOv2 and 256 px for SigLIP2)
    val_rgb224_cache = Path(args.eval_dir) / f"val_2048_rgb{sem_size}_u8.pt"
    in500_rgb224_cache = Path(args.eval_dir) / f"in500_rgb{sem_size}_u8.pt"
    if WORLD > 1 and not IS_MAIN:
        dist_barrier()  # rank 0 builds the 224px caches first
    if val_rgb224_cache.is_file() and in500_rgb224_cache.is_file():
        val_rgb224 = torch.load(str(val_rgb224_cache), map_location="cpu", weights_only=True)
        in500_rgb224 = torch.load(str(in500_rgb224_cache), map_location="cpu", weights_only=True)
    else:
        log("[eval prep] Decoding val_2048 & in500 latents once via sd-vae-ft-ema -> encoder-size RGB cache...")
        vae_tmp = (
            AutoencoderKL.from_pretrained(SD_VAE_DEC_REPO, revision=SD_VAE_DEC_REV, use_safetensors=True)
            .to(dev)
            .eval()
            .requires_grad_(False)
        )
        def _decode_to_224(z_all: torch.Tensor, dst_p: Path) -> torch.Tensor:
            if dst_p.is_file():
                return torch.load(str(dst_p), map_location="cpu", weights_only=True)
            chunks = []
            with torch.no_grad():
                for b0 in range(0, len(z_all), 64):
                    zb = z_all[b0 : b0 + 64].to(dev) / SD_VAE_SCALE
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        im = ((vae_tmp.decode(zb).sample.float() + 1.0) / 2.0).clamp(0.0, 1.0)
                    im224 = im if im.shape[-1] == sem_size else F.interpolate(im, size=(sem_size, sem_size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                    chunks.append((im224 * 255.0).round().to(torch.uint8).cpu())
            out_t = torch.cat(chunks, dim=0).contiguous()
            tmp_c = dst_p.with_name(f"{dst_p.name}.{os.getpid()}.tmp")
            torch.save(out_t, tmp_c)
            os.replace(tmp_c, dst_p)
            log(f"[eval prep] Saved {dst_p} shape={tuple(out_t.shape)}")
            return out_t
        val_rgb224 = _decode_to_224(val_b["x0"].float(), val_rgb224_cache)
        in500_rgb224 = _decode_to_224(in500_b["z0"].float(), in500_rgb224_cache)
        del vae_tmp
        gc.collect()
        torch.cuda.empty_cache()
    if WORLD > 1 and IS_MAIN:
        dist_barrier()

    val_eps_c = torch.randn((len(val_b["x0"]), 768), generator=torch.Generator().manual_seed(64321))
    val_xi_c = torch.randn((len(val_b["x0"]), 768), generator=torch.Generator().manual_seed(84321))
    in500_eps_c = torch.randn((len(in500_b["z0"]), 768), generator=torch.Generator().manual_seed(74321))

    # 2. Build DINOv2-B/14 (deepcopy tails BEFORE truncating dino_full in-place!)
    if args.sem_encoder == "dinov2":
        dino_full, dino_mean, dino_std = load_timm_dinov2_b14(dev)
    else:
        dino_full, dino_mean, dino_std = load_encoder(args.sem_encoder, dev)
    pool_full = dino_full.attn_pool if args.sem_encoder == "siglip2" else None
    repa_teacher, teach_mean, teach_std, teach_size = None, None, None, 0
    if separate_teacher:
        t_enc, teach_mean, teach_std = load_encoder(args.repa_teacher, dev)
        teach_size = int(ENCODERS[args.repa_teacher]["size"])
        repa_teacher = FrozenPatchTeacher(t_enc, ENCODERS[args.repa_teacher]["prefix"]).to(dev).eval().requires_grad_(False)
    split_idx = 12 - int(args.num_unfrozen)
    repa_tail = DINOFrozenTail(
        blocks=[copy.deepcopy(dino_full.blocks[i]) for i in range(split_idx, 12)],
        norm=copy.deepcopy(dino_full.norm),
        attn_pool=copy.deepcopy(pool_full),
        sem_scale=sem_scale,
    ).to(dev).eval().requires_grad_(False)

    vreg_tail: VariationalDINOTail | None = None
    if is_trainable_dino:
        vreg_tail = VariationalDINOTail(
            blocks=[copy.deepcopy(dino_full.blocks[i]) for i in range(split_idx, 12)],
            norm=copy.deepcopy(dino_full.norm),
            embed_dim=768,
            sigma_0=sigma_0,
            attn_pool=copy.deepcopy(pool_full),
            sem_scale=sem_scale,
        ).to(dev).eval()
        # Keep .eval() (no accidental dropout) while enabling gradients on trainable tail params!
        for p in vreg_tail.parameters():
            p.requires_grad = True
        if not is_variational:
            for p in vreg_tail.log_sigma_head.parameters():
                p.requires_grad = False

    if args.full_dino:
        assert args.num_unfrozen == 12 and args.mode in ("coreg", "vreg_full")
        # Independent teacher and adaptive stems. Inputs to both tails are normalized RGB.
        repa_tail.stem = DINOEarlyTrunk(copy.deepcopy(dino_full), 0).to(dev).eval().requires_grad_(False)
        vreg_tail.stem = DINOEarlyTrunk(dino_full, 0).to(dev).eval().requires_grad_(True)
        dino_early = nn.Identity().to(dev)
    else:
        dino_early = DINOEarlyTrunk(dino_full, split_idx=split_idx).to(dev).eval().requires_grad_(False)
    del dino_full
    gc.collect()
    torch.cuda.empty_cache()

    # Save immutable checksums of frozen repa_tail and dino_early weights for smoke-mode assertion
    repa_tail_checksum = sum(float(p.detach().float().abs().sum().item()) for p in repa_tail.parameters())
    dino_early_checksum = sum(float(p.detach().float().abs().sum().item()) for p in dino_early.parameters())
    teacher_checksum = sum(float(p.detach().float().abs().sum().item()) for p in repa_teacher.parameters()) if repa_teacher is not None else 0.0
    if args.full_dino:
        assert vreg_tail is not None and hasattr(vreg_tail, "stem") and hasattr(repa_tail, "stem")
        repa_ptrs = {p.data_ptr() for p in repa_tail.parameters()}
        vreg_ptrs = {p.data_ptr() for p in vreg_tail.parameters()}
        assert len(repa_ptrs & vreg_ptrs) == 0, "FullDINO teacher and adaptive encoder must share ZERO parameters!"

    # 3. Build SiT-B/2 + REG entanglement + EMA (exact seed=0 parity)
    def build_reg_sit(seed: int) -> REGSiT:
        np.random.seed(seed)
        torch.manual_seed(seed)
        base = repa_sit.SiT(
            path_type="linear",
            input_size=32,
            patch_size=2,
            in_channels=4,
            hidden_size=SIT_SIZES[args.model_size]["hidden_size"],
            decoder_hidden_size=SIT_SIZES[args.model_size]["hidden_size"],
            encoder_depth=SIT_SIZES[args.model_size]["encoder_depth"],
            depth=SIT_SIZES[args.model_size]["depth"],
            num_heads=SIT_SIZES[args.model_size]["num_heads"],
            mlp_ratio=4.0,
            class_dropout_prob=0.1,
            num_classes=1000,
            use_cfg=True,
            z_dims=[768],
            projector_dim=2048,
            fused_attn=True,
            qk_norm=False,
        )
        return REGSiT(base, modulate_fn=repa_sit.modulate, cls_token_dim=768)

    raw_model = build_reg_sit(args.seed).to(dev)
    ema_model = build_reg_sit(args.seed).to(dev).eval().requires_grad_(False)
    ema_model.load_state_dict(raw_model.state_dict(), strict=True)

    sit_trainable = [p for p in raw_model.parameters() if p.requires_grad]
    dino_trainable = [p for p in vreg_tail.parameters() if p.requires_grad] if vreg_tail is not None else []
    opt_groups = [{"params": sit_trainable, "lr": float(args.lr_sit), "name": "sit"}]
    if dino_trainable:
        opt_groups.append({"params": dino_trainable, "lr": float(args.lr_dino), "name": "dino_vreg"})

    opt = torch.optim.AdamW(
        opt_groups,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        fused=True,
    )

    log(
        f"[params] sit_trainable={sum(p.numel() for p in sit_trainable)/1e6:.2f}M, "
        f"dino_trainable={sum(p.numel() for p in dino_trainable)/1e6:.2f}M"
    )

    # 4. Resume from local, HF, or common --init-from warmup checkpoint
    cur_step = 0
    resumed_rng = False
    local_latest = ckpt_dir / "latest.pt"
    if not IS_MAIN:
        dist_barrier()  # wait for rank 0 to place latest.pt (init-from / HF resume)
    if IS_MAIN and (not args.smoke_mode) and (not local_latest.is_file()) and args.init_from and (not args.resume_from_hf or api is None or not api.file_exists(args.repo, f"{remote_prefix}/checkpoints/latest.pt", repo_type="model")):
        init_src = Path(args.init_from)
        if init_src.is_file():
            shutil.copy2(init_src, local_latest)
            log(f"[init-from] Copied common warmup ckpt {init_src} -> {local_latest} ({local_latest.stat().st_size / 1e6:.1f} MB)")
        elif api is not None and api.file_exists(args.repo, args.init_from, repo_type="model"):
            dl_p = retry_op(
                lambda: hf_hub_download(args.repo, args.init_from, repo_type="model", token=tok_hf),
                label="dl:init_from",
            )
            shutil.copy2(dl_p, local_latest)
            log(f"[init-from] Downloaded HF common warmup ckpt {args.repo}/{args.init_from} -> {local_latest}")
        else:
            raise FileNotFoundError(f"--init-from checkpoint not found locally or on HF: {args.init_from}")

    if IS_MAIN and (not args.smoke_mode) and args.resume_from_hf and (not local_latest.is_file()) and api is not None:
        try:
            remote_latest = f"{remote_prefix}/checkpoints/latest.pt"
            if api.file_exists(args.repo, remote_latest, repo_type="model"):
                log(f"[hf resume] Downloading {args.repo}/{remote_latest} ...")
                dl_p = retry_op(
                    lambda: hf_hub_download(args.repo, remote_latest, repo_type="model", token=tok_hf),
                    label="dl:latest.pt",
                )
                shutil.copy2(dl_p, local_latest)
                for fn in ("train_log.csv", "diag.jsonl"):
                    rfn = f"{remote_prefix}/{fn}"
                    if api.file_exists(args.repo, rfn, repo_type="model"):
                        lp = hf_hub_download(args.repo, rfn, repo_type="model", token=tok_hf)
                        shutil.copy2(lp, run_dir / fn)
                log(f"[hf resume] Restored {local_latest} ({local_latest.stat().st_size / 1e6:.1f} MB)")
        except Exception as e:
            if args.mode in GRAD_MODES:
                raise
            log(f"[hf resume] Skipped ({type(e).__name__}: {e})")

    if IS_MAIN:
        dist_barrier()
    if (not args.smoke_mode) and local_latest.is_file() and local_latest.stat().st_size > 200_000_000:
        ck = torch.load(str(local_latest), map_location="cpu", weights_only=False)
        raw_model.load_state_dict(strip_sd_keys(ck["model"]), strict=True)
        ema_model.load_state_dict(strip_sd_keys(ck["ema"]), strict=True)
        if vreg_tail is not None and "vreg_tail" in ck and ck["vreg_tail"] is not None:
            vreg_tail.load_state_dict(strip_sd_keys(ck["vreg_tail"]), strict=True)
        if args.mode in GRAD_MODES:
            old = ck.get("cfg", {})
            assert bool(old.get("full_dino", False)) == args.full_dino, "Encoder scope mismatch"
            assert int(old.get("num_unfrozen", 4)) == args.num_unfrozen
            assert bool(old.get("repa_to_encoder", False)) == bool(args.repa_to_encoder), "REPA routing mismatch"
            assert old.get("model_size", "B") == args.model_size, "SiT size mismatch"
            assert old.get("sem_encoder", "dinov2") == args.sem_encoder and old.get("repa_teacher", "dinov2") == args.repa_teacher, "Encoder/teacher mismatch"
            assert abs(float(old.get("sem_scale_value", 1.0)) - sem_scale) < 1e-9, "Semantic token scale mismatch"
            assert int(old.get("world_size", 1)) * int(old.get("grad_accum", 1)) == WORLD * args.grad_accum or args.allow_ga_change, \
                "WORLD x grad_accum changed (microbatch numerics/RNG would differ); pass --allow-ga-change to accept"
            for key in ("seed", "grad_accum", "lr_sit", "lr_dino", "beta", "lambda_repa", "warmup_steps"):
                if key == "grad_accum" and args.allow_ga_change and key in old and old[key] != args.grad_accum:
                    log(f"[P3.1 CONFOUND] grad_accum {old[key]} -> {args.grad_accum} (global batch 256 unchanged; microbatch RNG/numerics differ)")
                    continue
                if key in old: assert old[key] == getattr(args,key), f"Resume config mismatch: {key}"
        opt.load_state_dict(ck["opt"])
        cur_step = int(ck["steps"])
        if args.mode in GRAD_MODES:
            assert cur_step == warmup_steps or ck.get("mode") == args.mode, "Wrong arm checkpoint"
            assert cur_step <= stop_step, "Checkpoint beyond target"
            assert all(k in ck for k in ("rng_cpu", "rng_cuda", "rng_numpy")), "Missing RNG state"
        rr = ck.get("rng_ranks")
        if WORLD > 1 and rr is not None and len(rr) == WORLD:
            ck["rng_cpu"], ck["rng_cuda"], ck["rng_numpy"] = rr[RANK]
        elif WORLD > 1:
            ck["rng_cpu"] = ck["rng_cuda"] = ck["rng_numpy"] = None  # fall back to rank-offset reseed below
            log("[resume] checkpoint has no per-rank RNG for this world size; reseeding per rank")
        if "rng_cpu" in ck and ck["rng_cpu"] is not None:
            torch.set_rng_state(ck["rng_cpu"])
            resumed_rng = True
        if "rng_cuda" in ck and ck["rng_cuda"] is not None:
            try:
                torch.cuda.set_rng_state(ck["rng_cuda"], device=dev)
            except Exception:
                pass
        if "rng_numpy" in ck and ck["rng_numpy"] is not None:
            np.random.set_state(ck["rng_numpy"])
        del ck
        # Truncate any stale log/diag rows beyond resumed cur_step (guarantees monotonic zero-duplicate logs!)
        csv_res = run_dir / "train_log.csv"
        if IS_MAIN and csv_res.is_file():
            lines_c = csv_res.read_text().splitlines()
            if lines_c:
                kept = [lines_c[0]] + [ln for ln in lines_c[1:] if ln.strip() and int(ln.split(",", 1)[0]) <= cur_step]
                csv_res.write_text("\n".join(kept) + "\n")
        diag_res = run_dir / "diag.jsonl"
        if IS_MAIN and diag_res.is_file():
            kept_d = [ln for ln in diag_res.read_text().splitlines() if ln.strip() and int(json.loads(ln)["step"]) <= cur_step]
            diag_res.write_text(("\n".join(kept_d) + "\n") if kept_d else "")
        for jl in ("repr_trace.jsonl", "gradient_audit.jsonl"):
            jp = run_dir / jl
            if IS_MAIN and jp.is_file():
                kept_j = [ln for ln in jp.read_text().splitlines() if ln.strip() and int(json.loads(ln)["step"]) <= cur_step]
                jp.write_text(("\n".join(kept_j) + "\n") if kept_j else "")
        log(f"[resume] Resumed from {local_latest} at step={cur_step}")
    else:
        log(f"[init] Fresh random-init REGSiT-{args.model_size}/2 (seed={args.seed}, mode={args.mode}, world={WORLD})")

    raw_named = dict(raw_model.named_parameters())
    ema_pairs = [(ep, raw_named[en]) for en, ep in ema_model.named_parameters()]

    # 5. Compile static-shape modules
    fwd_sit = raw_model
    fwd_dino_early = dino_early
    fwd_repa_tail = repa_tail
    fwd_teacher = repa_teacher
    fwd_vreg_tail = vreg_tail
    if not args.no_compile:
        try:
            if is_imgonly_routing or args.mode in GRAD_MODES:
                from torch._functorch import config as functorch_config  # not loaded by `import torch`
                functorch_config.donated_buffer = False  # audits and V-REG-IO run backward twice on one graph
            fwd_sit = torch.compile(raw_model)
            fwd_dino_early = torch.compile(dino_early)
            fwd_repa_tail = torch.compile(repa_tail)
            if repa_teacher is not None:
                fwd_teacher = torch.compile(repa_teacher)
            if vreg_tail is not None:
                fwd_vreg_tail = torch.compile(vreg_tail)
            log("[compile] torch.compile enabled for REGSiT + DINO trunks/tails")
        except Exception as e:
            if args.mode in GRAD_MODES:
                raise  # all arms must run the same way: no silent fallback to eager
            fwd_sit, fwd_dino_early, fwd_repa_tail, fwd_vreg_tail = raw_model, dino_early, repa_tail, vreg_tail
            log(f"[compile] skipped ({e})")

    # 6. Evaluation Helpers
    @torch.no_grad()
    def extract_cls_on_u8(rgb_u8: torch.Tensor, use_vreg_current: bool) -> dict[str, Any]:
        """Extract clean [CLS] (with reference RMS constraint for SC modes) + full scale/drift/rank telemetry."""
        cls_l, raw_l, ref_l, sig_l, dmu_l = [], [], [], [], []
        for b0 in range(0, len(rgb_u8), 128):
            b1 = min(b0 + 128, len(rgb_u8))
            inp = enc_preprocess(rgb_u8[b0:b1].to(dev), dino_mean, dino_std, sem_size)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h7 = dino_early(inp)
                h_cls_froz, _ = repa_tail(h7)
                if use_vreg_current and vreg_tail is not None:
                    u_cur, log_sig, dmu = vreg_tail(h7)
                else:
                    u_cur, log_sig, dmu = h_cls_froz, None, None
            r_f = h_cls_froz.float()
            u_f = u_cur.float()
            if use_vreg_current and is_scale_constrained:
                mu_f, _, _ = apply_reference_rms_constraint(u_f, r_f, eps=rms_eps)
            else:
                mu_f = u_f
            cls_l.append(mu_f.cpu())
            raw_l.append(u_f.cpu())
            ref_l.append(r_f.cpu())
            if dmu is not None:
                dmu_l.append(dmu.float().cpu())
            if log_sig is not None and is_variational:
                sig_l.append(log_sig.exp().float().cpu())

        c0_all = torch.cat(cls_l, dim=0)
        raw_all = torch.cat(raw_l, dim=0)
        ref_all = torch.cat(ref_l, dim=0)
        rms_raw_s = raw_all.pow(2).mean(dim=-1).sqrt()
        rms_norm_s = c0_all.pow(2).mean(dim=-1).sqrt()
        rms_ref_s = ref_all.pow(2).mean(dim=-1).sqrt()
        cos_froz = F.cosine_similarity(c0_all, ref_all, dim=-1)
        centered_var = float(c0_all.double().var(dim=0, unbiased=False).mean().item())
        # Covariance spectrum on centered representation
        xc = c0_all.double() - c0_all.double().mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(xc)
        eigs = (sv ** 2) / max(xc.shape[0], 1)
        eig_sum = float(eigs.sum().item()) + 1e-12
        cum_e = torch.cumsum(eigs, dim=0) / eig_sum
        cov_spectrum = {
            "eig_sum": round(eig_sum, 5),
            "var_frac_top1": round(float(cum_e[0].item()), 5),
            "var_frac_top5": round(float(cum_e[min(4, len(cum_e) - 1)].item()), 5),
            "var_frac_top10": round(float(cum_e[min(9, len(cum_e) - 1)].item()), 5),
            "var_frac_top32": round(float(cum_e[min(31, len(cum_e) - 1)].item()), 5),
            "var_frac_top64": round(float(cum_e[min(63, len(cum_e) - 1)].item()), 5),
            "var_frac_top128": round(float(cum_e[min(127, len(cum_e) - 1)].item()), 5),
            "eig_top10": [round(float(v), 5) for v in eigs[:10].tolist()],
            "eig_ratio_1_to_10": round(float(eigs[0].item() / max(float(eigs[min(9, len(eigs) - 1)].item()), 1e-12)), 3),
            "eig_ratio_1_to_64": round(float(eigs[0].item() / max(float(eigs[min(63, len(eigs) - 1)].item()), 1e-12)), 3),
        }
        out: dict[str, Any] = {
            "c0": c0_all,
            "sigma_tensor": torch.cat(sig_l, dim=0) if sig_l else None,
            "raw_c0": raw_all,
            "ref_c0": ref_all,
            "mu_std": round(float(c0_all.std().item()), 5),
            "mu_centered_var_mean": round(centered_var, 5),
            "mu_effective_rank": round(matrix_effective_rank(c0_all), 2),
            "mu_erank_entropy": round(matrix_entropy_erank(c0_all), 2),
            "cov_spectrum": cov_spectrum,
            "raw_effective_rank": round(matrix_effective_rank(raw_all), 2),
            "raw_erank_entropy": round(matrix_entropy_erank(raw_all), 2),
            "raw_rms_mean": round(float(rms_raw_s.mean().item()), 5),
            "raw_rms_std": round(float(rms_raw_s.std().item()), 5),
            "raw_rms_min": round(float(rms_raw_s.min().item()), 5),
            "raw_rms_max": round(float(rms_raw_s.max().item()), 5),
            "raw_global_rms": round(float(raw_all.pow(2).mean().sqrt().item()), 5),
            "norm_rms_mean": round(float(rms_norm_s.mean().item()), 5),
            "norm_rms_std": round(float(rms_norm_s.std().item()), 5),
            "norm_rms_min": round(float(rms_norm_s.min().item()), 5),
            "norm_rms_max": round(float(rms_norm_s.max().item()), 5),
            "norm_global_rms": round(float(c0_all.pow(2).mean().sqrt().item()), 5),
            "ref_rms_mean": round(float(rms_ref_s.mean().item()), 5),
            "ref_rms_std": round(float(rms_ref_s.std().item()), 5),
            "rms_norm_to_ref_max_diff": round(float((rms_norm_s - rms_ref_s).abs().max().item()), 7),
            "cos_to_frozen_mean": round(float(cos_froz.mean().item()), 5),
            "cos_to_frozen_p10": round(float(torch.quantile(cos_froz, 0.10).item()), 5),
            "cos_to_frozen_p90": round(float(torch.quantile(cos_froz, 0.90).item()), 5),
        }
        if dmu_l:
            dmu_all = torch.cat(dmu_l, dim=0)
            out["delta_mu_rms"] = round(float(dmu_all.pow(2).mean().sqrt().item()), 5)
        if sig_l:
            sig_all = torch.cat(sig_l, dim=0)
            out["sigma_mean"] = round(float(sig_all.mean().item()), 5)
            out["sigma_min"] = round(float(sig_all.min().item()), 5)
            out["sigma_max"] = round(float(sig_all.max().item()), 5)
            out["sigma_std_channels"] = round(float(sig_all.mean(dim=0).std().item()), 5)
            out["sigma_std_images"] = round(float(sig_all.mean(dim=1).std().item()), 5)
        elif is_sc_fixed_noise or args.mode == "reg_fixed_noise":
            out["sigma_mean"] = round(float(args.sigma_fixed), 5)
            out["sigma_min"] = round(float(args.sigma_fixed), 5)
            out["sigma_max"] = round(float(args.sigma_fixed), 5)
            out["sigma_std_channels"] = 0.0
            out["sigma_std_images"] = 0.0
        return out

    @torch.no_grad()
    def run_pre_unfreeze_parity_audit(step_tag: int) -> dict[str, Any]:
        """Verify output parity before unfreeze, normalization axes, RMS stats, and fixed-noise endpoint shift."""
        info = extract_cls_on_u8(val_rgb224, use_vreg_current=True)
        u_raw, mu_norm, r_ref = info["raw_c0"], info["c0"], info["ref_c0"]
        max_u_diff = float((u_raw - r_ref).abs().max().item())
        max_mu_diff = float((mu_norm - r_ref).abs().max().item())
        cos_u = float(F.cosine_similarity(u_raw, r_ref, dim=-1).mean().item())
        cos_mu = float(F.cosine_similarity(mu_norm, r_ref, dim=-1).mean().item())
        sig_ep = float(args.sigma_fixed) if is_sc_fixed_noise else 0.0
        ep_c0 = mu_norm + sig_ep * val_xi_c if sig_ep > 0.0 else mu_norm
        ep_rms = float(ep_c0.pow(2).mean().sqrt().item())
        ref_var = float(r_ref.double().var(unbiased=False).item())
        audit = {
            "step": step_tag,
            "mode": args.mode,
            "run_name": args.run_name,
            "init_from": args.init_from,
            "norm_axis": "per_sample_channel_dim=-1 (keepdim=True, shape [B, 1] over D=768; strictly batch-independent, r_frozen detached)",
            "rms_eps": rms_eps,
            "max_abs_diff_u_vs_rfrozen": max_u_diff,
            "max_abs_diff_mu_vs_rfrozen": max_mu_diff,
            "cos_u_vs_rfrozen_mean": round(cos_u, 7),
            "cos_mu_vs_rfrozen_mean": round(cos_mu, 7),
            "raw_rms_mean": info["raw_rms_mean"],
            "raw_rms_std": info["raw_rms_std"],
            "raw_global_rms": info["raw_global_rms"],
            "norm_rms_mean": info["norm_rms_mean"],
            "norm_rms_std": info["norm_rms_std"],
            "norm_global_rms": info["norm_global_rms"],
            "ref_rms_mean": info["ref_rms_mean"],
            "ref_rms_std": info["ref_rms_std"],
            "rms_norm_to_ref_max_diff": info["rms_norm_to_ref_max_diff"],
            "fixed_noise_sigma": sig_ep,
            "endpoint_global_rms_at_resume": round(ep_rms, 5),
            "endpoint_rms_delta_pct_at_resume": round(100.0 * (ep_rms - info["norm_global_rms"]) / max(info["norm_global_rms"], 1e-12), 4),
            "fixed_noise_var_over_rfrozen_var_pct": round(100.0 * (sig_ep ** 2) / max(ref_var, 1e-12), 4),
            "endpoint_note": (
                f"Mean mu_sc matches the frozen encoder (max_diff={max_mu_diff:.2e}); fixed Gaussian endpoint noise "
                f"sigma={sig_ep:.4f} adds isotropic variance {sig_ep**2:.5f} (+{100.0*(sig_ep**2)/max(ref_var,1e-12):.2f}% of r_frozen var, "
                f"shifting endpoint global RMS from {info['norm_global_rms']:.4f} to {ep_rms:.4f})."
                if sig_ep > 0.0
                else f"Deterministic endpoint c0=mu_sc matches the frozen encoder (max_diff={max_mu_diff:.2e}, cos={cos_mu:.7f})."
            ),
        }
        if step_tag <= warmup_steps:
            assert max_u_diff < 1e-3, f"Pre-unfreeze parity failed: max_abs_diff(u_phi, r_frozen)={max_u_diff}"
            assert max_mu_diff < 1e-3, f"Pre-unfreeze SC parity failed: max_abs_diff(mu_sc, r_frozen)={max_mu_diff}"
            assert info["rms_norm_to_ref_max_diff"] < 1e-4, f"RMS match failed: {info['rms_norm_to_ref_max_diff']}"
        (run_dir / "parity_audit.json").write_text(json.dumps(audit, indent=2))
        log(f"[PARITY AUDIT {args.run_name} st={step_tag}] {json.dumps(audit)}")
        return audit

    @torch.no_grad()
    def eval_val_vloss(net: REGSiT, c0_val: torch.Tensor) -> dict[str, Any]:
        net.eval()
        x0 = val_b["x0"].float()
        eps = val_b["eps"].float()
        y_v = val_b["y"]
        res_img, res_img_null, res_orc_util, res_sem, res_sem_norm = {}, {}, {}, {}, {}
        for sig in SIGMAS:
            tot_img, tot_img_null, tot_sem, tot_sem_tgt = 0.0, 0.0, 0.0, 0.0
            for b0 in range(0, len(x0), 128):
                b1 = min(b0 + 128, len(x0))
                x0b = x0[b0:b1].to(dev)
                epb = eps[b0:b1].to(dev)
                yb = y_v[b0:b1].to(dev)
                c0b = c0_val[b0:b1].to(dev)
                epcb = val_eps_c[b0:b1].to(dev)
                xt = (1.0 - sig) * x0b + sig * epb
                ct = (1.0 - sig) * c0b + sig * epcb
                tt = torch.full((b1 - b0,), sig, device=dev, dtype=torch.float32)
                vz_tgt_b = epb - x0b
                vc_tgt_b = epcb - c0b
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vz, vc, _ = net(xt, tt, yb, cls_token=ct, return_proj=False)
                    vz_null, _, _ = net(xt, tt, yb, cls_token=epcb, return_proj=False)
                n_b = float(b1 - b0)
                tot_img += float(((vz.float() - vz_tgt_b) ** 2).mean().item()) * n_b
                tot_img_null += float(((vz_null.float() - vz_tgt_b) ** 2).mean().item()) * n_b
                tot_sem += float(((vc.float() - vc_tgt_b) ** 2).mean().item()) * n_b
                tot_sem_tgt += float((vc_tgt_b ** 2).mean().item()) * n_b
            N = float(len(x0))
            ri = tot_img / N
            rn = tot_img_null / N
            rs = tot_sem / N
            rsn = tot_sem / max(tot_sem_tgt, 1e-12)
            res_img[f"s{sig:.1f}"] = round(ri, 5)
            res_img_null[f"s{sig:.1f}"] = round(rn, 5)
            res_orc_util[f"s{sig:.1f}"] = round(rn - ri, 5)
            res_sem[f"s{sig:.1f}"] = round(rs, 5)
            res_sem_norm[f"s{sig:.1f}"] = round(rsn, 5)
        for d in (res_img, res_img_null, res_orc_util, res_sem, res_sem_norm):
            d["mean"] = round(float(np.mean(list(d.values()))), 5)
        return {"img": res_img, "img_null": res_img_null, "oracle_utility": res_orc_util, "sem": res_sem, "sem_norm": res_sem_norm}

    @torch.no_grad()
    def eval_block_probe_null(net: REGSiT, block_idx: int) -> dict[str, float]:
        """5-fold null-class linear probe on imagenette500 (image patches only, uninformed noise c_t)."""
        net.eval()
        z0, eps = in500_b["z0"].float(), in500_b["eps"].float()
        y_in = torch.full_like(in500_b["y_in1k"], NULL_LABEL)
        y_loc = in500_b["y_local"].numpy()
        cap: dict[str, torch.Tensor] = {}
        hk = net.sit.blocks[block_idx].register_forward_hook(lambda _m, _i, out: cap.__setitem__("h", out.detach()))
        feats = []
        try:
            for b0 in range(0, len(z0), 100):
                b1 = min(b0 + 100, len(z0))
                xt = 0.5 * z0[b0:b1].to(dev) + 0.5 * eps[b0:b1].to(dev)
                ct = in500_eps_c[b0:b1].to(dev)  # Pure noise -> zero oracle leakage!
                tt = torch.full((b1 - b0,), 0.5, device=dev, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _ = net(xt, tt, y_in[b0:b1].to(dev), cls_token=ct, return_proj=False)
                # Pool ONLY spatial image tokens h[:, 1:] (exclude prepended cls slot 0)
                feats.append(cap["h"][:, 1:].float().mean(dim=1).cpu().numpy())
        finally:
            hk.remove()
        X = np.concatenate(feats, axis=0)
        skf = StratifiedKFold(n_splits=5, shuffle=False)
        accs = []
        for tr_i, te_i in skf.split(X, y_loc):
            sc = StandardScaler().fit(X[tr_i])
            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=0).fit(sc.transform(X[tr_i]), y_loc[tr_i])
            accs.append(float((clf.predict(sc.transform(X[te_i])) == y_loc[te_i]).mean()))
        return {"top1_pct": round(100.0 * float(np.mean(accs)), 2), "std_pct": round(100.0 * float(np.std(accs)), 2)}

    def run_sampling_and_fid(
        net: REGSiT, step_label: int, nfe_list: tuple[int, ...], num_samples: int = 10_000, run_adm: bool = True
    ) -> dict[str, Any]:
        """Euler ODE joint sampling (t: 1.0 -> 0.0, float64 state) + isolated subprocess ADM FID."""
        if run_adm:
            assert ref_npz_vol.is_file() and pb_vol.is_file(), f"Missing ADM assets in {args.adm_dir}"
            if not pb_local.is_file():
                shutil.copyfile(pb_vol, pb_local)

        trunk = build_reg_sit(0).to(dev).eval().requires_grad_(False)
        trunk.load_state_dict({k: v.detach().float().cpu() for k, v in net.state_dict().items()}, strict=True)
        try:
            fwd_s = torch.compile(trunk) if not args.no_compile else trunk
        except Exception:
            fwd_s = trunk

        vae_dec = (
            AutoencoderKL.from_pretrained(SD_VAE_DEC_REPO, revision=SD_VAE_DEC_REV, use_safetensors=True)
            .to(dev)
            .eval()
            .requires_grad_(False)
        )

        def noise_z(indices, base_seed: int) -> torch.Tensor:
            out = torch.empty((len(indices), 4, 32, 32), dtype=torch.float32)
            for j, i in enumerate(indices):
                out[j] = torch.randn((4, 32, 32), generator=torch.Generator().manual_seed(base_seed + int(i)))
            return out

        def noise_c(indices, base_seed: int) -> torch.Tensor:
            out = torch.empty((len(indices), 768), dtype=torch.float32)
            for j, i in enumerate(indices):
                out[j] = torch.randn((768,), generator=torch.Generator().manual_seed(base_seed + int(i)))
            return out

        @torch.no_grad()
        def sample_batch(indices, labels_b, z_seed: int, c_seed: int, nfe: int) -> tuple[np.ndarray, float]:
            x = noise_z(indices, z_seed).to(dev).to(torch.float64)
            cx = noise_c(indices, c_seed).to(dev).to(torch.float64)
            y = torch.as_tensor(labels_b, device=dev, dtype=torch.long)
            t_steps = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64)
            for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
                dt = t_next - t_cur  # negative (-1 / nfe)
                t_in = torch.full((x.shape[0],), float(t_cur), device=dev, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vz, vc, _ = fwd_s(x.to(torch.float32), t_in, y, cls_token=cx.to(torch.float32), return_proj=False)
                x = x + dt * vz.to(torch.float64)
                cx = cx + dt * vc.to(torch.float64)
            cls_gen_std = float(cx.float().std().item())
            dec_chunks = []
            for s0 in range(0, x.shape[0], 50):
                z_s = x[s0 : s0 + 50].float() / SD_VAE_SCALE
                with torch.autocast("cuda", dtype=torch.float16):
                    im = ((vae_dec.decode(z_s).sample.float() + 1.0) / 2.0).clamp(0.0, 1.0)
                dec_chunks.append(
                    torch.clamp(255.0 * im, 0.0, 255.0).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
                )
            return np.concatenate(dec_chunks, axis=0), cls_gen_std

        results: dict[str, Any] = {}
        gl = np.random.RandomState(0).choice(1000, size=64, replace=False)
        sample_bs = 500 if torch.cuda.get_device_properties(0).total_memory > 30e9 else 250

        # Sample all requested NFEs before freeing GPU models, then run ADM subprocesses
        npz_paths: dict[int, tuple[Path, Path, float, float, float]] = {}
        for nfe in nfe_list:
            eval_id = f"{args.run_name}_{step_label // 1000}k_nfe{nfe}"
            ev_dir = run_dir / "fid_tmp" / eval_id
            ev_dir.mkdir(parents=True, exist_ok=True)
            grid_p = grids_dir / f"grid_{step_label // 1000}k_nfe{nfe}.png"

            if num_samples >= 64:
                grid_imgs, _ = sample_batch(np.arange(64), gl, GRID_SEED, GRID_CLS_SEED, nfe)
                g64 = grid_imgs.reshape(8, 8, 256, 256, 3).transpose(0, 2, 1, 3, 4).reshape(2048, 2048, 3)
                Image.fromarray(g64).resize((1024, 1024), Image.BICUBIC).save(grid_p)
                grid_std = float(grid_imgs.astype(np.float32).std(axis=0).mean())
            else:
                grid_imgs, _ = sample_batch(np.arange(num_samples), np.arange(num_samples) % 1000, GRID_SEED, GRID_CLS_SEED, nfe)
                grid_std = float(grid_imgs.astype(np.float32).std(axis=0).mean())

            all_imgs = np.empty((num_samples, 256, 256, 3), dtype=np.uint8)
            cls_stds = []
            torch.cuda.synchronize(dev)
            t0 = time.time()
            for s0 in range(0, num_samples, min(sample_bs, num_samples)):
                s1 = min(s0 + min(sample_bs, num_samples), num_samples)
                idx = np.arange(s0, s1)
                imgs_b, c_std_b = sample_batch(idx, idx % 1000, NOISE_SEED, CLS_NOISE_SEED, nfe)
                all_imgs[s0:s1] = imgs_b
                cls_stds.append(c_std_b)
                if num_samples >= 1000 and (((s0 // sample_bs) + 1) % max(1, (num_samples // sample_bs) // 5) == 0 or s1 == num_samples):
                    log(f"  [{eval_id}] sampled {s1}/{num_samples} ({time.time() - t0:.1f}s)")
            torch.cuda.synchronize(dev)
            sample_secs = time.time() - t0
            assert np.isfinite(all_imgs).all() and grid_std > 0.5, f"Degenerate samples at nfe={nfe}: grid_std={grid_std}"

            npz_p = ev_dir / f"samples_{num_samples}.npz"
            if run_adm:
                np.savez(npz_p, arr_0=all_imgs, arr_1=(np.arange(num_samples) % 1000))
            del all_imgs
            npz_paths[nfe] = (npz_p, grid_p, sample_secs, grid_std, float(np.mean(cls_stds)))

        del fwd_s, trunk, vae_dec
        gc.collect()
        torch.cuda.empty_cache()

        if not run_adm:
            for nfe, (_, _, sample_secs, grid_std, cls_gen_std) in npz_paths.items():
                results[f"nfe{nfe}"] = {
                    "sample_seconds": round(sample_secs, 2),
                    "grid_std": round(grid_std, 2),
                    "cls_gen_std": round(cls_gen_std, 4),
                }
            return results

        # Run ADM evaluator in isolated subprocess (test actual TF conv2d on GPU before trusting Blackwell sm_120!)
        ev_py = Path(args.gd_dir) / "evaluations" / "evaluator.py"
        adm_py = "/opt/venv-adm/bin/python" if Path("/opt/venv-adm/bin/python").is_file() else sys.executable
        gpu_test_cmd = (
            "import tensorflow as tf; g=tf.config.list_physical_devices('GPU'); "
            "assert len(g)>0; "
            "x=tf.random.normal([2,16,16,3]); k=tf.random.normal([3,3,3,4]); "
            "y=tf.nn.conv2d(x,k,1,'SAME'); print('TF_GPU_OK', y.shape)"
        )
        chk_gpu = subprocess.run(
            [adm_py, "-c", gpu_test_cmd],
            capture_output=True,
            text=True,
            env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", TF_FORCE_GPU_ALLOW_GROWTH="true"),
            timeout=60,
        )
        use_gpu_adm = (chk_gpu.returncode == 0) and ("TF_GPU_OK" in chk_gpu.stdout)
        adm_env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", TF_FORCE_GPU_ALLOW_GROWTH="true")
        if not use_gpu_adm:
            n_thr = str(max(8, min(16, (os.cpu_count() or 16) // 2)))
            adm_env.update(
                CUDA_VISIBLE_DEVICES="",
                TF_NUM_INTRAOP_THREADS=n_thr,
                TF_NUM_INTEROP_THREADS="4",
                OMP_NUM_THREADS=n_thr,
            )
            log(f"[adm] Using isolated CPU TensorFlow ({n_thr} threads; GPU probe rc={chk_gpu.returncode})")
        else:
            log("[adm] Using isolated GPU TensorFlow")

        for nfe, (npz_p, grid_p, sample_secs, grid_std, cls_gen_std) in npz_paths.items():
            ev_dir = npz_p.parent
            wrapper_p = ev_dir / "run_adm_wrapper.py"
            wrapper_p.write_text(
                "import runpy, sys, numpy as np\n"
                "if not hasattr(np, 'bool'): np.bool = bool\n"
                f"ev = {str(ev_py)!r}\n"
                "sys.argv = [ev, *sys.argv[1:]]\n"
                "runpy.run_path(ev, run_name='__main__')\n"
            )
            adm_log = ev_dir / "adm.log"
            t_adm = time.time()
            with open(adm_log, "w") as lf:
                subprocess.run(
                    [adm_py, str(wrapper_p), str(ref_npz_vol), str(npz_p)],
                    cwd=str(adm_work_dir),
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    env=adm_env,
                    check=True,
                )
            txt = adm_log.read_text()
            npz_p.unlink(missing_ok=True)
            metrics: dict[str, Any] = {
                "nfe": nfe,
                "adm_device": "gpu" if use_gpu_adm else "cpu",
                "sample_seconds": round(sample_secs, 2),
                "adm_seconds": round(time.time() - t_adm, 2),
                "grid_std": round(grid_std, 2),
                "cls_gen_std": round(cls_gen_std, 4),
                "grid_path": str(grid_p),
            }
            for k, pat in {
                "is": r"Inception Score:\s*([-\d.eE+]+)",
                "fid": r"FID:\s*([-\d.eE+]+)",
                "sfid": r"sFID:\s*([-\d.eE+]+)",
                "precision": r"Precision:\s*([-\d.eE+]+)",
                "recall": r"Recall:\s*([-\d.eE+]+)",
            }.items():
                m = re.search(pat, txt)
                assert m, f"Missing {k} in ADM log:\n{txt[-1200:]}"
                metrics[k] = float(m.group(1))
            results[f"nfe{nfe}"] = metrics
            hf_push(grid_p, f"grids/{grid_p.name}", f"[{args.run_name}] grid {step_label // 1000}k nfe={nfe}")
            log(
                f"[FID {args.run_name} @ {step_label // 1000}k nfe={nfe}] "
                f"FID={metrics['fid']:.2f} sFID={metrics['sfid']:.2f} IS={metrics['is']:.2f} "
                f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
                f"cls_gen_std={metrics['cls_gen_std']:.3f} ({metrics['sample_seconds']:.1f}s+{metrics['adm_seconds']:.1f}s)"
            )
        return results

    # 7. DataLoader (exact M2 WdsLatents + ResumableSampler seed=0 parity)
    dataset = WdsLatents(Path(args.data_dir), cache=48)
    if WORLD > 1:
        from m2_wds_dataset import DistributedResumableSampler
        sampler = DistributedResumableSampler(len(dataset), 256, args.seed, cur_step, RANK, WORLD)
    else:
        sampler = ResumableSampler(len(dataset), 256, args.seed, cur_step)
    loader = DataLoader(
        dataset,
        batch_size=local_bs,
        sampler=sampler,
        num_workers=int(args.num_workers),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
        multiprocessing_context="spawn",
        worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(args.seed + 13579),
    )
    data_iter = iter(loader)

    # Logging files
    csv_p = run_dir / "train_log.csv"
    diag_p = run_dir / "diag.jsonl"
    fields = [
        "step",
        "coevolve",
        "loss_img",
        "loss_sem",
        "loss_repa",
        "loss_ent",
        "loss_total",
        "grad_norm_sit",
        "grad_norm_dino",
        "sigma_mean",
        "sigma_min",
        "sigma_max",
        "sigma_std_channels",
        "mu_std",
        "delta_mu_rms",
        "raw_rms",
        "norm_rms",
        "ref_rms",
        "cos_frozen",
        "steps_per_sec",
        "elapsed_sec",
        "peak_vram_gb",
        "gpu_hours",
    ]
    if IS_MAIN and not csv_p.exists():
        with open(csv_p, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    def save_ckpt(st: int, push_name: str | None = None) -> Path:
        cp = ckpt_dir / (push_name or "latest.pt")
        tmp = cp.with_suffix(".tmp")
        rng_ranks = None
        if WORLD > 1:  # collective: every rank must call save_ckpt at the same step
            import torch.distributed as dist
            mine = (torch.get_rng_state(), torch.cuda.get_rng_state(dev), np.random.get_state())
            rng_ranks = [None] * WORLD
            dist.all_gather_object(rng_ranks, mine)
            if not IS_MAIN:
                return cp
        payload: dict[str, Any] = {
            "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
            "ema": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            "vreg_tail": (
                {k: v.detach().cpu() for k, v in vreg_tail.state_dict().items()} if vreg_tail is not None else None
            ),
            "opt": opt.state_dict(),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(dev),
            "rng_numpy": np.random.get_state(),
            "steps": st,
            "mode": args.mode,
            "run_name": args.run_name,
            "cfg": {**vars(args), "world_size": WORLD, "sem_scale_value": sem_scale},
            "rng_ranks": rng_ranks,
        }
        torch.save(payload, tmp)
        os.replace(tmp, cp)
        if push_name is not None:
            hf_push(cp, f"checkpoints/{push_name}", f"[{args.run_name}] checkpoint at {st}")
        return cp

    @torch.no_grad()
    def update_ema() -> None:
        mps_l = [mp.detach() for _, mp in ema_pairs]
        eps_l = [ep for ep, _ in ema_pairs]
        torch._foreach_mul_(eps_l, 0.9999)
        torch._foreach_add_(eps_l, mps_l, alpha=1.0 - 0.9999)

    def run_diag(st: int, coevolve_active: bool) -> dict[str, Any]:
        use_cur = is_trainable_dino and coevolve_active
        cls_info = extract_cls_on_u8(val_rgb224, use_vreg_current=use_cur)
        in500_info = extract_cls_on_u8(in500_rgb224, use_vreg_current=use_cur)
        c_in500 = in500_info["c0"].double()
        y_loc_t = in500_b["y_local"].long()
        cls_means = torch.stack([c_in500[y_loc_t == c].mean(0) for c in range(10)], dim=0)
        wc_var = float((c_in500 - cls_means[y_loc_t]).var(dim=0, unbiased=False).mean().item())
        tot_var = float(c_in500.var(dim=0, unbiased=False).mean().item())
        wc_var_frac = round(wc_var / max(tot_var, 1e-12), 4)

        vloss_ema = eval_val_vloss(ema_model, cls_info["c0"])
        vloss_raw = eval_val_vloss(raw_model, cls_info["c0"])
        vloss_raw_noisy = None
        if cls_info.get("sigma_tensor") is not None:
            c0_noisy = cls_info["c0"] + cls_info["sigma_tensor"] * val_xi_c
            vloss_raw_noisy = eval_val_vloss(raw_model, c0_noisy)
        elif is_sc_fixed_noise or args.mode == "reg_fixed_noise":
            c0_noisy = cls_info["c0"] + float(args.sigma_fixed) * val_xi_c
            vloss_raw_noisy = eval_val_vloss(raw_model, c0_noisy)
        b2 = eval_block_probe_null(ema_model, 2)
        b3 = eval_block_probe_null(ema_model, 3)
        b7 = eval_block_probe_null(ema_model, 7)
        raw_model.train()
        rec: dict[str, Any] = {
            "step": st,
            "mode": args.mode,
            "coevolve": coevolve_active,
            "val_vloss_img": vloss_ema["img"],
            "val_vloss_img_null": vloss_ema["img_null"],
            "oracle_utility_img": vloss_ema["oracle_utility"],
            "val_vloss_sem": vloss_ema["sem"],
            "val_vloss_sem_norm": vloss_ema["sem_norm"],
            "raw_val_vloss_img": vloss_raw["img"],
            "raw_val_vloss_img_null": vloss_raw["img_null"],
            "raw_oracle_utility_img": vloss_raw["oracle_utility"],
            "raw_val_vloss_sem": vloss_raw["sem"],
            "raw_val_vloss_sem_norm": vloss_raw["sem_norm"],
            "b2_probe_null": b2,
            "b3_probe_null": b3,
            "b7_probe_null": b7,
            "mu_std": cls_info["mu_std"],
            "mu_centered_var_mean": cls_info["mu_centered_var_mean"],
            "mu_effective_rank": cls_info["mu_effective_rank"],
            "mu_erank_entropy": cls_info["mu_erank_entropy"],
            "cov_spectrum": cls_info["cov_spectrum"],
            "raw_effective_rank": cls_info["raw_effective_rank"],
            "raw_erank_entropy": cls_info["raw_erank_entropy"],
            "raw_rms_mean": cls_info["raw_rms_mean"],
            "raw_rms_std": cls_info["raw_rms_std"],
            "raw_rms_min": cls_info["raw_rms_min"],
            "raw_rms_max": cls_info["raw_rms_max"],
            "raw_global_rms": cls_info["raw_global_rms"],
            "norm_rms_mean": cls_info["norm_rms_mean"],
            "norm_rms_std": cls_info["norm_rms_std"],
            "norm_rms_min": cls_info["norm_rms_min"],
            "norm_rms_max": cls_info["norm_rms_max"],
            "norm_global_rms": cls_info["norm_global_rms"],
            "ref_rms_mean": cls_info["ref_rms_mean"],
            "rms_norm_to_ref_max_diff": cls_info["rms_norm_to_ref_max_diff"],
            "cos_to_frozen_mean": cls_info["cos_to_frozen_mean"],
            "cos_to_frozen_p10": cls_info["cos_to_frozen_p10"],
            "cos_to_frozen_p90": cls_info["cos_to_frozen_p90"],
            "in500_within_class_var": round(wc_var, 5),
            "in500_total_var": round(tot_var, 5),
            "in500_within_class_var_frac": wc_var_frac,
        }
        if vloss_raw_noisy is not None:
            rec["raw_noisy_val_vloss_img"] = vloss_raw_noisy["img"]
            rec["raw_noisy_oracle_utility_img"] = vloss_raw_noisy["oracle_utility"]
            rec["raw_noisy_val_vloss_sem"] = vloss_raw_noisy["sem"]
            rec["raw_noisy_val_vloss_sem_norm"] = vloss_raw_noisy["sem_norm"]
        for k in ("sigma_mean", "sigma_min", "sigma_max", "sigma_std_channels", "sigma_std_images", "delta_mu_rms"):
            if k in cls_info:
                rec[k] = cls_info[k]
        with open(diag_p, "a") as df:
            df.write(json.dumps(rec) + "\n")
        wb_payload = {
            "diag/val_vloss_img_mean": vloss_ema["img"]["mean"],
            "diag/val_vloss_img_null_mean": vloss_ema["img_null"]["mean"],
            "diag/oracle_utility_img_mean": vloss_ema["oracle_utility"]["mean"],
            "diag/oracle_utility_img_s0.5": vloss_ema["oracle_utility"]["s0.5"],
            "diag/raw_val_vloss_img_mean": vloss_raw["img"]["mean"],
            "diag/raw_oracle_utility_img_mean": vloss_raw["oracle_utility"]["mean"],
            "diag/raw_val_vloss_sem_mean": vloss_raw["sem"]["mean"],
            "diag/raw_val_vloss_sem_norm_mean": vloss_raw["sem_norm"]["mean"],
            "diag/val_vloss_sem_mean": vloss_ema["sem"]["mean"],
            "diag/val_vloss_sem_norm_mean": vloss_ema["sem_norm"]["mean"],
            "diag/val_vloss_s0.1": vloss_ema["img"]["s0.1"],
            "diag/val_vloss_s0.5": vloss_ema["img"]["s0.5"],
            "diag/val_vloss_s0.9": vloss_ema["img"]["s0.9"],
            "diag/b2_probe_null": b2["top1_pct"],
            "diag/b3_probe_null": b3["top1_pct"],
            "diag/b7_probe_null": b7["top1_pct"],
            "diag/mu_std": cls_info["mu_std"],
            "diag/mu_centered_var_mean": cls_info["mu_centered_var_mean"],
            "diag/raw_rms_mean": cls_info["raw_rms_mean"],
            "diag/norm_rms_mean": cls_info["norm_rms_mean"],
            "diag/cos_to_frozen_mean": cls_info["cos_to_frozen_mean"],
            "diag/mu_effective_rank": cls_info["mu_effective_rank"],
            "diag/mu_erank_entropy": cls_info["mu_erank_entropy"],
            "diag/in500_within_class_var": round(wc_var, 5),
            "diag/in500_within_class_var_frac": wc_var_frac,
        }
        for k in ("sigma_mean", "sigma_min", "sigma_max", "sigma_std_channels", "sigma_std_images", "delta_mu_rms"):
            if k in cls_info:
                wb_payload[f"diag/{k}"] = cls_info[k]
        wb_log(wb_run, wb_payload, st)
        sig_str = f" sig={cls_info['sigma_mean']:.4f}" if "sigma_mean" in cls_info else ""
        dmu_str = f" dmu={cls_info['delta_mu_rms']:.4f}" if "delta_mu_rms" in cls_info else ""
        log(
            f"[DIAG {args.run_name} st={st}] raw_img={vloss_raw['img']['mean']:.4f}(null={vloss_raw['img_null']['mean']:.4f},orcU={vloss_raw['oracle_utility']['mean']:+.4f}) "
            f"raw_sem={vloss_raw['sem']['mean']:.4f}(norm={vloss_raw['sem_norm']['mean']:.4f}) "
            f"ema_img={vloss_ema['img']['mean']:.4f}(orcU={vloss_ema['oracle_utility']['mean']:+.4f}) "
            f"rms(raw/norm/ref)={cls_info['raw_rms_mean']:.3f}/{cls_info['norm_rms_mean']:.3f}/{cls_info['ref_rms_mean']:.3f} "
            f"cosF={cls_info['cos_to_frozen_mean']:.4f} cVar={cls_info['mu_centered_var_mean']:.3f} wcV={wc_var:.3f}({wc_var_frac:.2f}) "
            f"eR={cls_info['mu_effective_rank']:.1f}/{cls_info['mu_erank_entropy']:.1f}{sig_str}{dmu_str}"
        )
        return rec

    def trace_due(st: int) -> bool:
        if args.trace_every <= 0 or args.smoke_mode:
            return False
        k = args.trace_every
        near = warmup_steps <= st <= warmup_steps + 3000 and st % max(1, k // 4) == 0  # the unfreezing transient
        return near or (st <= 30_000 and st % k == 0) or st % (5 * k) == 0

    @torch.no_grad()
    def run_trace(st: int, coevolve_active: bool) -> None:
        """Encoder-only geometry on val_2048 and imagenette500 (a few seconds): when does the token collapse, when does it recover."""
        use = is_trainable_dino and coevolve_active
        v, n5 = (extract_cls_on_u8(r, use_vreg_current=use) for r in (val_rgb224, in500_rgb224))
        a_, b_ = (z.to(dev).double() - z.to(dev).double().mean(0) for z in (v["c0"], v["ref_c0"]))
        cka = float((a_.T @ b_).square().sum() / ((a_.T @ a_).norm() * (b_.T @ b_).norm()).clamp_min(1e-30))
        c5, y5 = n5["c0"].double(), in500_b["y_local"].long()
        mu5 = torch.stack([c5[y5 == k].mean(0) for k in range(10)])
        rec = {"step": st, "rms": v["raw_rms_mean"], "centered_var": v["mu_centered_var_mean"], "pr_rank": v["mu_effective_rank"],
               "entropy_rank": v["mu_erank_entropy"], "cos_frozen": v["cos_to_frozen_mean"], "cka_frozen": round(cka, 5),
               "in500_within_var": round(float((c5 - mu5[y5]).var(0, unbiased=False).mean()), 6),
               "in500_within_frac": round(float((c5 - mu5[y5]).var(0, unbiased=False).mean() / c5.var(0, unbiased=False).mean().clamp_min(1e-30)), 5)}
        if vreg_tail is not None:
            ent = []
            for u in val_rgb224[:512].split(128):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = dino_early(enc_preprocess(u.to(dev), dino_mean, dino_std, sem_size))
                    for blk in vreg_tail.blocks[:-1]:
                        h = blk(h)
                    w = pool_attention(vreg_tail.attn_pool, vreg_tail.norm(vreg_tail.blocks[-1](h))) if pool_full is not None else cls_attention(vreg_tail.blocks[-1], h)
                w = w.mean(1).double()
                ent.append(-(w * w.clamp_min(1e-30).log()).sum(-1))
            rec["attn_entropy_norm"] = round(float(torch.cat(ent).mean() / math.log(256)), 5)
        with open(run_dir / "repr_trace.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    # 8. Main Training Loop
    parity_audit: dict[str, Any] | None = None
    if IS_MAIN and (is_scale_constrained or (args.mode in GRAD_MODES and cur_step <= warmup_steps)):
        parity_audit = run_pre_unfreeze_parity_audit(cur_step)
    dist_barrier()
    if (not args.smoke_mode) and args.run_init_diag:
        assert WORLD == 1, "--run-init-diag is single-process"
        has_cur_diag = diag_p.is_file() and any(
            int(json.loads(ln)["step"]) == cur_step for ln in diag_p.read_text().splitlines() if ln.strip()
        )
        if not has_cur_diag:
            run_diag(cur_step, coevolve_active=(is_trainable_dino and cur_step >= warmup_steps))
        if args.init_diag_only:
            log(f"[P3.1] init-diag-only: wrote {diag_p} at step {cur_step}; exiting without training")
            return {"init_diag_only": True, "step": cur_step, "diag_path": str(diag_p)}

    if not resumed_rng:
        torch.manual_seed(args.seed + cur_step + 1_000_003 * RANK)
        torch.cuda.manual_seed_all(args.seed + cur_step + 1_000_003 * RANK)
        np.random.seed((args.seed + cur_step + 1_000_003 * RANK) % (2**32))
    raw_model.train()

    acc_keys = (
        "img", "sem", "repa", "ent", "tot", "gn_sit", "gn_dino",
        "sig_mean", "sig_min", "sig_max", "sig_ch_std", "mu_std", "dmu_rms",
        "raw_rms", "norm_rms", "ref_rms", "cos_frozen",
    )
    acc = {k: torch.zeros((), device=dev, dtype=torch.float32) for k in acc_keys}
    n_acc = 0
    t_win = time.time()
    t_start = time.time()
    smoke_dino_grad_seen = False
    smoke_routing_audit: dict[str, Any] | None = None
    use_two_pass_routing = False
    eval_history: dict[str, Any] = {}
    inv_ga = 1.0 / float(ga)

    def routed_microbatch_backward(
        zt_mb: torch.Tensor,
        t_mb: torch.Tensor,
        t_cls: torch.Tensor,
        y_mb: torch.Tensor,
        vz_tgt: torch.Tensor,
        eps_c_mb: torch.Tensor,
        h7: torch.Tensor,
        h_cls_f: torch.Tensor,
        h_patch_f: torch.Tensor,
        xi_mb: torch.Tensor | None,
        beta_eff: float,
        scale_w: float,
        include_img: bool = True,
        include_repa: bool = True,
        include_ent: bool = True,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor | None, torch.Tensor | None,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        """Exact parameter-specific gradient routing:
          - SiT theta receives FULL gradient from: image FM + beta_eff * semantic FM + lambda_repa * REPA
          - Visual encoder phi receives: ONLY image FM (+ original V-REG entropy for vreg_imgonly);
            EXACT ZERO gradient from semantic FM (neither via ct_mb nor via vc_tgt) AND EXACT ZERO from REPA!
          - For scale-constrained modes (`coreg_sc`, `coreg_sc_noise`), applies per-sample reference RMS projection:
            mu = u_phi * RMS(r_frozen.detach()) / (RMS(u_phi) + eps) before optional fixed noise (sigma_fixed).
        """
        nonlocal use_two_pass_routing
        assert fwd_vreg_tail is not None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            u_c, log_sig, dmu = fwd_vreg_tail(h7.detach())
        u_f = u_c.float()
        r_f_det = h_cls_f.detach()
        if is_scale_constrained:
            mu_f, rms_raw_s, rms_ref_s = apply_reference_rms_constraint(u_f, r_f_det, eps=rms_eps)
            rms_norm_s = mu_f.detach().pow(2).mean(dim=-1).sqrt()
        else:
            mu_f = u_f
            rms_raw_s = u_f.detach().pow(2).mean(dim=-1).sqrt()
            rms_ref_s = r_f_det.pow(2).mean(dim=-1).sqrt()
            rms_norm_s = rms_raw_s
        cos_froz_mb = F.cosine_similarity(mu_f.detach(), r_f_det, dim=-1).mean()

        if is_variational:
            log_sig_f = log_sig.float()
            sig_f: torch.Tensor | None = log_sig_f.exp()
            xi = xi_mb if xi_mb is not None else torch.randn_like(mu_f)
            c_mb = mu_f + sig_f * xi
            l_ent_mb = (-tau * log_sig_f.mean()) if include_ent else torch.zeros((), device=dev)
        elif is_sc_fixed_noise:
            sig_val = float(args.sigma_fixed)
            sig_f = torch.full_like(mu_f, sig_val)
            xi = xi_mb if xi_mb is not None else torch.randn_like(mu_f)
            c_mb = mu_f + sig_val * xi
            l_ent_mb = torch.zeros((), device=dev)
        else:
            sig_f = None
            c_mb = mu_f
            l_ent_mb = torch.zeros((), device=dev)

        ct_mb = (1.0 - t_cls) * c_mb + t_cls * eps_c_mb
        vc_tgt_det = eps_c_mb - c_mb.detach()

        if not use_two_pass_routing:
            vz_pred = vc_pred = h_proj = l_img_mb = l_sem_mb = l_repa_mb = ct_sit = g_ct_img = None
            try:
                # Detach ct_sit at SiT boundary so SiT backward NEVER leaks semantic FM or REPA into encoder!
                ct_sit = ct_mb.detach().requires_grad_(True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vz_pred, vc_pred, h_proj = fwd_sit(zt_mb, t_mb, y_mb, cls_token=ct_sit, return_proj=True)
                assert h_proj is not None
                l_img_mb = F.mse_loss(vz_pred.float(), vz_tgt, reduction="mean")
                l_sem_mb = F.mse_loss(vc_pred.float(), vc_tgt_det, reduction="mean")
                l_repa_mb = -(F.normalize(h_proj.float(), dim=-1) * F.normalize(h_patch_f, dim=-1)).sum(dim=-1).mean()

                # Route A: Extract ONLY image FM cotangent d(l_img)/d(ct_sit) (ZERO semantic FM, ZERO REPA!)
                if include_img:
                    g_ct_img = torch.autograd.grad(
                        l_img_mb * scale_w,
                        (ct_sit,),
                        retain_graph=True,
                    )[0]

                # Route B: Standard single fused backward into SiT (img + beta*sem + repa); ct_sit detached -> ZERO leak!
                l_sit = (
                    (l_img_mb if include_img else torch.zeros((), device=dev))
                    + (beta_eff * l_sem_mb if beta_eff > 0.0 else torch.zeros((), device=dev))
                    + (lambda_repa * l_repa_mb if include_repa else torch.zeros((), device=dev))
                )
                if l_sit.requires_grad:
                    (l_sit * scale_w).backward()

                # Route C: Backpropagate ONLY image FM cotangent (+ entropy for vreg_imgonly) into visual encoder!
                if g_ct_img is not None and l_ent_mb.requires_grad:
                    torch.autograd.backward(
                        [ct_mb, l_ent_mb * scale_w],
                        [g_ct_img.detach(), torch.ones((), device=dev, dtype=l_ent_mb.dtype)],
                    )
                elif g_ct_img is not None:
                    ct_mb.backward(g_ct_img.detach())
                elif l_ent_mb.requires_grad:
                    (l_ent_mb * scale_w).backward()
                return (
                    l_img_mb, l_sem_mb, l_repa_mb, l_ent_mb, mu_f, sig_f, dmu,
                    rms_raw_s.detach().mean(), rms_norm_s.mean(), rms_ref_s.mean(), cos_froz_mb,
                )
            except RuntimeError as exc:
                if "retain_graph" in str(exc).lower() or "backward through the graph" in str(exc).lower() or "aot" in str(exc).lower() or "donated" in str(exc).lower():
                    log(f"[routing] torch.compile retain_graph fallback -> exact 2-pass decoupled routing ({exc})")
                    use_two_pass_routing = True
                    del vz_pred, vc_pred, h_proj, l_img_mb, l_sem_mb, l_repa_mb, ct_sit, g_ct_img
                    gc.collect()
                    torch.cuda.empty_cache()
                else:
                    raise

        # Exact 2-pass fallback (ZERO retain_graph on compiled fwd_sit; identical CFG drop mask via RNG restore!)
        rng_fwd = torch.cuda.get_rng_state(dev)
        ct_det = ct_mb.detach()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, vc_pred_d, h_proj_d = fwd_sit(zt_mb, t_mb, y_mb, cls_token=ct_det, return_proj=True)
        assert h_proj_d is not None
        l_sem_mb = F.mse_loss(vc_pred_d.float(), vc_tgt_det, reduction="mean")
        l_repa_mb = -(F.normalize(h_proj_d.float(), dim=-1) * F.normalize(h_patch_f, dim=-1)).sum(dim=-1).mean()
        l_aux = (beta_eff * l_sem_mb if beta_eff > 0.0 else torch.zeros((), device=dev)) + (
            lambda_repa * l_repa_mb if include_repa else torch.zeros((), device=dev)
        )
        if l_aux.requires_grad:
            (l_aux * scale_w).backward()

        torch.cuda.set_rng_state(rng_fwd, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vz_pred, _, _ = fwd_sit(zt_mb, t_mb, y_mb, cls_token=ct_mb, return_proj=False)
        l_img_mb = F.mse_loss(vz_pred.float(), vz_tgt, reduction="mean")
        l_main = (l_img_mb if include_img else torch.zeros((), device=dev)) + l_ent_mb
        if l_main.requires_grad:
            (l_main * scale_w).backward()
        return (
            l_img_mb, l_sem_mb, l_repa_mb, l_ent_mb, mu_f, sig_f, dmu,
            rms_raw_s.detach().mean(), rms_norm_s.mean(), rms_ref_s.mean(), cos_froz_mb,
        )

    # ---- P3.1 benchmark mode: timed steps from the loaded checkpoint, nothing saved/pushed ----
    _bt: list[float] = []
    _util: list[float] = []
    bench_start = cur_step
    if args.bench_steps > 0:
        import threading
        stop_step = cur_step + int(args.bench_warmup) + int(args.bench_steps)
        _util_on, _util_stop = threading.Event(), threading.Event()

        def _util_poll():
            while not _util_stop.is_set():
                if _util_on.is_set():
                    try:
                        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", str(torch.cuda.current_device())],
                                           capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
                        _util.append(float(o[0]))
                    except Exception:
                        pass
                _util_stop.wait(1.0)
        threading.Thread(target=_util_poll, daemon=True).start()
        torch.cuda.synchronize(dev)
        _bt.append(time.perf_counter())
        log(f"[bench] ga={ga} micro_bs={micro_bs} warmup={args.bench_warmup} timed={args.bench_steps} from step {cur_step} (no save/push/diag)")
    log(f"[{args.run_name}] Starting training loop: step {cur_step} -> {stop_step}")
    _dw: list[float] = []
    while cur_step < stop_step:
        _t_d0 = time.perf_counter()
        imgs_u8, moments, y = next(data_iter)
        if args.bench_steps > 0:
            _dw.append(time.perf_counter() - _t_d0)
        imgs_gpu = imgs_u8.to(dev, non_blocking=True)
        ym = y.to(dev, non_blocking=True)
        with torch.no_grad():
            m_gpu = moments.to(dev, non_blocking=True).float()
            mean_m, std_m = torch.chunk(m_gpu, 2, dim=1)
            x0_all = (mean_m + std_m * torch.randn_like(mean_m)) * SD_VAE_SCALE
            eps_z_all = torch.randn_like(x0_all)

        coevolve = is_trainable_dino and (cur_step >= warmup_steps)
        fixed_noise_active = (args.mode == "reg_fixed_noise") and (cur_step >= warmup_steps)
        opt.zero_grad(set_to_none=True)

        for s0 in range(0, local_bs, micro_bs):
            sl = slice(s0, s0 + micro_bs)
            x0_mb = x0_all[sl]
            eps_z_mb = eps_z_all[sl]
            y_mb = ym[sl]
            dino_in = enc_preprocess(imgs_gpu[sl], dino_mean, dino_std, sem_size)

            with torch.no_grad():
                t_mb = torch.rand(micro_bs, device=dev, dtype=torch.float32)
                t_img = t_mb.view(-1, 1, 1, 1)
                t_cls = t_mb.view(-1, 1)
                zt_mb = (1.0 - t_img) * x0_mb + t_img * eps_z_mb
                vz_tgt = eps_z_mb - x0_mb
                eps_c_mb = torch.randn((micro_bs, 768), device=dev, dtype=torch.float32)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h7 = fwd_dino_early(dino_in)
                    h_cls_frozen, h_patch_frozen = fwd_repa_tail(h7)
                    if separate_teacher:
                        h_patch_frozen = fwd_teacher(enc_preprocess(imgs_gpu[sl], teach_mean, teach_std, teach_size))
                h_cls_f = h_cls_frozen.float()
                h_patch_f = h_patch_frozen.float()

            if args.mode in GRAD_MODES and coevolve:
                assert fwd_vreg_tail is not None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mu_c, log_sig, dmu = fwd_vreg_tail(h7.detach())
                mu_f = mu_c.float()
                sig_f = log_sig.float().exp() if is_variational else None
                # Draw posterior noise even for deterministic control, preserving common RNG stream.
                xi = torch.randn_like(mu_f)
                endpoint = mu_f + sig_f * xi if is_variational else mu_f
                l_ent_mb = -tau * log_sig.float().mean() if is_variational else torch.zeros((), device=dev)
                rms_raw_mb = rms_norm_mb = mu_f.detach().pow(2).mean(dim=-1).sqrt().mean()
                rms_ref_mb = h_cls_f.pow(2).mean(dim=-1).sqrt().mean()
                cos_froz_mb = F.cosine_similarity(mu_f.detach(), h_cls_f, dim=-1).mean()
                # Separate leaves let us choose encoder cotangents without changing SiT gradients.
                c_in = endpoint.detach().requires_grad_(True)
                c_target = endpoint.detach().requires_grad_(True)
                ct_mb = (1.0 - t_cls) * c_in + t_cls * eps_c_mb
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vz_pred, vc_pred, h_proj = fwd_sit(zt_mb, t_mb, y_mb, cls_token=ct_mb, return_proj=True)
                l_img_mb = F.mse_loss(vz_pred.float(), vz_tgt)
                l_sem_mb = F.mse_loss(vc_pred.float(), eps_c_mb - c_target)
                l_repa_mb = -(F.normalize(h_proj.float(), dim=-1) * F.normalize(h_patch_f, dim=-1)).sum(dim=-1).mean()
                l_tot_mb = l_img_mb + beta * l_sem_mb + lambda_repa * l_repa_mb + l_ent_mb
                audit_now = s0 == 0 and (cur_step == warmup_steps or cur_step % 5000 == 0)
                # With REPA routed and semantic input kept, the encoder's loss is exactly the SiT loss, so the SiT backward
                # below leaves the same cotangents in c_in.grad / c_target.grad and the separate pass is not needed.
                one_backward = bool(args.repa_to_encoder) and args.mode not in GRAD_IO_MODES
                cot = audit = None
                if audit_now or not one_backward:
                    cot, audit = encoder_cotangent(args.mode, c_in, c_target, l_img_mb, l_sem_mb, l_repa_mb, beta, lambda_repa, audit_now, repa_to_encoder=bool(args.repa_to_encoder))
                if audit_now:
                    # True parameter-space gradients (not just semantic-input cotangents).
                    def enc_grad(loss, leaf):
                        gg = torch.autograd.grad(loss, leaf, retain_graph=True)[0]
                        vv = torch.autograd.grad(endpoint, dino_trainable, gg, retain_graph=True, allow_unused=True)
                        return torch.cat([(v if v is not None else torch.zeros_like(p)).detach().float().flatten() for v,p in zip(vv,dino_trainable)])
                    gi = enc_grad(l_img_mb, c_in)
                    gs = enc_grad(l_sem_mb, c_in)
                    gt = enc_grad(l_sem_mb, c_target)
                    gr_p = enc_grad(l_repa_mb, c_in)
                    for name,g in (("img",gi),("sem_input",gs),("sem_target",gt),("sem_full",gs+gt),("repa_unweighted",gr_p),("repa_weighted",lambda_repa*gr_p)):
                        audit[f"parameter_grad_norm/{name}"] = float(g.norm())
                        audit[f"parameter_grad_cos_img/{name}"] = float(F.cosine_similarity(gi, g, dim=0))
                    audit["parameter_grad_cos_repa/sem_full"] = float(F.cosine_similarity(gr_p, gs + gt, dim=0))
                    audit["parameter_grad_cos_repa/sem_input"] = float(F.cosine_similarity(gr_p, gs, dim=0))
                    audit["parameter_grad_cos_repa/sem_target"] = float(F.cosine_similarity(gr_p, gt, dim=0))
                    audit["parameter_grad_cos/sem_input_vs_sem_target"] = float(F.cosine_similarity(gs, gt, dim=0))
                    audit["parameter_sem_cancellation_ratio"] = float((gs + gt).norm() / (gs.norm() + gt.norm()).clamp_min(1e-30))
                    off = 0
                    parts: dict[str, dict[str, float]] = {}
                    for pn_, p_ in ((n_, q_) for n_, q_ in vreg_tail.named_parameters() if q_.requires_grad):
                        grp = f"block{split_idx + int(pn_.split('.')[1])}" if pn_.startswith("blocks.") else pn_.split(".")[0]
                        sl_ = slice(off, off + p_.numel())
                        off += p_.numel()
                        for r_, g_ in (("img", gi), ("sem_in", beta * gs), ("sem_tgt", beta * gt), ("repa", lambda_repa * gr_p)):
                            d_ = parts.setdefault(grp, {})
                            d_[r_] = d_.get(r_, 0.0) + float(g_[sl_].square().sum())
                    audit["per_module_weighted_grad_norm"] = {g_: {r_: v_ ** 0.5 for r_, v_ in d_.items()} for g_, d_ in parts.items()}
                    del gi,gs,gt,gr_p
                    audit.update(step=cur_step, mode=args.mode, variational=is_variational)
                    if is_variational:
                        eg = torch.autograd.grad(l_ent_mb, dino_trainable, retain_graph=True, allow_unused=True)
                        eg_norms = [v.float().norm() for v in eg if v is not None]
                        audit["entropy_grad_norm"] = float(torch.linalg.vector_norm(torch.stack(eg_norms))) if eg_norms else 0.0
                    if IS_MAIN:
                        with open(run_dir / "gradient_audit.jsonl", "a") as f:
                            f.write(json.dumps({**audit, "rank": RANK, "world_size": WORLD, "note_rank0_shard": WORLD > 1}, allow_nan=False)+"\n")
                    wb_log(wb_run, {f"gradient/{k}":v for k,v in audit.items() if isinstance(v,(int,float))}, cur_step)
                if args.smoke_mode and smoke_routing_audit is None:
                    assert audit is not None, "Expected audit=True at warmup_steps in smoke mode"
                    assert audit["image_input_norm"] > 0.0, "Image FM -> encoder cotangent is ZERO!"
                    assert audit["repa_to_encoder"] is bool(args.repa_to_encoder)
                    repa_sit_g = torch.autograd.grad(l_repa_mb, sit_trainable, retain_graph=True, allow_unused=True)
                    repa_sit_norm = float(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in repa_sit_g if g is not None])))
                    assert repa_sit_norm > 0.0, "REPA -> SiT gradient is ZERO!"
                    if args.mode in ("coreg", "vreg_full"):
                        assert audit["semantic_input_enabled"] and audit["semantic_target_enabled"]
                        assert audit["parameter_grad_norm/sem_input"] > 0.0 and audit["parameter_grad_norm/sem_target"] > 0.0
                    elif args.mode == "vreg_sg":
                        assert audit["semantic_input_enabled"] and (not audit["semantic_target_enabled"])
                        assert audit["parameter_grad_norm/sem_input"] > 0.0
                    elif args.mode == "vreg_io":
                        assert (not audit["semantic_input_enabled"]) and (not audit["semantic_target_enabled"])
                    opt_ptrs = {id(p) for g in opt.param_groups for p in g["params"]}
                    assert vreg_tail is not None
                    if not is_variational:
                        assert all((not p.requires_grad) and (id(p) not in opt_ptrs) for p in vreg_tail.log_sigma_head.parameters())
                        assert float(l_ent_mb.item()) == 0.0
                    else:
                        assert all(p.requires_grad and (id(p) in opt_ptrs) for p in vreg_tail.log_sigma_head.parameters())
                        assert audit["entropy_grad_norm"] > 0.0, "Entropy gradient to posterior head is ZERO!"
                    assert all(not p.requires_grad for p in repa_tail.parameters())
                    assert all(not p.requires_grad for p in dino_early.parameters())
                    smoke_routing_audit = {
                        "mode": args.mode,
                        "scope": "full_dino_12" if args.full_dino else f"last_{args.num_unfrozen}",
                        "repa_to_sit_grad_norm": round(repa_sit_norm, 6),
                        "repa_to_encoder": bool(args.repa_to_encoder),
                        "repa_teacher_trainable_params": sum(1 for p in repa_tail.parameters() if p.requires_grad),
                        "dino_early_trainable_params": sum(1 for p in dino_early.parameters() if p.requires_grad),
                        "log_sigma_head_in_opt": any(id(p) in opt_ptrs for p in vreg_tail.log_sigma_head.parameters()),
                        **{k: v for k, v in audit.items() if isinstance(v, (int, float, bool, str))},
                    }
                    log(f"[P2.2 SMOKE GRAD AUDIT] {json.dumps(smoke_routing_audit)}")
                # SiT backward sees full loss; encoder sees only selected cotangent.
                ((l_img_mb + beta * l_sem_mb + lambda_repa * l_repa_mb) * inv_ga).backward()
                if one_backward:
                    cot_ga = c_in.grad + c_target.grad if args.mode in GRAD_FULL_MODES else c_in.grad
                else:
                    cot_ga = cot.detach() * inv_ga
                if is_variational:
                    torch.autograd.backward((endpoint, l_ent_mb), (cot_ga, torch.ones_like(l_ent_mb) * inv_ga))
                else:
                    endpoint.backward(cot_ga)
            elif is_imgonly_routing and coevolve:
                # Smoke-mode mandatory 5-assertion gradient routing (+ SC RMS parity) proof (runs ONCE on first coevolve microbatch!)
                if args.smoke_mode and smoke_routing_audit is None:
                    xi_test = torch.randn((micro_bs, 768), device=dev, dtype=torch.float32)
                    def _snap(plist):
                        return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in plist]
                    def _norm(glist):
                        return float(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in glist])).item())
                    def _maxdiff(g1, g2):
                        return float(max((a - b).abs().max().item() for a, b in zip(g1, g2)))

                    # (A0) Direct Semantic-FM-only pass (beta=100, include_img=False, include_repa=False, include_ent=False):
                    opt.zero_grad(set_to_none=True)
                    routed_microbatch_backward(zt_mb, t_mb, t_cls, y_mb, vz_tgt, eps_c_mb, h7, h_cls_f, h_patch_f, xi_test, beta_eff=100.0, scale_w=1.0, include_img=False, include_repa=False, include_ent=False)
                    sem_only_enc_all_none = all(p.grad is None for p in dino_trainable)
                    sem_only_enc_norm = _norm(_snap(dino_trainable))
                    sem_only_sit_norm = _norm(_snap(sit_trainable))

                    # (A0b) Direct REPA-only pass (beta=0, include_img=False, include_repa=True, include_ent=False):
                    opt.zero_grad(set_to_none=True)
                    routed_microbatch_backward(zt_mb, t_mb, t_cls, y_mb, vz_tgt, eps_c_mb, h7, h_cls_f, h_patch_f, xi_test, beta_eff=0.0, scale_w=1.0, include_img=False, include_repa=True, include_ent=False)
                    repa_only_enc_all_none = all(p.grad is None for p in dino_trainable)
                    repa_only_enc_norm = _norm(_snap(dino_trainable))
                    repa_only_sit_norm = _norm(_snap(sit_trainable))

                    # (A1) Differential full-pass test: beta=0 vs beta=100 on IDENTICAL inputs, xi, AND CUDA RNG!
                    rng_smoke = torch.cuda.get_rng_state(dev)
                    opt.zero_grad(set_to_none=True)
                    routed_microbatch_backward(zt_mb, t_mb, t_cls, y_mb, vz_tgt, eps_c_mb, h7, h_cls_f, h_patch_f, xi_test, beta_eff=0.0, scale_w=1.0, include_img=True, include_repa=True, include_ent=is_variational)
                    g_enc_b0, g_sit_b0 = _snap(dino_trainable), _snap(sit_trainable)

                    torch.cuda.set_rng_state(rng_smoke, dev)
                    opt.zero_grad(set_to_none=True)
                    routed_microbatch_backward(zt_mb, t_mb, t_cls, y_mb, vz_tgt, eps_c_mb, h7, h_cls_f, h_patch_f, xi_test, beta_eff=100.0, scale_w=1.0, include_img=True, include_repa=True, include_ent=is_variational)
                    g_enc_b100, g_sit_b100 = _snap(dino_trainable), _snap(sit_trainable)

                    # (B) Image FM ONLY (beta=0, include_repa=False, include_ent=False) -> proves Image FM -> encoder > 0!
                    opt.zero_grad(set_to_none=True)
                    _, _, _, _, mu_b_test, _, _, rms_raw_b, rms_norm_b, rms_ref_b, _ = routed_microbatch_backward(zt_mb, t_mb, t_cls, y_mb, vz_tgt, eps_c_mb, h7, h_cls_f, h_patch_f, xi_test, beta_eff=0.0, scale_w=1.0, include_img=True, include_repa=False, include_ent=False)
                    g_enc_imgonly = _snap(dino_trainable)

                    # (C) Entropy ONLY (beta=0, include_img=False, include_repa=False, include_ent=True) -> proves V-REG entropy -> log_sigma_head > 0!
                    ent_post_norm = 0.0
                    if is_variational:
                        opt.zero_grad(set_to_none=True)
                        routed_microbatch_backward(zt_mb, t_mb, t_cls, y_mb, vz_tgt, eps_c_mb, h7, h_cls_f, h_patch_f, xi_test, beta_eff=0.0, scale_w=1.0, include_img=False, include_repa=False, include_ent=True)
                        assert vreg_tail is not None
                        ent_post_norm = _norm(_snap(list(vreg_tail.log_sigma_head.parameters())))

                    sem_to_enc_maxdiff = _maxdiff(g_enc_b0, g_enc_b100)
                    sem_to_sit_diffnorm = _norm([a - b for a, b in zip(g_sit_b100, g_sit_b0)])
                    img_to_enc_norm = _norm(g_enc_imgonly)
                    sc_rms_diff = float((mu_b_test.detach().pow(2).mean(dim=-1).sqrt() - h_cls_f.pow(2).mean(dim=-1).sqrt()).abs().max().item())

                    smoke_routing_audit = {
                        "mode": args.mode,
                        "two_pass_fallback": use_two_pass_routing,
                        "sem_fm_only_encoder_all_none": sem_only_enc_all_none,
                        "sem_fm_only_to_encoder_grad_norm": sem_only_enc_norm,
                        "sem_fm_only_to_sit_grad_norm": round(sem_only_sit_norm, 6),
                        "repa_only_encoder_all_none": repa_only_enc_all_none,
                        "repa_only_to_encoder_grad_norm": repa_only_enc_norm,
                        "repa_only_to_sit_grad_norm": round(repa_only_sit_norm, 6),
                        "sem_fm_to_encoder_max_abs_diff_beta0_vs_100": sem_to_enc_maxdiff,
                        "sem_fm_to_sit_diff_norm_beta0_vs_100": round(sem_to_sit_diffnorm, 6),
                        "img_fm_to_encoder_grad_norm": round(img_to_enc_norm, 6),
                        "vreg_entropy_to_posterior_grad_norm": round(ent_post_norm, 6) if is_variational else None,
                        "sc_norm_rms_matches_ref_max_diff": round(sc_rms_diff, 7) if is_scale_constrained else None,
                        "sc_rfrozen_requires_grad": bool(h_cls_f.requires_grad),
                    }
                    log(f"[GRAD ROUTING AUDIT] {json.dumps(smoke_routing_audit)}")
                    assert sem_only_enc_all_none and sem_only_enc_norm == 0.0, f"LEAK! Semantic FM touched encoder: norm={sem_only_enc_norm}"
                    assert repa_only_enc_all_none and repa_only_enc_norm == 0.0, f"LEAK! REPA touched encoder: norm={repa_only_enc_norm}"
                    assert repa_only_sit_norm > 0.0, "REPA -> SiT gradient is ZERO!"
                    assert sem_to_enc_maxdiff < 1e-4, f"LEAK! Differential beta=0 vs 100 encoder diff={sem_to_enc_maxdiff}"
                    assert sem_only_sit_norm > 0.0 and sem_to_sit_diffnorm > 0.0, "Semantic FM -> SiT gradient is ZERO!"
                    assert img_to_enc_norm > 0.0, "Image FM -> encoder gradient is ZERO!"
                    if is_variational:
                        assert ent_post_norm > 0.0, "V-REG entropy -> posterior encoder gradient is ZERO!"
                    if is_scale_constrained:
                        assert not h_cls_f.requires_grad, "Frozen reference r_frozen must be detached!"
                        assert sc_rms_diff < 1e-4, f"SC RMS constraint violated: max_diff={sc_rms_diff}"
                    opt.zero_grad(set_to_none=True)

                l_img_mb, l_sem_mb, l_repa_mb, l_ent_mb, mu_f, sig_f, dmu, rms_raw_mb, rms_norm_mb, rms_ref_mb, cos_froz_mb = routed_microbatch_backward(
                    zt_mb, t_mb, t_cls, y_mb, vz_tgt, eps_c_mb, h7, h_cls_f, h_patch_f,
                    xi_mb=None, beta_eff=beta, scale_w=inv_ga, include_img=True, include_repa=True, include_ent=is_variational,
                )
                l_tot_mb = l_img_mb + beta * l_sem_mb + lambda_repa * l_repa_mb + l_ent_mb
            else:
                if args.mode == "vreg" and coevolve:
                    assert fwd_vreg_tail is not None
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        mu_c, log_sig, dmu = fwd_vreg_tail(h7.detach())
                    mu_f = mu_c.float()
                    log_sig_f = log_sig.float()
                    sig_f = log_sig_f.exp()
                    c_mb = mu_f + sig_f * torch.randn_like(mu_f)
                    l_ent_mb = -tau * log_sig_f.mean()
                elif args.mode == "coreg" and coevolve:
                    assert fwd_vreg_tail is not None
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        mu_c, _, dmu = fwd_vreg_tail(h7.detach())
                    mu_f = mu_c.float()
                    c_mb = mu_f
                    sig_f = None
                    l_ent_mb = torch.zeros((), device=dev)
                elif fixed_noise_active:
                    mu_f = h_cls_f
                    sig_val = float(args.sigma_fixed)
                    sig_f = torch.full_like(mu_f, sig_val)
                    c_mb = mu_f + sig_val * torch.randn_like(mu_f)
                    dmu = None
                    l_ent_mb = torch.zeros((), device=dev)
                else:
                    mu_f = h_cls_f
                    c_mb = mu_f
                    sig_f = None
                    dmu = None
                    l_ent_mb = torch.zeros((), device=dev)

                rms_raw_mb = mu_f.detach().pow(2).mean(dim=-1).sqrt().mean()
                rms_norm_mb = rms_raw_mb
                rms_ref_mb = h_cls_f.pow(2).mean(dim=-1).sqrt().mean()
                cos_froz_mb = F.cosine_similarity(mu_f.detach(), h_cls_f, dim=-1).mean()
                ct_mb = (1.0 - t_cls) * c_mb + t_cls * eps_c_mb
                vc_tgt = eps_c_mb - c_mb

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vz_pred, vc_pred, h_proj = fwd_sit(zt_mb, t_mb, y_mb, cls_token=ct_mb, return_proj=True)
                assert h_proj is not None

                l_img_mb = F.mse_loss(vz_pred.float(), vz_tgt, reduction="mean")
                l_sem_mb = F.mse_loss(vc_pred.float(), vc_tgt, reduction="mean")
                l_repa_mb = -(
                    F.normalize(h_proj.float(), dim=-1) * F.normalize(h_patch_f, dim=-1)
                ).sum(dim=-1).mean()
                l_tot_mb = l_img_mb + beta * l_sem_mb + lambda_repa * l_repa_mb + l_ent_mb

                (l_tot_mb * inv_ga).backward()

            with torch.no_grad():
                acc["img"].add_(l_img_mb.detach(), alpha=inv_ga)
                acc["sem"].add_(l_sem_mb.detach(), alpha=inv_ga)
                acc["repa"].add_(l_repa_mb.detach(), alpha=inv_ga)
                acc["ent"].add_(l_ent_mb.detach(), alpha=inv_ga)
                acc["tot"].add_(l_tot_mb.detach(), alpha=inv_ga)
                acc["mu_std"].add_(mu_f.detach().std(), alpha=inv_ga)
                acc["raw_rms"].add_(rms_raw_mb.detach(), alpha=inv_ga)
                acc["norm_rms"].add_(rms_norm_mb.detach(), alpha=inv_ga)
                acc["ref_rms"].add_(rms_ref_mb.detach(), alpha=inv_ga)
                acc["cos_frozen"].add_(cos_froz_mb.detach(), alpha=inv_ga)
                if sig_f is not None:
                    acc["sig_mean"].add_(sig_f.detach().mean(), alpha=inv_ga)
                    acc["sig_min"].add_(sig_f.detach().min(), alpha=inv_ga)
                    acc["sig_max"].add_(sig_f.detach().max(), alpha=inv_ga)
                    acc["sig_ch_std"].add_(sig_f.detach().mean(dim=0).std(), alpha=inv_ga)
                if dmu is not None:
                    acc["dmu_rms"].add_(dmu.detach().float().pow(2).mean().sqrt(), alpha=inv_ga)

        if WORLD > 1:
            allreduce_mean_grads_(sit_trainable + dino_trainable, WORLD)
        # Fused GPU-only grad norms (ZERO per-step .item() CPU-GPU sync!)
        sit_active = [p for p in sit_trainable if p.grad is not None]
        dino_active = [p for p in dino_trainable if p.grad is not None]
        gn_sit_t = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad.detach() for p in sit_active])))
        if dino_active:
            gn_dino_t = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad.detach() for p in dino_active])))
        else:
            gn_dino_t = torch.zeros((), device=dev, dtype=torch.float32)

        if coevolve and args.smoke_mode:
            assert len(dino_active) > 0 and float(gn_dino_t.item()) > 0.0, f"{args.mode} gradient missing in DINO tail!"
            assert vreg_tail is not None
            assert vreg_tail.mu_delta.weight.grad is not None and float(vreg_tail.mu_delta.weight.grad.abs().sum().item()) > 0.0
            assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in vreg_tail.blocks[0].parameters()), "First unfrozen DINO block received ZERO gradient!"
            assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in vreg_tail.blocks[-1].parameters()), "Last unfrozen DINO block received ZERO gradient!"
            if pool_full is not None:
                assert float(vreg_tail.attn_pool.latent.grad.abs().sum().item()) > 0.0 and float(vreg_tail.attn_pool.kv.weight.grad.abs().sum().item()) > 0.0, "MAP head received ZERO gradient!"
            if args.full_dino:
                assert hasattr(vreg_tail, "stem") and any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in vreg_tail.stem.parameters()), "FullDINO stem received ZERO gradient!"
            if is_variational:
                assert vreg_tail.log_sigma_head.bias.grad is not None and float(vreg_tail.log_sigma_head.bias.grad.abs().sum().item()) > 0.0
            else:
                assert all(p.grad is None for p in vreg_tail.log_sigma_head.parameters()), "Deterministic arm received gradient in log_sigma_head!"
            smoke_dino_grad_seen = True

        try:
            torch.nn.utils.clip_grad_norm_(sit_active + dino_active, 1.0, foreach=True, error_if_nonfinite=True)
        except RuntimeError as nf_err:
            fail_rec = {
                "event": "nonfinite_gradient_abort",
                "step": cur_step,
                "mode": args.mode,
                "run_name": args.run_name,
                "error": str(nf_err),
                "gn_sit": float(gn_sit_t.item()) if torch.isfinite(gn_sit_t) else "nonfinite",
                "gn_dino": float(gn_dino_t.item()) if torch.isfinite(gn_dino_t) else "nonfinite",
                "last_finite_latest_exists": (ckpt_dir / "latest.pt").is_file(),
                "saved_numbered_ckpts": sorted(p.name for p in ckpt_dir.glob("[0-9]*.pt")),
                "elapsed_sec": round(time.time() - t_start, 2),
            }
            fail_p = run_dir / "nonfinite_failure.json"
            fail_p.write_text(json.dumps(fail_rec, indent=2))
            log(f"[NONFINITE ABORT] {json.dumps(fail_rec)} — preserving last finite checkpoint (no silent repair).")
            hf_push(fail_p, "nonfinite_failure.json", f"[{args.run_name}] nonfinite abort at {cur_step}")
            hf_push(csv_p, "train_log.csv", f"[{args.run_name}] train_log before nonfinite at {cur_step}")
            if diag_p.is_file():
                hf_push(diag_p, "diag.jsonl", f"[{args.run_name}] diag before nonfinite at {cur_step}")
            if (run_dir / "gradient_audit.jsonl").is_file():
                hf_push(run_dir / "gradient_audit.jsonl", "gradient_audit.jsonl", f"[{args.run_name}] gradient audit before nonfinite at {cur_step}")
            wb_log(wb_run, {"failure/nonfinite_step": cur_step}, cur_step)
            if wb_run is not None:
                wb_run.finish(exit_code=1)
            raise
        opt.step()
        update_ema()
        cur_step += 1
        if args.bench_steps > 0:
            torch.cuda.synchronize(dev)
            _bt.append(time.perf_counter())
            if cur_step - bench_start == int(args.bench_warmup):
                torch.cuda.reset_peak_memory_stats(dev)
                _util_on.set()
            continue

        with torch.no_grad():
            acc["gn_sit"].add_(torch.where(torch.isfinite(gn_sit_t), gn_sit_t.float(), torch.zeros_like(gn_sit_t, dtype=torch.float32)))
            acc["gn_dino"].add_(torch.where(torch.isfinite(gn_dino_t), gn_dino_t.float(), torch.zeros_like(gn_dino_t, dtype=torch.float32)))
        n_acc += 1

        is_diag = (cur_step % diag_every == 0) or (cur_step == stop_step) or ((is_trainable_dino or args.mode == "reg_fixed_noise") and cur_step == warmup_steps + 1000)
        is_fid = cur_step in fid_steps
        is_fixed_ckpt = cur_step in fixed_ckpt_steps
        is_save_5k = (not args.smoke_mode) and (args.save_every > 0) and (cur_step % args.save_every == 0) and (cur_step < stop_step)
        is_local_ckpt = (not args.smoke_mode) and (local_ckpt_every > 0) and (cur_step % local_ckpt_every == 0) and (cur_step < stop_step)
        is_end = cur_step == stop_step

        if cur_step % log_every == 0 or is_diag or is_fid or is_save_5k or is_local_ckpt or is_end:
            dt = time.time() - t_win
            if WORLD > 1:  # logged statistics are global-batch means (min/max are rank-averaged)
                import torch.distributed as dist
                for k in acc_keys:
                    dist.all_reduce(acc[k], op=dist.ReduceOp.AVG)
            av = {k: float((acc[k] / max(n_acc, 1)).item()) for k in acc_keys}
            if (not math.isfinite(av["img"])) or (not math.isfinite(av["tot"])):
                raise RuntimeError(f"NaN/Inf detected at step={cur_step}: {av}")
            sps = n_acc / max(dt, 1e-6)
            elap = time.time() - t_start
            vram_gb = torch.cuda.max_memory_allocated(dev) / 1e9
            row = {
                "step": cur_step,
                "coevolve": int(coevolve),
                "loss_img": round(av["img"], 5),
                "loss_sem": round(av["sem"], 5),
                "loss_repa": round(av["repa"], 5),
                "loss_ent": round(av["ent"], 6),
                "loss_total": round(av["tot"], 5),
                "grad_norm_sit": round(av["gn_sit"], 4),
                "grad_norm_dino": round(av["gn_dino"], 4),
                "sigma_mean": round(av["sig_mean"], 5),
                "sigma_min": round(av["sig_min"], 5),
                "sigma_max": round(av["sig_max"], 5),
                "sigma_std_channels": round(av["sig_ch_std"], 5),
                "mu_std": round(av["mu_std"], 4),
                "delta_mu_rms": round(av["dmu_rms"], 5),
                "raw_rms": round(av["raw_rms"], 5),
                "norm_rms": round(av["norm_rms"], 5),
                "ref_rms": round(av["ref_rms"], 5),
                "cos_frozen": round(av["cos_frozen"], 5),
                "steps_per_sec": round(sps, 3),
                "elapsed_sec": round(elap, 1),
                "peak_vram_gb": round(vram_gb, 2),
                "gpu_hours": round(elap / 3600.0, 4),
            }
            if IS_MAIN:
                with open(csv_p, "a", newline="") as f:
                    csv.writer(f).writerow([row[k] for k in fields])

            wb_log(wb_run, {f"train/{k}": row[k] for k in fields if k != "step"}, cur_step)

            if args.smoke_mode or cur_step <= 500 or is_diag or cur_step % 500 == 0 or is_fid or is_end or (cur_step == warmup_steps + 100):
                extra = (
                    f" sig={row['sigma_mean']:.4f} rms(raw/norm/ref)={row['raw_rms']:.3f}/{row['norm_rms']:.3f}/{row['ref_rms']:.3f} "
                    f"cosF={row['cos_frozen']:.4f} dmu={row['delta_mu_rms']:.4f} gn_d={row['grad_norm_dino']:.3f}"
                    if (coevolve or fixed_noise_active)
                    else ""
                )
                log(
                    f"[{args.run_name}] st={cur_step} img={row['loss_img']:.4f} sem={row['loss_sem']:.4f} "
                    f"repa={row['loss_repa']:.4f} ent={row['loss_ent']:.5f} tot={row['loss_total']:.4f} "
                    f"gn_s={row['grad_norm_sit']:.3f} mu_std={row['mu_std']:.3f}{extra} "
                    f"{sps:.2f}it/s peak={vram_gb:.1f}GB elap={elap/60:.1f}m"
                )

            # Mandatory V-REG stability gate at warmup + 1K (warn-only for vreg_imgonly so 50K completes unless NaN/Inf!)
            if (not args.smoke_mode) and is_variational and cur_step == warmup_steps + 1000:
                log(
                    f"[V-REG GATE @ {cur_step}] sigma_mean={row['sigma_mean']:.4f} "
                    f"sigma_min={row['sigma_min']:.4f} sigma_max={row['sigma_max']:.4f} "
                    f"sigma_std_ch={row['sigma_std_channels']:.4f} mu_std={row['mu_std']:.4f}"
                )
                if args.mode in ("vreg_imgonly", "vreg_sg", "vreg_io", "vreg_full"):
                    if not (0.01 < row["sigma_mean"] < 0.85):
                        log(f"[V-REG GATE WARNING @ {cur_step}] {args.mode} sigma_mean={row['sigma_mean']:.4f} outside (0.01, 0.85) — continuing to {stop_step} as requested (NaN/Inf guard active)!")
                else:
                    assert 0.01 < row["sigma_mean"] < 0.85, f"V-REG sigma collapsed/exploded at {cur_step}: {row}"

            for k in acc_keys:
                acc[k].zero_()
            n_acc = 0
            t_win = time.time()

        if is_diag:
            if IS_MAIN:
                with torch.random.fork_rng(devices=[dev]):
                    run_diag(cur_step, coevolve)
            dist_barrier()

        if trace_due(cur_step):
            if IS_MAIN:
                with torch.random.fork_rng(devices=[dev]):
                    run_trace(cur_step, coevolve)
            dist_barrier()
            t_win = time.time()

        if is_fixed_ckpt and not is_end:
            save_ckpt(cur_step, push_name=f"{cur_step:07d}.pt")
            save_ckpt(cur_step, push_name=None)
            hf_push(ckpt_dir / f"{cur_step:07d}.pt", "checkpoints/latest.pt", f"[{args.run_name}] latest at {cur_step}")
            hf_push(csv_p, "train_log.csv", f"[{args.run_name}] train_log at {cur_step}")
            if diag_p.is_file():
                hf_push(diag_p, "diag.jsonl", f"[{args.run_name}] diag at {cur_step}")
            if (run_dir / "gradient_audit.jsonl").is_file():
                hf_push(run_dir / "gradient_audit.jsonl", "gradient_audit.jsonl", f"[{args.run_name}] gradient audit at {cur_step}")
        elif is_save_5k:
            save_ckpt(cur_step, push_name=None)
            hf_push(ckpt_dir / "latest.pt", "checkpoints/latest.pt", f"[{args.run_name}] latest at {cur_step}")
            hf_push(csv_p, "train_log.csv", f"[{args.run_name}] train_log at {cur_step}")
            if diag_p.is_file():
                hf_push(diag_p, "diag.jsonl", f"[{args.run_name}] diag at {cur_step}")
        elif is_local_ckpt:
            save_ckpt(cur_step, push_name=None)
            if IS_MAIN:
                shutil.copy2(ckpt_dir / "latest.pt", ckpt_dir / f"{cur_step:07d}.pt")
            log(f"[local ckpt] Saved {ckpt_dir / f'{cur_step:07d}.pt'} (with full optimizer & RNG states)")

        if is_diag or is_fixed_ckpt or is_save_5k:
            t_win = time.time()  # steps_per_sec measures training only, not diagnostics or uploads

        if is_fid and not is_end:
            fid_res = run_sampling_and_fid(ema_model, cur_step, nfe_list=(250, 15), num_samples=10_000, run_adm=True)
            eval_p = run_dir / f"eval_{cur_step // 1000}k.json"
            ev_payload = {"step": cur_step, "run_name": args.run_name, "mode": args.mode, "fid": fid_res}
            eval_p.write_text(json.dumps(ev_payload, indent=2))
            eval_history[f"{cur_step // 1000}k"] = ev_payload
            hf_push(eval_p, eval_p.name, f"[{args.run_name}] FID-10K eval at {cur_step // 1000}k")
            wb_ev = {}
            for tag, m in fid_res.items():
                for mk in ("fid", "sfid", "is", "precision", "recall", "cls_gen_std"):
                    wb_ev[f"eval/{tag}_{mk}"] = m[mk]
                if wb_mod is not None and Path(m["grid_path"]).is_file():
                    wb_ev[f"eval/grid_{tag}"] = wb_mod.Image(m["grid_path"])
            wb_log(wb_run, wb_ev, cur_step)
            raw_model.train()

    # 9. Final Smoke Assertions or Final Checkpoint & Eval
    if args.bench_steps > 0:
        _util_stop.set()
        dts = np.diff(np.asarray(_bt))[int(args.bench_warmup):]
        res_b = {
            "grad_accum": ga, "micro_bs": micro_bs, "global_bs": 256, "compile": not args.no_compile, "bf16": True,
            "fused_adamw": True, "fused_attn": True, "num_workers": int(args.num_workers),
            "gpu": torch.cuda.get_device_name(0), "start_step": bench_start, "warmup_steps_excluded": int(args.bench_warmup),
            "timed_steps": int(len(dts)), "steps_per_s": float(1.0 / dts.mean()), "images_per_s": float(256.0 / dts.mean()),
            "median_step_s": float(np.median(dts)), "p95_step_s": float(np.percentile(dts, 95)), "mean_step_s": float(dts.mean()),
            "gpu_util_mean": float(np.mean(_util)) if _util else None, "gpu_util_median": float(np.median(_util)) if _util else None,
            "peak_alloc_gb": torch.cuda.max_memory_allocated(dev) / 1e9, "peak_reserved_gb": torch.cuda.max_memory_reserved(dev) / 1e9,
            "hours_for_300k_steps": float(300_000 * dts.mean() / 3600.0),
            "dataloader_wait_median_s": float(np.median(_dw[int(args.bench_warmup):])) if len(_dw) > int(args.bench_warmup) else None,
            "dataloader_wait_frac": float(np.sum(_dw[int(args.bench_warmup):]) / dts.sum()) if len(_dw) > int(args.bench_warmup) else None,
            "note": "Benchmark steps are discarded: no checkpoint written; training restarts from the original 100K state.",
        }
        res_b["world_size"] = WORLD; res_b["local_bs"] = local_bs
        if args.bench_out and IS_MAIN:
            Path(args.bench_out).write_text(json.dumps(res_b, indent=2))
        log(f"[bench RESULT] {json.dumps(res_b)}")
        return res_b
    total_train_sec = round(time.time() - t_start, 2)
    repa_tail_checksum_after = sum(float(p.detach().float().abs().sum().item()) for p in repa_tail.parameters())
    assert abs(repa_tail_checksum_after - repa_tail_checksum) < 1e-4, (
        f"Frozen repa_tail drifted! before={repa_tail_checksum} after={repa_tail_checksum_after}"
    )
    if repa_teacher is not None:
        t_after = sum(float(p.detach().float().abs().sum().item()) for p in repa_teacher.parameters())
        assert abs(t_after - teacher_checksum) < 1e-4, "Frozen REPA teacher drifted!"
    dino_early_checksum_after = sum(float(p.detach().float().abs().sum().item()) for p in dino_early.parameters())
    assert abs(dino_early_checksum_after - dino_early_checksum) < 1e-4, (
        f"Frozen dino_early drifted! before={dino_early_checksum} after={dino_early_checksum_after}"
    )

    if args.smoke_mode:
        if is_trainable_dino:
            assert smoke_dino_grad_seen, f"Smoke test failed: never saw non-zero DINO gradients in {args.mode}!"
        cp_smoke = save_ckpt(cur_step, push_name=f"{cur_step:07d}.pt")
        if not IS_MAIN:
            return {"rank": RANK}
        # Mandatory checkpoint + optimizer + RNG restore verification
        ck_reload = torch.load(str(cp_smoke), map_location="cpu", weights_only=False)
        assert int(ck_reload["steps"]) == cur_step and ck_reload["mode"] == args.mode
        assert all(k in ck_reload and ck_reload[k] is not None for k in ("model", "ema", "opt", "rng_cpu", "rng_cuda", "rng_numpy"))
        nonfinite_ck = 0
        for sd_k in ("model", "ema", "vreg_tail"):
            sd_v = ck_reload.get(sd_k)
            if isinstance(sd_v, dict):
                nonfinite_ck += sum(1 for t in sd_v.values() if torch.is_tensor(t) and not torch.isfinite(t).all())
        assert nonfinite_ck == 0, f"Smoke checkpoint has {nonfinite_ck} non-finite tensors!"
        raw_model.load_state_dict(strip_sd_keys(ck_reload["model"]), strict=True)
        ema_model.load_state_dict(strip_sd_keys(ck_reload["ema"]), strict=True)
        if vreg_tail is not None:
            vreg_tail.load_state_dict(strip_sd_keys(ck_reload["vreg_tail"]), strict=True)
        opt.load_state_dict(ck_reload["opt"])
        del ck_reload
        gc.collect()
        # Measure steady-state steps/s from post-warmup CSV rows (steps > warmup_steps)
        csv_rows = [r for r in csv.DictReader(csv_p.open())] if csv_p.is_file() else []
        post_sps = [float(r["steps_per_sec"]) for r in csv_rows if int(r["step"]) > warmup_steps]
        meas_sps = round(float(np.median(post_sps)) if post_sps else (cur_step / max(total_train_sec, 1e-6)), 3)
        est_100k_hrs = round((100_000.0 / max(meas_sps, 1e-6)) / 3600.0, 2)
        samp_res = run_sampling_and_fid(ema_model, cur_step, nfe_list=(15, 250), num_samples=16, run_adm=False)
        res = {
            "smoke_pass": True,
            "mode": args.mode,
            "scope": "full_dino_12" if args.full_dino else f"last_{args.num_unfrozen}",
            "grad_accum": ga,
            "micro_bs": micro_bs,
            "step": cur_step,
            "repa_tail_unchanged": True,
            "dino_early_unchanged": True,
            "dino_grad_verified": smoke_dino_grad_seen if is_trainable_dino else None,
            "ckpt_restore_verified": True,
            "measured_steps_per_sec_post_warmup": meas_sps,
            "est_100k_train_gpu_hours": est_100k_hrs,
            "gradient_routing_audit": smoke_routing_audit,
            "parity_audit": parity_audit,
            "sampling": samp_res,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 2),
            "elapsed_sec": total_train_sec,
            "disclaimer": "Smoke tests verify routing, scope, teacher immutability, and checkpoint restore; they do NOT establish long-term 100K stability.",
        }
        (run_dir / "smoke_summary.json").write_text(json.dumps(res, indent=2))
        log(f"[SMOKE PASS {args.mode}] sps={meas_sps} est_100k={est_100k_hrs}h vram={res['peak_vram_gb']}GB ckpt_restore=OK")
        return res

    # Push final checkpoint BEFORE freeing training objects & optional final FID-10K
    save_ckpt(cur_step, push_name=f"{cur_step:07d}.pt")
    save_ckpt(cur_step, push_name=None)
    if not IS_MAIN:
        return {"rank": RANK}
    hf_push(ckpt_dir / "latest.pt", "checkpoints/latest.pt", f"[{args.run_name}] final latest at {cur_step}")

    del fwd_sit, fwd_dino_early, fwd_repa_tail, fwd_vreg_tail, raw_model, opt
    gc.collect()
    torch.cuda.empty_cache()

    fid_final = (
        run_sampling_and_fid(ema_model, cur_step, nfe_list=(250, 15), num_samples=10_000, run_adm=True)
        if cur_step in fid_steps
        else None
    )
    final_payload = {
        "step": cur_step,
        "run_name": args.run_name,
        "mode": args.mode,
        "cfg": vars(args),
        "tau": tau if is_variational else 0.0,
        "parity_audit": parity_audit,
        "fid": fid_final,
        "eval_history": eval_history,
        "train_elapsed_sec": total_train_sec,
        "train_gpu_hours": round(total_train_sec / 3600.0, 4),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 2),
    }
    eval_end_p = run_dir / f"eval_{cur_step // 1000}k.json"
    eval_end_p.write_text(json.dumps(final_payload, indent=2))
    hf_push(eval_end_p, eval_end_p.name, f"[{args.run_name}] final eval at {cur_step // 1000}k")
    hf_push(csv_p, "train_log.csv", f"[{args.run_name}] final train_log")
    if (run_dir / "gradient_audit.jsonl").is_file():
        hf_push(run_dir / "gradient_audit.jsonl", "gradient_audit.jsonl", f"[{args.run_name}] gradient audit")
    if diag_p.is_file():
        hf_push(diag_p, "diag.jsonl", f"[{args.run_name}] final diag")
    if (run_dir / "parity_audit.json").is_file():
        hf_push(run_dir / "parity_audit.json", "parity_audit.json", f"[{args.run_name}] parity audit")

    wb_ev = {
        "final/train_gpu_hours": final_payload["train_gpu_hours"],
        "final/peak_vram_gb": final_payload["peak_vram_gb"],
    }
    if fid_final is not None:
        for tag, m in fid_final.items():
            for mk in ("fid", "sfid", "is", "precision", "recall", "cls_gen_std"):
                wb_ev[f"eval/{tag}_{mk}"] = m[mk]
            if wb_mod is not None and Path(m["grid_path"]).is_file():
                wb_ev[f"eval/grid_{tag}"] = wb_mod.Image(m["grid_path"])
    wb_log(wb_run, wb_ev, cur_step)
    if wb_run is not None:
        wb_run.finish()

    for fu in _hf_futs:
        fu.result()  # re-raises upload/verification failures
    if _hf_pool is not None:
        _hf_pool.shutdown(wait=True)
    log(f"[DONE {args.run_name} @ {cur_step}] train_gpu_hrs={final_payload['train_gpu_hours']:.3f}")
    return final_payload


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", required=True,
        choices=("reg", "vreg", "coreg", "reg_fixed_noise", "coreg_imgonly", "vreg_imgonly", "coreg_sc", "coreg_sc_noise", "coreg_sg", "coreg_io", "vreg_sg", "vreg_io", "vreg_full"),
    )
    ap.add_argument("--sigma-fixed", type=float, default=0.1556)
    ap.add_argument("--rms-eps", type=float, default=1e-6)
    ap.add_argument("--init-from", default="", help="Optional common warmup checkpoint path or HF remote path")
    ap.add_argument("--log-every", type=int, default=0, help="Override CSV log cadence (0=default 100)")
    ap.add_argument("--local-ckpt-every", type=int, default=0, help="Save local numbered checkpoints every N steps")
    ap.add_argument("--run-init-diag", action="store_true", help="Run diag immediately at resumed step before training")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model-size", default="B", choices=tuple(SIT_SIZES), help="P3.2: SiT size (B=SiT-B/2, XL=SiT-XL/2)")
    ap.add_argument("--sem-encoder", default="dinov2", choices=tuple(ENCODERS), help="P3.3: encoder whose global token is co-denoised")
    ap.add_argument("--repa-teacher", default="dinov2", choices=tuple(ENCODERS), help="P3.3: frozen encoder that supplies the REPA patch targets")
    ap.add_argument("--sem-scale", default="match", help="P3.3: fixed constant on the semantic token; 'match' = DINOv2's RMS, 1 = raw token")
    ap.add_argument("--trace-every", type=int, default=1000, help="P3.3: encoder geometry trace (dense up to 30K, then every 5x); 0 = off")
    ap.add_argument("--local-only", action="store_true", help="P3.3: never contact HF or W&B")
    ap.add_argument("--data-dir", default="/workspace/in1k_wds")
    ap.add_argument("--eval-dir", default="/workspace/eval_assets")
    ap.add_argument("--adm-dir", default="/workspace/adm")
    ap.add_argument("--repa-dir", default="/opt/repos/REPA")
    ap.add_argument("--gd-dir", default="/opt/repos/guided-diffusion")
    ap.add_argument("--work-root", default="/workspace/reg_vreg_exp")
    ap.add_argument("--repo", default=OUT_REPO)
    ap.add_argument("--remote-root", default="runs")
    ap.add_argument("--stop-step", type=int, default=50_000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr-sit", type=float, default=1e-4)
    ap.add_argument("--lr-dino", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.03)
    ap.add_argument("--lambda-repa", type=float, default=0.5)
    ap.add_argument("--sigma-0", type=float, default=0.1)
    ap.add_argument("--num-unfrozen", type=int, default=4)
    ap.add_argument("--full-dino", action="store_true", help="All 12 blocks plus trainable independent patch/position/CLS stem; frozen REPA copy")
    ap.add_argument("--repa-to-encoder", action="store_true", help="Route lambda_repa * L_repa gradient through c_in into adaptive DINO (matches historical V-REG v1 anti-collapse bridge)")
    ap.add_argument("--warmup-steps", type=int, default=5_000)
    ap.add_argument("--diag-every", type=int, default=1_000)
    ap.add_argument("--save-every", type=int, default=5_000)
    ap.add_argument("--fid-steps", default="10000,25000,50000")
    ap.add_argument("--fixed-ckpt-steps", default="10000,25000,50000")
    ap.add_argument("--hf-ckpt-steps", default="", help="Numbered checkpoints to push to HF; empty = all, plus latest.pt")
    ap.add_argument("--resume-from-hf", action="store_true", default=True)
    ap.add_argument("--no-resume-from-hf", dest="resume_from_hf", action="store_false")
    ap.add_argument("--wandb-entity", default="icml_repa")
    ap.add_argument("--wandb-project", default="ICML-REPA")
    ap.add_argument("--wandb-group", default="reg-vs-vreg-50k")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke-mode", action="store_true")
    ap.add_argument("--no-hf-push", action="store_true")
    # ---- P3.1 additions (continuation of P2.2 CoREG-Full; no method change) ----
    ap.add_argument("--allow-ga-change", action="store_true", help="P3.1: permit grad_accum != checkpoint cfg (recorded as confound)")
    ap.add_argument("--allow-no-wandb", action="store_true", help="P3.1: permit offline/no W&B for GRAD modes")
    ap.add_argument("--async-hf", action="store_true", help="P3.1: upload numbered checkpoints in a background thread, verified by remote size")
    ap.add_argument("--bench-steps", type=int, default=0, help="P3.1: timed optimizer steps after --bench-warmup; nothing is saved or pushed")
    ap.add_argument("--bench-warmup", type=int, default=60)
    ap.add_argument("--bench-out", default="")
    ap.add_argument("--init-diag-only", action="store_true", help="P3.1 preflight: run diagnostics at the resumed step and exit")
    return ap


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "0")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    try:
        run_experiment(build_argparser().parse_args())
    except BaseException:
        if WORLD == 1:
            raise
        # destroy_process_group() blocks while the other rank waits in a collective, which hides the traceback and stalls
        # the job until the 3 h timeout. Leave at once instead: torchrun then stops the other rank and the launcher restarts.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    if WORLD > 1:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()
