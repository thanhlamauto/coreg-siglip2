#!/usr/bin/env python3
"""DDP trainer for REVO-T2I-B/2 (U1-PF v2, K=1 CLS) and REPA-T2I-B/2 baseline on BLIP3o-9M.

Safety guarantees:
  - torch._dynamo.config.optimize_ddp = False (avoids compile+DDP grad bug on torch 2.7/2.8).
  - Checkpoints are written atomically; nothing is uploaded.
  - dist.destroy_process_group() is called cleanly before process exit.
"""
from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import contextlib
import copy
import csv
import datetime
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP

from blip3o_data import Qwen3TextEncoder, SDVAEEncoder, blip3o_loader, caption_hash, sample_latents
from dino import (
    apply_reference_rms_constraint,
    build_dino_stack,
    matrix_effective_rank,
    mean_energy_frac,
    param_checksum,
    preprocess_u8_to_dino224,
    strip_sd_keys,
)
from t2i_model import (
    PriorGate,
    RevoSiTT2I,
    UnifiedPrior,
    UnifiedWrapper,
    drop_captions,
    ema_decay_at,
    gamma_at,
    grad_ratio,
    lam_prior_at,
    lr_dino_at,
    mix,
    pf_prob_at,
    prior_forcing,
    rms,
    sample_cls,
    sample_img,
    val_img,
    val_prior,
)

torch._dynamo.config.optimize_ddp = False


def _cpu(o):
    if torch.is_tensor(o):
        return o.detach().to("cpu", copy=True)
    if isinstance(o, dict):
        return {k: _cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_cpu(v) for v in o)
    return o


@contextlib.contextmanager
def eager(mods):
    """Run modules compiled with nn.Module.compile() eagerly: other batch sizes then cost no recompile."""
    saved = [(m, m._compiled_call_impl) for m in mods]
    for m in mods:
        m._compiled_call_impl = None
    try:
        yield
    finally:
        for m, c in saved:
            m._compiled_call_impl = c


def _parse_ints(s: str) -> set[int]:
    return {int(x) for x in s.split(",") if x.strip()}


def _save_grid(imgs_u8_hwc: np.ndarray, out_path: Path, nrow: int = 4) -> None:
    n, h, w, c = imgs_u8_hwc.shape
    ncol = (n + nrow - 1) // nrow
    canvas = np.zeros((ncol * h, nrow * w, c), dtype=np.uint8)
    for i in range(n):
        r, col = divmod(i, nrow)
        canvas[r * h : (r + 1) * h, col * w : (col + 1) * w] = imgs_u8_hwc[i]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)


def get_args():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A("--mode", choices=["revo", "repa"], default="revo")
    A("--run-dir", type=Path, required=True)
    A("--data-dir", type=Path, required=True)
    A("--latent-dir", type=Path, default=None, help="output of cache_latents.py; without it the VAE encodes every batch")
    A("--val-pt", type=Path, required=True, help="disjoint val_1024.pt from build_ref50k.py")
    A("--splits", default="journeydb,short-caption")
    A("--stop-step", type=int, default=100_000)
    A("--save-steps", default="50000,100000,200000,400000")
    A("--milestone-every", type=int, default=10_000, help="write async HF milestone checkpoint every N steps")
    A("--resume-ckpt", type=Path, default=None)
    A("--global-bs", type=int, default=256)
    A("--micro-bs", type=int, default=64)
    A("--num-workers", type=int, default=8)
    A("--shuffle-buffer", type=int, default=10_000)
    A("--seed", type=int, default=0)

    # Optimization (RAD App. A.4 + REVO U1-PF v2)
    A("--lr-sit", type=float, default=1e-4)
    A("--lr-prior", type=float, default=3e-4)
    A("--wd-prior", type=float, default=1e-4)
    A("--lr-dino", type=float, default=2e-5)
    A("--dino-lr-warmup", type=int, default=1500)
    A("--clip", type=float, default=1.0)
    A("--ema-decay", type=float, default=0.9999)
    A("--cfg-prob", type=float, default=0.1)
    A("--lam-repa", type=float, default=0.5)
    A("--encoder-depth", type=int, default=4)
    A("--qk-norm", action="store_true")
    A("--max-text-len", type=int, default=64)

    # REVO evolution & prior forcing schedule (scaled for 400K @ BS 256)
    A("--warmup-dino", type=int, default=5_000)
    A("--dino-freeze-step", type=int, default=50_000)
    A("--cls-ramp", type=int, default=10_000)
    A("--lam-prior", type=float, default=0.05)
    A("--lam-prior-frozen", type=float, default=0.20)
    A("--prior-ramp", type=int, default=1_000)
    A("--lam-frozen-ramp", type=int, default=5_000)
    A("--prior-k", type=int, default=4)
    A("--prior-drop-text", type=float, default=0.1)
    A("--pf-prob", type=float, default=0.5)
    A("--pf-ramp", type=int, default=10_000)
    A("--pf-smin", type=float, default=0.05)
    A("--pf-smax", type=float, default=0.30)

    # Logging / diagnostics
    A("--log-every", type=int, default=50)
    A("--diag-every", type=int, default=5_000)
    A("--diag-steps", default="1000")
    A("--ckpt-every", type=int, default=2_500)
    A("--n-val", type=int, default=1024)
    A("--no-compile", action="store_true")
    A("--no-amp", action="store_true")
    A("--compile-check", action="store_true", help="compare compiled and eager gradients before training (smoke)")
    A("--wandb-project", default="")
    A("--wandb-entity", default="")
    A("--wandb-name", default="revo_t2i_b2_blip3o")
    A("--wandb-id", default="")
    return ap.parse_args()


def main():
    a = get_args()
    rank = int(os.environ.get("RANK", 0))
    lrank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    main_r = rank == 0
    cuda = torch.cuda.is_available()

    if world > 1:
        if cuda:
            torch.cuda.set_device(lrank)
        dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(minutes=30))
    dev = torch.device("cuda", lrank) if cuda else torch.device("cpu")
    amp = cuda and (not a.no_amp)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed + rank)
    if cuda:
        torch.cuda.manual_seed_all(a.seed + rank)

    assert a.global_bs % world == 0, f"global_bs={a.global_bs} not divisible by world={world}"
    local_bs = a.global_bs // world
    assert local_bs % a.micro_bs == 0, f"local_bs={local_bs} not divisible by micro_bs={a.micro_bs}"
    accum = local_bs // a.micro_bs

    a.run_dir.mkdir(parents=True, exist_ok=True)
    ck_dir = a.run_dir / "checkpoints"
    ck_dir.mkdir(exist_ok=True)
    (a.run_dir / "samples").mkdir(exist_ok=True)
    log_p = a.run_dir / "train.log"

    def log(msg: str):
        if main_r:
            ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
            line = f"[{ts}] {msg}"
            print(line, flush=True)
            with open(log_p, "a") as f:
                f.write(line + "\n")

    if main_r:
        cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        (a.run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    is_revo = a.mode == "revo"
    if not is_revo:
        a.dino_freeze_step = 0

    # Frozen external encoders
    text_enc = Qwen3TextEncoder(dev, max_length=a.max_text_len, dtype=torch.bfloat16 if amp else torch.float32)
    vae = SDVAEEncoder(dev, dtype=torch.bfloat16 if amp else torch.float32)
    early, repa_tail, vreg, dm, ds = build_dino_stack(dev, num_unfrozen=4)
    if is_revo:
        vreg.requires_grad_(True)
        vreg.log_sigma_head.requires_grad_(False)
    else:
        vreg.requires_grad_(False)

    # Core SiT-B/2 model + optional PriorGate
    torch.manual_seed(a.seed)
    mk_net = lambda: RevoSiTT2I(
        encoder_depth=a.encoder_depth,
        max_text_len=a.max_text_len,
        use_cls=is_revo,
        qk_norm=a.qk_norm,
    ).to(dev)
    net = mk_net()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    gate = PriorGate(d=net.hidden_size, cls_dim=net.cls_dim).to(dev) if is_revo else None
    ema_gate = copy.deepcopy(gate).eval().requires_grad_(False) if is_revo else None
    if gate is not None:
        gate.init_from(net)
        ema_gate.load_state_dict(gate.state_dict())

    # Resume state
    step = 0
    freeze_step = a.dino_freeze_step
    resume_p = a.resume_ckpt if a.resume_ckpt is not None else (ck_dir / "latest.pt")
    ck = None
    if resume_p.is_file():
        ck = torch.load(resume_p, map_location="cpu", weights_only=False)
        net.load_state_dict(strip_sd_keys(ck["net"]))
        ema.load_state_dict(strip_sd_keys(ck["ema"]))
        if is_revo:
            gate.load_state_dict(strip_sd_keys(ck["gate"]))
            ema_gate.load_state_dict(strip_sd_keys(ck["ema_gate"]))
            vreg.load_state_dict(strip_sd_keys(ck["vreg"]))
        step = int(ck["steps"])
        freeze_step = int(ck.get("freeze_step", a.dino_freeze_step))
        log(f"[resume] {resume_p} step={step} freeze_step={freeze_step}")

    # Model init above used one seed on every rank. From here each rank (and each resume) needs its own noise.
    def _reseed(extra: int = 0):
        sd = a.seed * 1_000_003 + (step + 1) * 1009 + rank + extra
        torch.manual_seed(sd)
        if cuda:
            torch.cuda.manual_seed_all(sd)
        return sd

    _reseed()
    sit_ps = [p for p in net.parameters() if p.requires_grad]
    gate_ps = [p for p in gate.parameters() if p.requires_grad] if is_revo else []
    dino_ps = [p for p in vreg.parameters() if p.requires_grad] if (is_revo and step < freeze_step) else []

    kw = dict(betas=(0.9, 0.999), eps=1e-8, fused=cuda)
    opt = torch.optim.AdamW(sit_ps, lr=a.lr_sit, weight_decay=0.0, **kw)
    opt_g = torch.optim.AdamW(gate_ps, lr=a.lr_prior, weight_decay=a.wd_prior, **kw) if is_revo else None
    opt_d = torch.optim.AdamW(dino_ps, lr=a.lr_dino, weight_decay=0.0, **kw) if dino_ps else None
    if ck is not None:
        opt.load_state_dict(ck["opt"])
        if opt_g is not None and "opt_g" in ck and ck["opt_g"] is not None:
            opt_g.load_state_dict(ck["opt_g"])
        if opt_d is not None and "opt_d" in ck and ck["opt_d"] is not None:
            opt_d.load_state_dict(ck["opt_d"])
        ck = None
        if cuda:
            torch.cuda.empty_cache()

    n_sit = sum(p.numel() for p in sit_ps) / 1e6
    n_gate = sum(p.numel() for p in gate_ps) / 1e6
    n_dino = sum(p.numel() for p in dino_ps) / 1e6
    log(
        f"[start] mode={a.mode} world={world} global={a.global_bs} local={local_bs} micro={a.micro_bs} accum={accum} "
        f"SiT={n_sit:.2f}M gate={n_gate:.2f}M DINO_tail={n_dino:.2f}M stop={a.stop_step} freeze={freeze_step}"
    )

    # Checksums
    cs0 = {"early": param_checksum(early.parameters()), "repa_tail": param_checksum(repa_tail.parameters())}
    vreg0 = param_checksum(vreg.parameters()) if (is_revo and step < a.warmup_dino) else None

    wrap = UnifiedWrapper(net, gate, k=a.prior_k, amp=amp, prior_drop_text=a.prior_drop_text)
    if (cuda or os.environ.get("T2I_COMPILE_CPU")) and not a.no_compile:  # the env var is for test_e2e_cpu.py
        # Static shapes: training always uses micro_bs. Diagnostics use other sizes and run under eager(compiled).
        compiled = [*net.blocks, early, repa_tail, vae.vae.encoder, *(vreg.blocks if is_revo else [])]
        for m in compiled:
            m.compile(dynamic=False)
    else:
        compiled = []

    ddp = lambda m: DDP(m, device_ids=[lrank] if cuda else None, find_unused_parameters=False) if world > 1 else m
    run_wrap = ddp(wrap)
    run_vreg = None
    frozen = not is_revo
    freeze_cs = None

    raw_prior = UnifiedPrior(net, gate) if is_revo else None
    ema_prior = UnifiedPrior(ema, ema_gate) if is_revo else None

    def _freeze_dino():
        nonlocal frozen, freeze_cs, opt_d, run_vreg
        if not is_revo:
            return
        vreg.requires_grad_(False)
        opt_d = None
        run_vreg = None
        frozen = True
        freeze_cs = param_checksum(vreg.parameters())
        p = a.run_dir / "dino_freeze_checksum.json"
        if main_r:
            if p.is_file():
                old = json.loads(p.read_text())
                assert abs(old["checksum"] - freeze_cs) < 1e-2, f"frozen DINO changed: {old} vs {freeze_cs}"
            else:
                p.write_text(json.dumps({"step": step, "checksum": freeze_cs}))
        log(f"[dino-freeze] step={step} checksum={freeze_cs:.4f}")

    if is_revo and step >= freeze_step:
        _freeze_dino()

    def _dino_cls(imgs_u8: torch.Tensor, tail_mod):
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            h = early(preprocess_u8_to_dino224(imgs_u8.to(dev), dm, ds))
            ref, patches = repa_tail(h)
        ref = ref.float()
        patches = patches.float()
        if not is_revo or tail_mod is None:
            r = rms(ref)[:, 0]
            return ref, patches, r, r, torch.ones_like(r)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            u, _ = tail_mod(h)
        c0, rr, rf = apply_reference_rms_constraint(u.float(), ref, eps=1e-6)
        cos = F.cosine_similarity(c0.detach(), ref, dim=-1)
        return c0, patches, rr.detach(), rf, cos

    # Validation set: diagnostics on rank 0; every rank drops its captions from the training stream
    vdata = torch.load(a.val_pt, map_location="cpu", weights_only=False)
    held_out = frozenset(caption_hash(c) for c in vdata["captions"])
    if main_r:
        vu = vdata["images_u8"][: a.n_val]
        vcaps = vdata["captions"][: a.n_val]
        (a.run_dir / "samples" / "captions.json").write_text(json.dumps(vcaps[:16], indent=2))
        vlat_l, vth_l, vtm_l = [], [], []
        for i in range(0, len(vu), 64):
            with eager(compiled):
                vlat_l.append(vae.encode(vu[i : i + 64], sample=False).cpu())
            th, tm = text_enc(vcaps[i : i + 64])
            vth_l.append(th.cpu())
            vtm_l.append(tm.cpu())
        vx = torch.cat(vlat_l, dim=0)
        vth = torch.cat(vth_l, dim=0)
        vtm = torch.cat(vtm_l, dim=0)
        v_z = torch.randn((16, 4, 32, 32), device=dev, generator=torch.Generator(device=dev).manual_seed(1234))
        v_cn = torch.randn((16, net.cls_dim), device=dev, generator=torch.Generator(device=dev).manual_seed(5678))

    def _run_diag(st: int):
        if main_r:
            with eager(compiled), torch.no_grad():
                _diag(st)

    def _diag(st: int):
        t0 = time.time()
        net.eval()
        vreg.eval()
        c0_l, cos_l, rr_l = [], [], []
        for i in range(0, len(vu), 64):
            c0_b, _, rr_b, _, cos_b = _dino_cls(vu[i : i + 64], vreg if is_revo else None)
            c0_l.append(c0_b.detach().cpu())
            cos_l.append(cos_b.detach().cpu())
            rr_l.append(rr_b.detach().cpu())
        c0_all = torch.cat(c0_l, dim=0)
        cos_all = float(torch.cat(cos_l, dim=0).mean().item())
        rr_all = float(torch.cat(rr_l, dim=0).mean().item())
        erank = round(matrix_effective_rank(c0_all), 2)
        mef = round(mean_energy_frac(c0_all), 5)

        e_res = val_img(ema, vx, vth, vtm, c0_all if is_revo else None, dev, amp)
        r_res = val_img(net, vx, vth, vtm, c0_all if is_revo else None, dev, amp)
        rec = {
            "step": st,
            "mode": a.mode,
            "cos_to_orig_dino": round(cos_all, 5),
            "dino_erank": erank,
            "dino_mEf": mef,
            "raw_rms": round(rr_all, 4),
            "cls_rms": round(float(rms(c0_all).mean().item()), 4),
            "val_img_clean": r_res["clean"]["mean"],
            "val_img_clean_ema": e_res["clean"]["mean"],
            "ema_decay": round(ema_decay_at(max(st, 1), a.ema_decay), 6),
            "lr_dino": lr_dino_at(st, a.lr_dino, a.warmup_dino, a.dino_lr_warmup, freeze_step) if is_revo else 0.0,
            "by_noise": {"raw": r_res, "ema": e_res},
        }
        if is_revo:
            lam_now = lam_prior_at(st, a.lam_prior, a.prior_ramp, a.lam_prior_frozen, freeze_step, a.lam_frozen_ramp)
            gam_now = gamma_at(st, freeze_step, a.cls_ramp)
            rec["val_img_noisy_ema"] = e_res["noisy"]["mean"]
            rec["val_img_null_ema"] = e_res["null"]["mean"]
            rec["val_prior_raw"] = val_prior(raw_prior, c0_all, vth, vtm, dev, amp, k=a.prior_k)
            rec["val_prior_ema"] = val_prior(ema_prior, c0_all, vth, vtm, dev, amp, k=a.prior_k)
            ng = min(256, len(vx))
            gr = grad_ratio(net, raw_prior, vx[:ng], vth[:ng], vtm[:ng], c0_all[:ng], gam_now, a.prior_k, dev, amp)
            rec.update(gr)
            rec["lam_prior"] = round(lam_now, 5)
            rec["grad_ratio"] = round(lam_now * gr["grad_ratio_raw"], 5)
            rec["gamma"] = round(gam_now, 4)

            cg = sample_cls(ema_prior, vth[:ng].to(dev), vtm[:ng].to(dev), torch.randn((ng, net.cls_dim), device=dev, generator=torch.Generator(device=dev).manual_seed(42)), w=1.0, n=10, amp=amp)
            rec["prior_gen_rms"] = round(float(rms(cg).mean().item()), 4)
            rec["prior_gen_erank"] = round(matrix_effective_rank(cg), 2)

            # 4x4 sample grids
            for solver_n in (10, 50):
                for wp in (1.0, 1.75):
                    cs = sample_cls(ema_prior, vth[:16].to(dev), vtm[:16].to(dev), v_cn, w=wp, n=10, amp=amp)
                    lat = sample_img(ema, v_z, vth[:16].to(dev), vtm[:16].to(dev), c_cls=cs, n=solver_n, amp=amp)
                    imgs = vae.decode(lat)
                    _save_grid(imgs, a.run_dir / "samples" / f"step_{st:07d}_e{solver_n}_w{wp:g}.png")
        else:
            for solver_n in (10, 50):
                lat = sample_img(ema, v_z, vth[:16].to(dev), vtm[:16].to(dev), c_cls=None, n=solver_n, amp=amp)
                imgs = vae.decode(lat)
                _save_grid(imgs, a.run_dir / "samples" / f"step_{st:07d}_e{solver_n}.png")

        with open(a.run_dir / "diag.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        slim = {k: v for k, v in rec.items() if k != "by_noise"}
        log(f"[diag {st}] {json.dumps(slim)} ({time.time() - t0:.1f}s)")
        net.train()
        if is_revo and not frozen:
            vreg.train()

    def _save_ckpts(names: list[str], save_milestones_only: bool = False):
        if not main_r:
            return
        payload = {
            "steps": step,
            "mode": a.mode,
            "freeze_step": freeze_step,
            "world": world,
            "cfg": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            "net": _cpu(strip_sd_keys(net.state_dict())),
            "ema": _cpu(strip_sd_keys(ema.state_dict())),
            "opt": _cpu(opt.state_dict()),
        }
        if is_revo:
            payload["gate"] = _cpu(strip_sd_keys(gate.state_dict()))
            payload["ema_gate"] = _cpu(strip_sd_keys(ema_gate.state_dict()))
            payload["vreg"] = _cpu(strip_sd_keys(vreg.state_dict()))
            payload["opt_g"] = _cpu(opt_g.state_dict())
            payload["opt_d"] = _cpu(opt_d.state_dict()) if opt_d is not None else None
        first = None
        for nm in names:
            tmp = ck_dir / f".{nm}.{os.getpid()}.tmp"
            tmp.unlink(missing_ok=True)
            if first is None:
                torch.save(payload, tmp)
            else:
                os.link(first, tmp)  # same bytes; the next latest.pt replaces the name, not this file
            os.replace(tmp, ck_dir / nm)
            first = first or ck_dir / nm
        log(f"[ckpt] saved {names} at step={step}")

    # CSV logger
    csv_p = a.run_dir / "train_log.csv"
    fields = [
        "step", "loss_img", "loss_repa", "loss_prior", "gn_sit", "gn_dino", "gn_prior",
        "raw_rms", "cls_rms", "ref_rms", "cos_to_orig_dino", "gamma", "lam_prior",
        "pf_prob", "pf_taken", "pf_err_rms", "lr_dino", "img_per_sec", "data_wait", "vram_gb",
    ]
    if main_r and not csv_p.is_file():
        with open(csv_p, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    # Optional W&B
    wb = None
    if main_r and a.wandb_project:
        try:
            import wandb

            wb = wandb.init(
                project=a.wandb_project,
                entity=a.wandb_entity or None,
                name=a.wandb_name,
                id=a.wandb_id or None,
                resume="allow",
                config={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            )
            if wb is not None:
                (a.run_dir / "wandb_url.txt").write_text(str(wb.url) + "\n")
        except Exception as e:
            log(f"[wandb] disabled ({e})")

    def _compile_check():
        """Compiled against eager gradients through the real DDP path, on one fixed batch."""
        u8, caps, _ = next(it)
        with torch.no_grad():
            x = vae.encode(u8, sample=False)
            th, tm = text_enc(caps)
            c0 = _dino_cls(u8, vreg if is_revo else None)[0].detach()
            h = early(preprocess_u8_to_dino224(u8.to(dev), dm, ds))
        res = {}
        for name, use_amp in (("fp32", False), ("bf16", True)):
            got = []
            for mods in ([], compiled):
                _reseed(5)
                t, e = torch.rand(len(x), device=dev), torch.randn_like(x)
                wrap.amp = use_amp
                net.zero_grad(set_to_none=True)
                with eager(mods):
                    v, zs, lp = run_wrap(mix(x, e, t), t, th.float(), tm, th.float(), tm, c_in=c0 if is_revo else None, c0=c0 if is_revo else None)
                    (F.mse_loss(v, e - x) + zs.pow(2).mean() + lp).backward()
                g = [p.grad.double().flatten() for p in net.parameters() if p.grad is not None]
                if is_revo and not frozen:
                    vreg.zero_grad(set_to_none=True)
                    with eager(mods), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        vreg(h.detach().float())[0].float().pow(2).mean().backward()
                    g += [p.grad.double().flatten() for p in vreg.parameters() if p.grad is not None]
                got.append(torch.cat(g))
            a_, b_ = got
            res[name] = {"rel_err": float((a_ - b_).norm() / b_.norm()), "one_minus_cos": float(1 - F.cosine_similarity(a_, b_, dim=0))}
        wrap.amp = amp
        for m in (net, gate, vreg):
            if m is not None:
                m.zero_grad(set_to_none=True)
        _reseed()
        log(f"[compile-check] {json.dumps(res)}")
        # bf16 rounding alone moves gradients by about 1%, so the bf16 pass is judged by direction
        assert res["fp32"]["rel_err"] < 1e-3 and res["bf16"]["one_minus_cos"] < 5e-3, f"compiled gradients differ from eager: {res}"

    # Data loader
    splits = [s.strip() for s in a.splits.split(",") if s.strip()]
    save_steps = _parse_ints(a.save_steps)
    diag_steps = _parse_ints(a.diag_steps)
    epoch = step // 10_000
    steps_per_ep = 10_000
    loader = blip3o_loader(
        a.data_dir,
        splits=splits,
        batch_size=a.micro_bs,
        num_workers=a.num_workers,
        epoch=epoch,
        steps_per_epoch=steps_per_ep * accum,
        seed=a.seed,
        shuffle_buffer=a.shuffle_buffer,
        world_size=world,
        rank=rank,
        exclude=held_out,
        latent_dir=a.latent_dir,
    )
    it = iter(loader)
    pf_gen = torch.Generator(device=dev).manual_seed(a.seed * 1009 + (step + 1) * 1013 + rank + 7)
    if a.latent_dir is not None:
        # Every rank: the cached rows must belong to the images they travel with
        u8, _, lat = next(it)
        with eager(compiled):
            fresh = vae.encode(u8, sample=False)
        err = float((sample_latents(lat, dev, sample=False) - fresh).norm() / fresh.norm())
        log(f"[latents] cached against fresh encoding: rel_err={err:.4f}")
        assert err < 0.05, f"rank {rank}: cached latents do not match their images (rel_err={err:.3f})"
    if a.compile_check and compiled:
        _compile_check()
    _reseed()  # the checks above draw noise
    t_log = time.time()
    n_log_imgs = 0
    wait_acc = 0.0

    net.train()
    while step < a.stop_step:
        if is_revo and step >= freeze_step and not frozen:
            _freeze_dino()
        warm = is_revo and (step < a.warmup_dino)
        dino_on = is_revo and (not warm) and (not frozen)
        if dino_on and run_vreg is None:
            run_vreg = ddp(vreg)

        lam = lam_prior_at(step, a.lam_prior, a.prior_ramp, a.lam_prior_frozen, freeze_step, a.lam_frozen_ramp) if is_revo else 0.0
        gam = gamma_at(step, freeze_step, a.cls_ramp) if is_revo else 0.0
        pfp = pf_prob_at(step, a.pf_prob, freeze_step, a.pf_ramp) if is_revo else 0.0
        lr_d = lr_dino_at(step, a.lr_dino, a.warmup_dino, a.dino_lr_warmup, freeze_step) if is_revo else 0.0
        if opt_d is not None and dino_on:
            opt_d.param_groups[0]["lr"] = lr_d

        opt.zero_grad(set_to_none=True)
        if opt_g is not None:
            opt_g.zero_grad(set_to_none=True)
        if opt_d is not None:
            opt_d.zero_grad(set_to_none=True)

        acc_li = acc_lr = acc_lp = acc_rr = acc_cr = acc_rf = acc_cos = acc_pft = acc_pfe = 0.0
        w_acc = 1.0 / accum

        for ai in range(accum):
            tw = time.time()
            try:
                imgs_u8, caps, lat = next(it)
            except StopIteration:
                epoch += 1
                loader = blip3o_loader(
                    a.data_dir,
                    splits=splits,
                    batch_size=a.micro_bs,
                    num_workers=a.num_workers,
                    epoch=epoch,
                    steps_per_epoch=steps_per_ep * accum,
                    seed=a.seed,
                    shuffle_buffer=a.shuffle_buffer,
                    world_size=world,
                    rank=rank,
                    exclude=held_out,
                    latent_dir=a.latent_dir,
                )
                it = iter(loader)
                imgs_u8, caps, lat = next(it)
            wait_acc += time.time() - tw

            last = ai == accum - 1
            sync_w = run_wrap.no_sync() if (world > 1 and not last) else contextlib.nullcontext()
            sync_d = run_vreg.no_sync() if (dino_on and world > 1 and not last) else contextlib.nullcontext()

            x = vae.encode(imgs_u8, sample=True) if lat is None else sample_latents(lat, dev)
            th, tm = text_enc(caps)
            th_drop, tm_drop = drop_captions(th, tm, a.cfg_prob)
            t = torch.rand(x.shape[0], device=dev)
            e = torch.randn_like(x)
            z = mix(x, e, t)

            # DDP decides at forward time whether to all-reduce, so the DINO tail runs inside no_sync too
            with sync_w, sync_d:
                c0, patches, rr, rf, cos = _dino_cls(imgs_u8, None if warm else (run_vreg if dino_on else vreg))
                c0_use = c0 if dino_on else c0.detach()
                c_in = None
                pf_taken = 0.0
                pf_err = 0.0
                if is_revo:
                    c_in = mix(c0_use, torch.randn_like(c0_use), gam * t)
                    if pfp > 0.0:
                        c_hat, _ = prior_forcing(ema_prior, c0.detach(), th, tm, a.pf_smin, a.pf_smax, pf_gen, amp)
                        take = torch.rand((c0.shape[0], 1), device=dev, generator=pf_gen) < pfp
                        c_in = torch.where(take, c_hat, c_in)
                        pf_taken = float(take.float().mean().item())
                        pf_err = float(rms(c_hat - c0.detach()).mean().item())
                vp, zs, lp = run_wrap(z, t, th_drop, tm_drop, th, tm, c_in=c_in, c0=c0.detach() if is_revo else None)
                li = F.mse_loss(vp, e - x)
                lr_ = -F.cosine_similarity(zs, patches, dim=-1).mean()
                loss = li + a.lam_repa * lr_ + lam * lp
                if not math.isfinite(float(loss.item())):
                    raise RuntimeError(f"Non-finite loss at step {step}: li={li.item()} lr={lr_.item()} lp={lp.item()}")
                (loss * w_acc).backward()

            acc_li += float(li.item()) * w_acc
            acc_lr += float(lr_.item()) * w_acc
            acc_lp += float(lp.item()) * w_acc
            acc_rr += float(rr.mean().item()) * w_acc
            acc_cr += float(rms(c0.detach()).mean().item()) * w_acc
            acc_rf += float(rf.mean().item()) * w_acc
            acc_cos += float(cos.mean().item()) * w_acc
            acc_pft += pf_taken * w_acc
            acc_pfe += pf_err * w_acc
            n_log_imgs += x.shape[0] * world

        gn_sit = float(torch.nn.utils.clip_grad_norm_(sit_ps, a.clip)) if a.clip > 0 else 0.0
        gn_pri = float(torch.nn.utils.clip_grad_norm_(gate_ps, a.clip)) if (is_revo and a.clip > 0) else 0.0
        gn_dino = float(torch.nn.utils.clip_grad_norm_(dino_ps, a.clip)) if (dino_on and a.clip > 0) else 0.0

        opt.step()
        if opt_g is not None:
            opt_g.step()
        if opt_d is not None and dino_on:
            opt_d.step()

        step += 1
        d_ema = ema_decay_at(step, a.ema_decay)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1.0 - d_ema)
            if is_revo:
                torch._foreach_lerp_(list(ema_gate.parameters()), list(gate.parameters()), 1.0 - d_ema)

        if step == a.warmup_dino and vreg0 is not None:
            assert abs(param_checksum(vreg.parameters()) - vreg0) < 1e-2, "DINO moved during warmup!"

        if step % a.log_every == 0 or step == a.stop_step:
            dt = max(time.time() - t_log, 1e-6)
            ips = n_log_imgs / dt
            vram = float(torch.cuda.max_memory_allocated() / 1e9) if cuda else 0.0
            row = {
                "step": step,
                "loss_img": round(acc_li, 5),
                "loss_repa": round(acc_lr, 5),
                "loss_prior": round(acc_lp, 5),
                "gn_sit": round(gn_sit, 5),
                "gn_dino": float(f"{gn_dino:.4g}"),  # starts near 1e-6: the output layer is zero-initialised
                "gn_prior": round(gn_pri, 5),
                "raw_rms": round(acc_rr, 4),
                "cls_rms": round(acc_cr, 4),
                "ref_rms": round(acc_rf, 4),
                "cos_to_orig_dino": round(acc_cos, 4),
                "gamma": round(gam, 4),
                "lam_prior": round(lam, 5),
                "pf_prob": round(pfp, 4),
                "pf_taken": round(acc_pft, 4),
                "pf_err_rms": round(acc_pfe, 4),
                "lr_dino": lr_d,
                "img_per_sec": round(ips, 1),
                "data_wait": round(wait_acc / max(a.log_every * accum, 1), 4),
                "vram_gb": round(vram, 2),
            }
            if main_r:
                with open(csv_p, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=fields).writerow(row)
                log(
                    f"step={step} l_img={row['loss_img']:.5f} l_repa={row['loss_repa']:.4f} "
                    f"l_pri={row['loss_prior']:.4f} cos={row['cos_to_orig_dino']:.3f} "
                    f"gam={row['gamma']:.2f} lamP={row['lam_prior']:.3f} pf={row['pf_prob']:.2f} "
                    f"ips={row['img_per_sec']:.0f} wait={row['data_wait']:.4f} vram={row['vram_gb']:.1f}G"
                )
                if wb is not None:
                    wb.log({f"train/{k}": v for k, v in row.items() if k != "step"}, step=step)
            t_log = time.time()
            n_log_imgs = 0
            wait_acc = 0.0

        if step % a.diag_every == 0 or step in diag_steps or step == a.stop_step:
            if frozen and is_revo and freeze_cs is not None:
                assert abs(param_checksum(vreg.parameters()) - freeze_cs) < 1e-2, "DINO moved after freeze!"
            _run_diag(step)
            t_log = time.time()
            n_log_imgs = 0

        names: list[str] = []
        if step in save_steps or (a.milestone_every > 0 and step % a.milestone_every == 0) or step == a.stop_step:
            names.append(f"{step:07d}.pt")
        if names or step % a.ckpt_every == 0:
            names.append("latest.pt")
            _save_ckpts(names)

    for k, m in (("early", early), ("repa_tail", repa_tail)):
        assert abs(param_checksum(m.parameters()) - cs0[k]) < 1e-2, f"Frozen {k} moved!"
    if wb is not None:
        wb.finish()
    log(f"[done] reached stop_step={step}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
