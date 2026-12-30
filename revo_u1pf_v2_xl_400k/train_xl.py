#!/usr/bin/env python3
"""REVO Pure Unified U1-PF v2 on SiT-XL/2, 0 -> 400K. Single node, DDP through torchrun (1, 2, 4 or 8 GPUs).

Pass 1: image velocity + REPA with the CLS as one extra token. Pass 2: the same 28 blocks predict the CLS velocity on one token.
One DDP forward, one backward. No upload happens in this process: see hf_sidecar.py.
"""
from __future__ import annotations

import argparse, concurrent.futures, contextlib, csv, datetime, gc, json, math, os, time
from pathlib import Path

import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

import models_fast as M
from m2_wds_dataset import DistributedResumableSampler, ResumableSampler, WdsLatents, raise_nofile, worker_init_fn
from models_fast import (SD_VAE_SCALE, apply_reference_rms_constraint, build_dino_stack, build_fast_reg_sit, matrix_effective_rank,
                         mean_energy_frac, preprocess_u8_to_dino224, state_sha, strip_sd_keys)
from unified import (NULL, PriorGate, UnifiedPrior, UnifiedWrapper, cls_noise_scale, grad_alignment, lam_mult_for, lam_prior_at,
                     pf_prob_at, prior_forcing, sample_cls)

torch._dynamo.config.optimize_ddp = False   # torch 2.7/2.8: compiling a DDP module with DDPOptimizer on returns wrong gradients
VAL_T = (0.25, 0.55, 0.75, 0.95)


def log(msg, main=True):
    if main: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def moments_to_z0(m):
    """Sample the SD-VAE latent from cached fp16 [mean, std] (B, 8, 32, 32)."""
    mean, std = m.float().chunk(2, dim=1)
    return (mean + std * torch.randn_like(mean)) * SD_VAE_SCALE


def main_losses(v_img, v_tgt, h_proj, h_patch, lam_repa: float):
    li = ((v_img.float() - v_tgt) ** 2).mean()
    lr = -(F.normalize(h_proj.float(), dim=-1) * F.normalize(h_patch.float(), dim=-1)).sum(-1).mean()
    return li, lr, li + lam_repa * lr


def cpu_copy(o):
    if torch.is_tensor(o): return o.detach().to("cpu", copy=True)
    if isinstance(o, dict): return {k: cpu_copy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return type(o)(cpu_copy(v) for v in o)
    return o


def parse():
    ap = argparse.ArgumentParser(); A = ap.add_argument
    for k in ("run-dir", "data-dir", "eval-dir", "repa-dir"): A(f"--{k}", required=True)
    A("--run-name", default="u1pf_v2_xl_400k"); A("--stop-step", type=int, default=400_000); A("--seed", type=int, default=0)
    A("--global-bs", type=int, default=256); A("--micro-bs", type=int, default=int(os.environ.get("MICRO_BS") or 0), help="per GPU; 0 = no accumulation")
    A("--lr-sit", type=float, default=1e-4); A("--lr-dino", type=float, default=2e-5); A("--lr-prior", type=float, default=3e-4); A("--wd-prior", type=float, default=1e-4)
    A("--ema-decay", type=float, default=0.9999); A("--grad-clip", type=float, default=1.0); A("--lam-repa", type=float, default=0.5)
    A("--p-drop-joint", type=float, default=0.10, help="share of images whose label AND CLS are dropped together in pass 1")
    A("--warmup-steps", type=int, default=5_000, help="DINO stays frozen until this step"); A("--dino-freeze-step", type=int, default=50_000); A("--num-unfrozen", type=int, default=4)
    A("--cls-ramp-steps", type=int, default=5_000)
    A("--lam-prior", type=float, default=0.05); A("--prior-ramp-steps", type=int, default=1_000); A("--lam-prior-frozen", type=float, default=0.20); A("--lam-prior-frozen-ramp", type=int, default=5_000)
    A("--lam-check-step", type=int, default=2_500, help="measure the gradient ratio once here and set lam_mult"); A("--ratio-warn-step", type=int, default=60_000)
    A("--prior-k-times", type=int, default=8); A("--prior-drop-y", type=float, default=0.10)
    A("--pf-prob", type=float, default=0.5); A("--pf-ramp", type=int, default=5_000); A("--pf-smin", type=float, default=0.05); A("--pf-smax", type=float, default=0.30)
    A("--save-steps", default="50000,100000,200000,300000,400000"); A("--ckpt-every", type=int, default=2_500); A("--diag-every", type=int, default=5_000); A("--preview-every", type=int, default=2_500); A("--log-every", type=int, default=50)
    A("--n-val", type=int, default=2048); A("--n-grad", type=int, default=512); A("--num-workers", type=int, default=int(os.environ.get("NUM_WORKERS") or 4))
    A("--compile-mode", choices=("block", "none"), default=os.environ.get("COMPILE_MODE") or "block")
    A("--wandb-project", default=""); A("--wandb-entity", default=""); A("--wandb-id", default=""); A("--wandb-name", default="")
    A("--selfcheck", action="store_true", help="extra assertions at every step (smoke test)")
    return ap.parse_args()


def main():
    a = parse(); rank, local, world = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("LOCAL_RANK", 0), ("WORLD_SIZE", 1)))
    ddp, is_main, cuda = world > 1, rank == 0, torch.cuda.is_available(); dev = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda: torch.cuda.set_device(local)
    if ddp: dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(minutes=60))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True; torch.set_float32_matmul_precision("high")
    assert a.global_bs % world == 0; lbs = a.global_bs // world; mbs = min(a.micro_bs or lbs, lbs); assert lbs % mbs == 0, f"micro batch {mbs} does not divide {lbs}"
    assert a.warmup_steps < a.dino_freeze_step and 0 < a.lam_check_step < a.dino_freeze_step and a.n_val % world == 0 and a.n_grad % world == 0
    amp = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda)
    comp = cuda and a.compile_mode == "block"
    W = Path(a.run_dir); C = W / "checkpoints"; (W / "samples").mkdir(parents=True, exist_ok=True); C.mkdir(parents=True, exist_ok=True)
    save_steps = {int(x) for x in a.save_steps.split(",")}
    if ddp: dist.barrier()

    # ---- networks
    early, repa_tail, vreg, dm, ds = build_dino_stack(dev, num_unfrozen=a.num_unfrozen)
    for n, p in vreg.named_parameters(): p.requires_grad = not n.startswith("log_sigma_head.")
    raw = build_fast_reg_sit(a.repa_dir, "XL", seed=a.seed).to(dev); ema = build_fast_reg_sit(a.repa_dir, "XL", seed=a.seed).to(dev).eval().requires_grad_(False)
    d = int(raw.sit.x_embedder.proj.out_channels); torch.manual_seed(a.seed + 777)
    gate, ema_gate = PriorGate(d).to(dev).train(), PriorGate(d).to(dev).eval().requires_grad_(False)
    raw.final_linear_cls.requires_grad_(False)   # no semantic loss: this head is never computed and stays 0
    n_new = sum(p.numel() for p in gate.parameters()) + raw.null_cls_emb.numel()

    # ---- resume
    step, lam_mult, lam_checked, ck = 0, 1.0, False, None; latest = C / "latest.pt"
    if latest.is_file():
        ck = torch.load(str(latest), map_location="cpu", weights_only=False, mmap=True)
        raw.load_state_dict(strip_sd_keys(ck["model"]), strict=True); ema.load_state_dict(strip_sd_keys(ck["ema"]), strict=True); vreg.load_state_dict(ck["vreg_tail"], strict=True)
        gate.load_state_dict(ck["prior"], strict=True); ema_gate.load_state_dict(ck["ema_prior"], strict=True)
        step, lam_mult, lam_checked = int(ck["steps"]), float(ck["lam_mult"]), bool(ck["lam_checked"]); log(f"[resume] step {step}, lam_mult {lam_mult:.4f}", is_main)
    else:
        gate.init_from(raw); ema_gate.load_state_dict(gate.state_dict()); ema.load_state_dict(raw.state_dict())
        assert torch.equal(gate.prior_skip.weight, torch.eye(768, device=dev)) and not gate.prior_out_head.weight.any() and not gate.prior_out_head.bias.any()
        log(f"[init] fresh start, {n_new:,} new parameters: gate projection copied from the SiT CLS projection, skip = I, output head = 0", is_main)
    frozen = step >= a.dino_freeze_step; vreg_sha = ck.get("vreg_sha") if ck is not None else None
    if frozen:
        vreg.eval().requires_grad_(False); assert vreg_sha and state_sha(vreg) == vreg_sha, "the frozen DINO differs from the one frozen earlier"
    sit_p = [p for p in raw.parameters() if p.requires_grad]; dino_p = [p for n, p in vreg.named_parameters() if not n.startswith("log_sigma_head.")]; gate_p = list(gate.parameters())
    groups = [dict(params=sit_p, lr=a.lr_sit, name="sit")] + ([] if frozen else [dict(params=dino_p, lr=a.lr_dino, name="dino")])
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=cuda)
    opt_g = torch.optim.AdamW(gate_p, lr=a.lr_prior, betas=(0.9, 0.999), eps=1e-8, weight_decay=a.wd_prior, fused=cuda)
    pf_gen = torch.Generator(device=dev).manual_seed(a.seed + 7_000_003 + step + rank * 1009)   # own stream
    torch.manual_seed(a.seed + step + rank * 1009); np.random.seed(a.seed + step + rank * 1009)
    if ck is not None:
        opt.load_state_dict(ck["opt"]); opt_g.load_state_dict(ck["opt_prior"]); r = ck["rng"].get(rank) if ck["world_size"] == world else None
        if r:
            torch.set_rng_state(r["cpu"]); np.random.set_state(r["numpy"]); pf_gen.set_state(r["pf"])
            if cuda: torch.cuda.set_rng_state(r["cuda"], device=dev)
        else: log("[resume] other number of GPUs: new random streams", is_main)
    del ck; gc.collect()
    if ddp:
        with torch.no_grad():
            for p in [*raw.parameters(), *vreg.parameters(), *gate_p]: dist.broadcast(p.data, src=0)
    sha0 = {"repa_tail": state_sha(repa_tail), "dino_early": state_sha(early)}
    ema_pairs = [(e, r) for (n, e), (_, r) in zip(ema.named_parameters(), raw.named_parameters()) if not n.startswith("final_linear_cls.")] + list(zip(ema_gate.parameters(), gate_p))
    ema_e, ema_r = [e for e, _ in ema_pairs], [r for _, r in ema_pairs]

    # ---- compile, DDP
    def wrap(m):
        if not ddp: return m
        w = DDP(m, device_ids=[local] if cuda else None, broadcast_buffers=False, gradient_as_bucket_view=True)
        if cuda:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
            w.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)
        return w
    raw.train(); uni = UnifiedWrapper(raw, gate, a.prior_k_times, cuda, a.prior_drop_y).train(); pf_fn = UnifiedPrior(ema, ema_gate).eval()
    ema_prior, raw_prior = UnifiedPrior(ema, ema_gate).eval(), UnifiedPrior(raw, gate).eval(); raw.train(); gate.train()
    f_early, f_repa, f_prep, f_loss = early, repa_tail, preprocess_u8_to_dino224, main_losses
    if comp:
        for b in [*raw.sit.blocks, *raw.sit.projectors]: b.compile(dynamic=False)   # in place: parameter names do not change
        uni.prior.compile(dynamic=False); pf_fn.compile(dynamic=False)
        f_early, f_repa, f_prep, f_loss = (torch.compile(f) for f in (early, repa_tail, preprocess_u8_to_dino224, main_losses))
    net = wrap(uni); vreg_net = None

    def start_vreg():
        nonlocal vreg_net
        if comp:
            for b in vreg.blocks: b.compile(dynamic=False)
        vreg_net = wrap(vreg)

    def freeze_vreg():
        """Exactly at --dino-freeze-step: no gradient, no optimizer entry, checksum kept in every later checkpoint."""
        nonlocal frozen, vreg_net, vreg_sha
        vreg.eval().requires_grad_(False); vreg_net = None
        for p in dino_p: p.grad = None; opt.state.pop(p, None)
        assert opt.param_groups[-1]["name"] == "dino"; opt.param_groups.pop()
        frozen, vreg_sha = True, state_sha(vreg)
        if is_main: (W / "dino_freeze_checksum.json").write_text(json.dumps({"step": step, "sha256": vreg_sha}))
        log(f"[dino-freeze] step {step}: DINO tail frozen and removed from the optimizer, sha256 {vreg_sha[:12]}", is_main)

    # ---- validation data: the same 2,048 images on every GPU, each one scores its slice
    E = Path(a.eval_dir); vb = torch.load(E / "val_2048_latents.pt", map_location="cpu", weights_only=True); rgb = torch.load(E / "val_2048_rgb224_u8.pt", map_location="cpu", weights_only=True)[:a.n_val]
    vx, ve, vy = vb["x0"][:a.n_val].float(), vb["eps"][:a.n_val].float(), vb["y"][:a.n_val].long(); vec = torch.randn((2048, 768), generator=torch.Generator().manual_seed(2_234_567))[:a.n_val]
    mine = slice(rank, None, world); red = (lambda t: dist.all_reduce(t)) if ddp else None

    @torch.no_grad()
    def val_cls():
        c, u, f = [], [], []
        for i in range(0, len(rgb), 128):
            with amp(): h = early(preprocess_u8_to_dino224(rgb[i:i + 128].to(dev), dm, ds)); rf, _ = repa_tail(h); uc, _ = vreg(h)
            c.append(apply_reference_rms_constraint(uc.float(), rf.float())[0].cpu()); u.append(uc.float().cpu()); f.append(rf.float().cpu())
        return torch.cat(c), torch.cat(u), torch.cat(f)

    @torch.no_grad()
    def val_image(m, c0):
        """Image loss at four noise levels: clean CLS, CLS with the noise of the image, and the joint null (label and CLS dropped)."""
        was = m.training; m.eval(); X, Z, Y, K, N = vx[mine], ve[mine], vy[mine], c0[mine], vec[mine]; s = torch.zeros(3, len(VAL_T), device=dev, dtype=torch.float64)
        for i in range(0, len(X), 64):
            x, e, y, c, n = (v[i:i + 64].to(dev) for v in (X, Z, Y, K, N)); nl = torch.full_like(y, NULL)
            for j, t in enumerate(VAL_T):
                for k, (yy, cc) in enumerate(((y, c), (y, (1 - t) * c + t * n), (nl, m.null_cls_emb.expand(len(y), -1)))):
                    with amp(): v, _, _ = m((1 - t) * x + t * e, torch.full((len(y),), t, device=dev), yy, cc, return_proj=False, compute_v_cls=False)
                    s[k, j] += (v.float() - e + x).pow(2).mean((1, 2, 3)).sum()
        if red: red(s)
        if was: m.train()
        s = (s / len(vx)).tolist(); return {k: {**{f"t{t}": round(v, 5) for t, v in zip(VAL_T, r)}, "mean": round(sum(r) / len(r), 5)} for k, r in zip(("clean", "noisy", "null"), s)}

    @torch.no_grad()
    def val_prior(p, c0):
        g = torch.Generator().manual_seed(12_345); s, e, tot = torch.rand(len(c0), generator=g), torch.randn(c0.shape, generator=g), 0.0
        for i in range(0, len(c0), 512):
            c, si, ei = c0[i:i + 512].to(dev), s[i:i + 512].to(dev), e[i:i + 512].to(dev)
            with amp(): v = p((1 - si[:, None]) * c + si[:, None] * ei, si, vy[i:i + 512].to(dev))
            tot += float((v.float() - ei + c).pow(2).mean(-1).sum())
        return round(tot / len(c0), 5)

    def ratio(st, c0):
        n = a.n_grad; r = grad_alignment(raw, raw_prior, vx[:n][mine], ve[:n][mine], vy[:n][mine], c0[:n][mine], vec[:n][mine], cls_noise_scale(st, a.dino_freeze_step, a.cls_ramp_steps), dev, reduce=red); raw.train(); return r

    lam_at = lambda st: lam_mult * lam_prior_at(st, a.lam_prior, a.prior_ramp_steps, a.lam_prior_frozen, a.dino_freeze_step, a.lam_prior_frozen_ramp)
    wb, last = None, {}
    if is_main:
        cfg = {**vars(a), "n_new_params": n_new, "n_sit_params": sum(p.numel() for p in raw.parameters()), "world_size": world, "local_bs": lbs, "micro_bs": mbs, "encoder_depth": raw.sit.encoder_depth, "prior_cfg": {"unified": True, "k_tokens": 1}}
        (W / "config.json").write_text(json.dumps(cfg, indent=2)); log(f"[start] {world} GPU(s), {mbs} x {lbs // mbs} accumulation, {step} -> {a.stop_step}")
        if a.wandb_project:
            try:
                import wandb
                wb = wandb.init(project=a.wandb_project, entity=a.wandb_entity or None, name=a.wandb_name or a.run_name, id=a.wandb_id or None, resume="allow", allow_val_change=True, config=cfg)
                (W / "wandb_url.txt").write_text(wb.url + "\n"); log(f"[wandb] {wb.url}")
            except Exception as e: log(f"[wandb warn] {type(e).__name__}: {e}")

    def wlog(rec, st):
        if wb is None: return
        try: wb.log(rec, step=st)
        except Exception as e: log(f"[wandb warn] {type(e).__name__}: {e}")

    def diag(st):
        """Runs on every GPU; rank 0 writes diag.jsonl."""
        t0 = time.time(); c0, u, rf = val_cls(); g = ratio(st, c0); lam = lam_at(st); ie, ir = val_image(ema, c0), val_image(raw, c0); pe, pr = val_prior(ema_prior, c0), val_prior(raw_prior, c0); raw.train()
        assert state_sha(repa_tail) == sha0["repa_tail"], "repa_tail moved"
        if frozen: assert state_sha(vreg) == vreg_sha, "DINO moved after the freeze"
        if not is_main: return
        cg, _ = sample_cls(ema_prior, torch.arange(1000), 1.0, 20, True, dev); rms = lambda z: round(float(z.pow(2).mean().sqrt()), 5)
        r = {"step": st, **last, "lam_prior": lam, "lam_mult": lam_mult, "grad_ratio": round(lam * g["grad_ratio_raw"], 4), "grad_cos": g["grad_cos"], "grad_ratio_before_lambda": round(g["grad_ratio_raw"], 4)}
        for k in ("clean", "noisy", "null"): r[f"val_img_{k}_ema"], r[f"val_img_{k}_raw"] = ie[k], ir[k]
        r |= {"val_prior_ema": pe, "val_prior_raw": pr, "cos_to_orig_dino": round(float(F.cosine_similarity(c0, rf, dim=-1).mean()), 5), "dino_erank": round(matrix_effective_rank(c0), 2), "dino_mEf": round(mean_energy_frac(c0), 5),
              "raw_rms": rms(u), "ref_rms": rms(rf), "cls_rms": rms(c0), "prior_gen_rms": rms(cg), "prior_gen_erank": round(matrix_effective_rank(cg), 2), "null_emb_rms": rms(raw.null_cls_emb.detach()), "seconds": round(time.time() - t0, 1)}
        with open(W / "diag.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
        flat = {f"diag/{k}" + (f"/{q}" if isinstance(v, dict) else ""): (z if isinstance(v, dict) else v) for k, v in r.items() if k != "step" for q, z in (v.items() if isinstance(v, dict) else ((0, 0),))}
        wlog(flat, st); log("[diag] " + json.dumps({k: (v["mean"] if isinstance(v, dict) else v) for k, v in r.items()}))
        if st >= a.ratio_warn_step and r["grad_ratio"] > 1.5: log(f"[WARN] step {st}: the prior gradient is {r['grad_ratio']:.2f}x the image gradient on the shared blocks")

    vae = None

    @torch.no_grad()
    def preview(st):
        """4 x 4 on rank 0: ground truth / real CLS / prior w=1 / prior w=1.6; EMA, Euler-10, clean CLS."""
        nonlocal vae
        from PIL import Image
        if vae is None:
            from diffusers import AutoencoderKL
            vae = AutoencoderKL.from_pretrained(M.SD_VAE_DEC_REPO, revision=M.SD_VAE_DEC_REV, use_safetensors=True).to(dev).eval().requires_grad_(False)
        y = vy[:4]; h = early(preprocess_u8_to_dino224(rgb[:4].to(dev), dm, ds)); rf, _ = repa_tail(h); uc, _ = vreg(h); cl = [apply_reference_rms_constraint(uc.float(), rf.float())[0]]
        cl += [sample_cls(ema_prior, y, w, 20, True, dev)[0].to(dev) for w in (1.0, 1.6)]; rows = [vx[:4].to(dev)]
        for c in cl:
            x = torch.randn((4, 4, 32, 32), generator=torch.Generator().manual_seed(1)).to(dev)
            for k in range(10):
                with amp(): v, _, _ = ema(x, torch.full((4,), 1 - k / 10, device=dev), y.to(dev), c, return_proj=False, compute_v_cls=False)
                x = x - 0.1 * v.float()
            rows.append(x)
        im = ((torch.cat([vae.decode(z / SD_VAE_SCALE).sample.float() for z in rows]) + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy(); s = im.shape[1]
        p = W / "samples" / f"step_{st:07d}.png"; Image.fromarray(im.reshape(4, 4, s, s, 3).transpose(0, 2, 1, 3, 4).reshape(4 * s, 4 * s, 3)).save(p)
        if wb is not None:
            import wandb
            wlog({"samples/gt_oracle_w1_w1.6": wandb.Image(str(p))}, st)

    # ---- checkpoints: written by a thread, milestones synchronously
    pool, fut = concurrent.futures.ThreadPoolExecutor(1), None

    def write(payload, p):
        tmp = p.with_suffix(f".{os.getpid()}.tmp"); torch.save(payload, tmp); os.replace(tmp, p); log(f"[ckpt] {p.name} (step {payload['steps']})")

    def save(st, milestone):
        nonlocal fut
        r = {"cpu": torch.get_rng_state(), "numpy": np.random.get_state(), "pf": pf_gen.get_state().cpu(), "cuda": torch.cuda.get_rng_state(dev) if cuda else None}; rl = [r]
        if ddp: rl = [None] * world; dist.all_gather_object(rl, r)
        if is_main:
            if fut is not None: fut.result()
            pay = cpu_copy(dict(model=raw.state_dict(), ema=ema.state_dict(), vreg_tail=vreg.state_dict(), prior=gate.state_dict(), ema_prior=ema_gate.state_dict(), opt=opt.state_dict(), opt_prior=opt_g.state_dict()))
            pay |= dict(rng=dict(enumerate(rl)), world_size=world, steps=st, lam_mult=lam_mult, lam_checked=lam_checked, vreg_sha=vreg_sha, dino_frozen=frozen, prior_cfg={"unified": True, "k_tokens": 1}, arch="XL", run_name=a.run_name, cfg=vars(a))
            if milestone:
                p = C / f"{st:07d}.pt"; write(pay, p); t = C / f"latest.{os.getpid()}.tmp"; t.unlink(missing_ok=True); os.link(p, t); os.replace(t, latest)
            else: fut = pool.submit(write, pay, latest)
        if ddp and milestone: dist.barrier()

    # ---- data
    data = WdsLatents(Path(a.data_dir), cache=int(os.environ.get("WDS_CACHE") or (1024 if raise_nofile() >= 16_384 else 48)))
    smp = DistributedResumableSampler(len(data), a.global_bs, a.seed, step, rank, world) if ddp else ResumableSampler(len(data), a.global_bs, a.seed, step); nw = a.num_workers
    it = iter(DataLoader(data, batch_size=lbs, sampler=smp, num_workers=nw, pin_memory=cuda, persistent_workers=nw > 0, prefetch_factor=4 if nw else None, multiprocessing_context="spawn" if nw else None,
                         worker_init_fn=worker_init_fn, generator=torch.Generator().manual_seed(a.seed + 13579 + rank * 7919)))
    F_ = ["step", "loss_img", "loss_repa", "loss_prior", "grad_norm_sit", "grad_norm_dino", "grad_norm_prior", "raw_rms", "norm_rms", "ref_rms", "cos_to_orig_dino", "cls_scale", "lam_prior", "lam_mult", "pf_prob", "drop_joint", "pf_taken", "lr_dino", "it_per_sec", "vram_gb", "elapsed_s"]
    csv_p = W / "train_log.csv"
    if is_main and not csv_p.exists(): csv_p.write_text(",".join(F_) + "\n")
    if step >= a.warmup_steps and not frozen: start_vreg()
    if cuda: torch.cuda.reset_peak_memory_stats(dev)
    t_start = t_log = time.time(); n_log = 0

    while step < a.stop_step:
        img, lat, lab = next(it); warm = step < a.warmup_steps
        if not warm and not frozen and vreg_net is None: start_vreg()
        scale, lam, pf_p = cls_noise_scale(step, a.dino_freeze_step, a.cls_ramp_steps), lam_at(step), pf_prob_at(step, a.pf_prob, a.dino_freeze_step, a.pf_ramp)
        opt_g.param_groups[0]["lr"] = a.lr_prior * min(1.0, (step + 1) / max(1, a.prior_ramp_steps))
        acc = torch.zeros(9, device=dev); opt.zero_grad(set_to_none=True); opt_g.zero_grad(set_to_none=True); n_mb = lbs // mbs
        for m in range(n_mb):
            j = slice(m * mbs, (m + 1) * mbs); sync = m == n_mb - 1
            z0 = moments_to_z0(lat[j].to(dev, non_blocking=True)); y = lab[j].to(dev, non_blocking=True, dtype=torch.long); inp = f_prep(img[j].to(dev, non_blocking=True), dm, ds)
            with torch.no_grad(), amp(): h = f_early(inp); rf, patch = f_repa(h)
            rf = rf.float()
            with contextlib.nullcontext() if sync or not ddp else net.no_sync(), contextlib.nullcontext() if sync or not ddp or vreg_net is None else vreg_net.no_sync():
                if warm: c0, r_raw, r_ref = rf, *(2 * [rf.pow(2).mean(-1).sqrt()])
                else:
                    with contextlib.nullcontext() if not frozen else torch.no_grad(), amp(): uc, _ = (vreg if frozen else vreg_net)(h)
                    c0, r_raw, r_ref = apply_reference_rms_constraint(uc.float(), rf)
                cd = c0.detach(); t = torch.rand((mbs,), device=dev); ti, tc = t.view(-1, 1, 1, 1), (scale * t)[:, None]; ex, ec = torch.randn_like(z0), torch.randn_like(c0)
                c_in = (1 - tc) * c0 + tc * ec; take = torch.zeros((mbs, 1), device=dev, dtype=torch.bool)
                if pf_p > 0:
                    ch, _ = prior_forcing(pf_fn, cd, y, a.pf_smin, a.pf_smax, pf_gen, cuda); take = torch.rand((mbs, 1), device=dev, generator=pf_gen) < pf_p; c_in = torch.where(take, ch, c_in)
                drop = torch.rand((mbs,), device=dev) < a.p_drop_joint   # applied inside the wrapper to y and to the final c_in
                with amp(): v, hp, lp = net((1 - ti) * z0 + ti * ex, t, y, c_in, cd, drop)
                li, lr, lm = f_loss(v, ex - z0, hp, patch, a.lam_repa); ((lm + lam * lp) / n_mb).backward()
            with torch.no_grad(): acc += torch.stack([li.detach(), lr.detach(), lp.detach(), r_raw.detach().mean(), cd.pow(2).mean(-1).sqrt().mean(), r_ref.mean(), F.cosine_similarity(cd, rf, dim=-1).mean(), drop.float().mean(), take.float().mean()]) / n_mb
        if a.selfcheck:
            miss = [n for n, p in [*raw.named_parameters(), *gate.named_parameters()] if p.requires_grad and p.grad is None]; assert not miss, f"no gradient: {miss}"
            assert all((p.grad is None) == (warm or frozen) for p in dino_p), "DINO gradient in a frozen phase, or none while it is trained"
        clip = lambda ps: torch.nn.utils.clip_grad_norm_(ps, a.grad_clip, foreach=True)
        gs, gd, gp = clip(sit_p), clip(dino_p) if not (warm or frozen) else torch.zeros(()), clip(gate_p)
        opt.step(); opt_g.step()
        with torch.no_grad(): torch._foreach_lerp_(ema_e, ema_r, 1.0 - a.ema_decay)
        step += 1; n_log += 1

        if step % a.log_every == 0 or step == a.stop_step:
            v = acc.tolist(); gs, gd, gp = float(gs), float(gd), float(gp)
            if not all(map(math.isfinite, [*v, gs, gd, gp])): raise RuntimeError(f"non-finite value at step {step}: {v} {gs} {gd} {gp}")
            now = time.time(); sps = n_log / max(now - t_log, 1e-6); vr = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if cuda else 0.0
            row = dict(zip(F_, [step, *(round(x, 5) for x in v[:3]), *(float(f"{g:.5g}") for g in (gs, gd, gp)), *(round(x, 5) for x in v[3:7]), round(scale, 6), round(lam, 6), round(lam_mult, 5), round(pf_p, 4), round(v[7], 4), round(v[8], 4), 0.0 if warm or frozen else a.lr_dino, round(sps, 3), round(vr, 2), round(now - t_start, 1)]))
            last = {k: row[k] for k in ("loss_img", "loss_repa", "loss_prior")}
            if is_main:
                with open(csv_p, "a", newline="") as f: csv.writer(f).writerow([row[k] for k in F_])
                wlog({f"train/{k}": x for k, x in row.items() if k != "step"}, step); log(" ".join(f"{k}={x}" for k, x in row.items()))
            t_log, n_log = now, 0
        paused = time.time()
        if step == a.warmup_steps: assert not any(p in opt.state for p in dino_p), "DINO has optimizer state after the warmup"
        if step == a.dino_freeze_step and not frozen: freeze_vreg()
        if step == a.lam_check_step and not lam_checked:   # one-time guard, the factor stays for both phases
            g = ratio(step, val_cls()[0]); q = lam_at(step) * g["grad_ratio_raw"]; lam_mult = lam_mult_for(q); lam_checked = True; log(f"[lam-check] step {step}: gradient ratio {q:.4f} -> lam_mult {lam_mult:.4f}", is_main)
            if is_main: (W / "lam_check.json").write_text(json.dumps({"step": step, "grad_ratio": q, "lam_mult": lam_mult}))
        if step % a.diag_every == 0 or step == a.stop_step: diag(step)
        if is_main and (step % a.preview_every == 0 or step == a.stop_step):
            try: preview(step)
            except Exception as e:
                if a.selfcheck: raise
                log(f"[preview warn] {type(e).__name__}: {e}")
        if step in save_steps: save(step, True)
        elif step % a.ckpt_every == 0 or step == a.stop_step: save(step, False)
        t_log += time.time() - paused   # the logged speed is training only

    assert state_sha(repa_tail) == sha0["repa_tail"] and state_sha(early) == sha0["dino_early"] and not raw.final_linear_cls.weight.any()
    if frozen: assert state_sha(vreg) == vreg_sha
    if fut is not None: fut.result()
    pool.shutdown(wait=True)
    if ddp: dist.barrier(); dist.destroy_process_group()
    if wb is not None: wb.finish()
    log(f"[done] step {step}", is_main)


if __name__ == "__main__":
    main()
