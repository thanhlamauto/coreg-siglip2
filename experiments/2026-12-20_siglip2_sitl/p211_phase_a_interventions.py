#!/usr/bin/env python3
"""P2.11 Phase A — Checkpoint-Only Asynchronous & Solver Interventions on ImageNet-256 (SiT-B/2).

Diagnoses V-REG-IO's unexpectedly strong 2–5 NFE performance using existing EMA checkpoints
(no training). Evaluates:
  - A1: Disjoint 2,000-sample class-balanced screening at 5 NFE (idx 10000..11999, 2/class),
        strictly independent of the 10,000-sample confirmatory set (idx 0..9999, 10/class).
  - A2: Preregistered 10,000-sample confirmation (idx 0..9999, exact NOISE_SEED/CLS_NOISE_SEED
        parity with archived fewstep_4x5_summary.json) at 2, 3, 5 NFE:
          * CoREG @50K: native Euler 5 NFE parity check (vs archived 93.96), native UniPC-2
            2/3/5 NFE, async Euler for preregistered selected accelerating alpha in {2, 4}
            at 2/3/5 NFE (+ other alpha & alpha=0.5 at 5 NFE).
          * V-REG-IO @50K: native UniPC-2 2/3/5 NFE, async Euler for strongest delaying
            alpha in {0.25, 0.5} at 2/3/5 NFE (+ alpha=0.5/0.25 & alpha=2 at 5 NFE).
          * Optional coupled async UniPC-2 on best selected async alpha if --async-unipc-confirm.
  - A3: Informative controls (10,000 samples, idx 0..9999):
          * V-REG-IO @75K: native Euler 2/3/5 NFE + native UniPC-2 5 NFE.
          * V-REG-SG @50K: native Euler 5 NFE.
          * CoREG-IO-SC @50K: native Euler 5 NFE.
  - Semantic trajectory diagnostics on a shared 256-sample subset (idx 0..255) for every
    screened/confirmed trajectory (per-step RMS of x_k, c_k, v_x, v_c, c_hat_0, dx, dc, and
    cosine similarity of c_hat_0(k) to final c_hat_0).

IMPORTANT SCIENTIFIC NOTE:
  All 5 checkpoints use REGSiT, which accepts a SINGLE scalar timestep t (synchronous training
  t_x = t_c = t). Asynchronous evaluation (alpha != 1) passes t = t_x into t_embedder (no
  untrained timestep embedding is introduced) and is therefore explicitly an OUT-OF-TRAINING-
  DISTRIBUTION (OOD) intervention.

Timestep & velocity convention (verified against train_reg_vreg.py & evaluate.py):
  - t = 1.0: pure standard Gaussian noise; t = 0.0: clean data.
  - Linear interpolant: x(t_x) = (1 - t_x) x_0 + t_x eps_x, c(t_c) = (1 - t_c) c_0 + t_c eps_c.
  - Local velocities: v_x = dx/dt_x = eps_x - x_0, v_c = dc/dt_c = eps_c - c_0.
  - Mobius semantic schedule: t_c = phi_alpha(t_x) = t_x / (t_x + alpha * (1 - t_x)).
    Notice phi_alpha(1) = 1, phi_alpha(0) = 0, alpha > 1 is semantic-early (smaller t_c, cleaner),
    alpha < 1 is semantic-late (larger t_c, noisier), alpha = 1 is native synchronous.
  - Discrete Euler update: x_{k+1} = x_k + (t_{x,k+1} - t_{x,k}) * v_x,
    c_{k+1} = c_k + (t_{c,k+1} - t_{c,k}) * v_c. No extra phi'_alpha Jacobian (already integrated
    into dt_c = phi_alpha(t_{k+1}) - phi_alpha(t_k)).
  - Coupled async UniPC-2 (bh2): log-SNR_half(s) = log((1-s)/s) = log((1-t)/t) + log(alpha) =
    lambda_t + const, so step ratios h and r_k are identical for x and c; c uses its own
    alpha_s = 1 - s, sigma_s = s, and data prediction c_hat_0 = c - s * v_c.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
import torch

NOISE_SEED = 1_234_567
CLS_NOISE_SEED = 2_234_567
SD_VAE_DEC_REPO = "stabilityai/sd-vae-ft-ema"
SD_VAE_DEC_REV = "f04b2c4b98319346dad8c65879f680b1997b204a"
SD_VAE_SCALE = 0.18215

# Disjoint screening & confirmatory sample index ranges (both strictly class-balanced via idx % 1000)
SCREEN_START = 10_000
SCREEN_N = 2_000
CONFIRM_START = 0
CONFIRM_N = 10_000
DIAG_N = 256

CHECKPOINTS: dict[str, dict[str, Any]] = {
    "coreg_50k": {
        "label": "CoREG @50K",
        "repo": "Savoxism/p22-coreg-vreg-routing",
        "ckpt": "runs/p22-coreg-vreg-routing-h200-s0-coreg/checkpoints/0050000.pt",
        "eval_json": "runs/p22-coreg-vreg-routing-h200-s0-coreg/evaluation/eval_0050000.json",
        "native_alpha": 1.0,
        "synchronous": True,
        "expected_sha256_prefix": "0a7c2617eef9",
        "archived_euler_5_fid": 93.9589,
    },
    "vreg_io_50k": {
        "label": "V-REG-IO @50K",
        "repo": "Savoxism/p22-coreg-vreg-routing",
        "ckpt": "runs/p22-coreg-vreg-routing-h200-s0-vreg-io/checkpoints/0050000.pt",
        "eval_json": "runs/p22-coreg-vreg-routing-h200-s0-vreg-io/evaluation/eval_0050000.json",
        "native_alpha": 1.0,
        "synchronous": True,
        "expected_sha256_prefix": "15d48d595d30",
        "archived_euler_5_fid": 58.4765,
    },
    "vreg_io_75k": {
        "label": "V-REG-IO @75K",
        "repo": "Savoxism/p22-coreg-vreg-routing",
        "ckpt": "runs/p22-coreg-vreg-routing-h200-s0-vreg-io/checkpoints/0075000.pt",
        "eval_json": "runs/p22-coreg-vreg-routing-h200-s0-vreg-io/evaluation/eval_0075000.json",
        "native_alpha": 1.0,
        "synchronous": True,
        "expected_sha256_prefix": "",
        "archived_euler_5_fid": None,
    },
    "vreg_sg_50k": {
        "label": "V-REG-SG @50K",
        "repo": "Savoxism/p22-coreg-vreg-routing",
        "ckpt": "runs/p22-coreg-vreg-routing-h200-s0-vreg-sg/checkpoints/0050000.pt",
        "eval_json": "runs/p22-coreg-vreg-routing-h200-s0-vreg-sg/evaluation/eval_0050000.json",
        "native_alpha": 1.0,
        "synchronous": True,
        "expected_sha256_prefix": "",
        "archived_euler_5_fid": None,
    },
    "coreg_io_sc_50k": {
        "label": "CoREG-IO-SC @50K",
        "repo": "LamTNguyen/m2-cont-probe-100k-150k",
        "ckpt": "runs/p27_coreg_io_sc_50k/checkpoints/0050000.pt",
        "eval_json": "runs/p27_coreg_io_sc_50k/evaluation/eval_fid10k_coreg_io_sc_50k.json",
        "native_alpha": 1.0,
        "synchronous": True,
        "expected_sha256_prefix": "",
        "archived_euler_5_fid": None,
    },
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [p211-A] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def phi_alpha(t: float, alpha: float) -> float:
    """Mobius time reparameterization preserving phi(0)=0 and phi(1)=1."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return float(t / (t + alpha * (1.0 - t)))


def alpha_tag(alpha: float) -> str:
    if abs(alpha - round(alpha)) < 1e-9:
        return str(int(round(alpha)))
    return str(alpha).replace(".", "p")


def make_noise(indices: np.ndarray, shape: tuple[int, ...], seed: int, device: str) -> torch.Tensor:
    """Exact per-sample noise matching p210 evaluate.py (batch-size invariant)."""
    return torch.stack([
        torch.randn(shape, generator=torch.Generator().manual_seed(seed + int(i)))
        for i in indices
    ]).to(device)


def save_grid_png(arr_u8: np.ndarray, path: Path, nrow: int = 8, thumb: int = 128) -> float:
    n = min(nrow * nrow, len(arr_u8))
    grid = np.asarray(arr_u8[:n])
    rows = n // nrow
    img = Image.fromarray(
        grid[: rows * nrow]
        .reshape(rows, nrow, 256, 256, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(rows * 256, nrow * 256, 3)
    ).resize((nrow * thumb, rows * thumb))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path))
    return float(grid.astype(np.float32).std())


# ---------------------------------------------------------------------------
# Coupled ODE Samplers (Euler & UniPC-2 bh2) with strict NFE accounting
# ---------------------------------------------------------------------------
class CountingAdapter:
    """Wraps vel_fn(x, t_x, t_c, y, c) -> (v_x, v_c) and enforces exact NFE budget."""

    def __init__(self, vel_fn: Callable[[torch.Tensor, float, float, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]):
        self.vel_fn = vel_fn
        self.calls = 0
        self.history: list[tuple[float, float]] = []

    def reset(self) -> None:
        self.calls = 0
        self.history = []

    def __call__(self, x: torch.Tensor, t_x: float, t_c: float, y: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls += 1
        self.history.append((float(t_x), float(t_c)))
        return self.vel_fn(x, t_x, t_c, y, c)


@torch.no_grad()
def euler_async_sample(
    adapter: CountingAdapter,
    x_init: torch.Tensor,
    c_init: torch.Tensor,
    y: torch.Tensor,
    nfe: int,
    alpha: float = 1.0,
    record_traj: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, float]] | None]:
    """Simultaneous coupled Euler ODE under t_c = phi_alpha(t_x), float64 state."""
    assert nfe >= 1 and alpha > 0.0
    adapter.reset()
    x = x_init.to(torch.float64).clone()
    c = c_init.to(torch.float64).clone()
    tx_grid = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64).tolist()
    tc_grid = [phi_alpha(t, alpha) for t in tx_grid]
    assert tx_grid[0] == 1.0 and tx_grid[-1] == 0.0
    assert tc_grid[0] == 1.0 and tc_grid[-1] == 0.0

    traj_raw: list[dict[str, Any]] | None = [] if record_traj else None
    for k in range(nfe):
        tx, txn = tx_grid[k], tx_grid[k + 1]
        tc, tcn = tc_grid[k], tc_grid[k + 1]
        dtx = txn - tx
        dtc = tcn - tc
        vx, vc = adapter(x, tx, tc, y, c)
        vx64, vc64 = vx.to(torch.float64), vc.to(torch.float64)
        if traj_raw is not None:
            chat0 = c - tc * vc64
            xhat0 = x - tx * vx64
            traj_raw.append({
                "step": k,
                "t_x": round(tx, 6),
                "t_c": round(tc, 6),
                "x_rms": float(x.pow(2).mean().sqrt().item()),
                "c_rms": float(c.pow(2).mean().sqrt().item()),
                "vx_rms": float(vx64.pow(2).mean().sqrt().item()),
                "vc_rms": float(vc64.pow(2).mean().sqrt().item()),
                "xhat0_rms": float(xhat0.pow(2).mean().sqrt().item()),
                "chat0_rms": float(chat0.pow(2).mean().sqrt().item()),
                "dx_rms": float((dtx * vx64).pow(2).mean().sqrt().item()),
                "dc_rms": float((dtc * vc64).pow(2).mean().sqrt().item()),
                "_chat0": chat0.float().cpu(),
            })
        x = x + dtx * vx64
        c = c + dtc * vc64

    assert adapter.calls == nfe, f"Expected {nfe} NFE, got {adapter.calls}"
    traj_out = _finalize_traj(traj_raw, c.float().cpu()) if traj_raw is not None else None
    return x, c, traj_out


def _log_snr_half_linear(t: float) -> float:
    if t <= 0.0:
        return math.inf
    if t >= 1.0:
        return -math.inf
    return math.log(1.0 - t) - math.log(t)


def _unipc_coeffs(lambdas_prev: list[float], lambda_t: float, order: int, variant: str = "bh2"):
    lambda_prev_0 = lambdas_prev[-1]
    h = lambda_t - lambda_prev_0
    rks = [(lambdas_prev[-(i + 1)] - lambda_prev_0) / h for i in range(1, order)] + [1.0]
    rks_t = torch.tensor(rks, dtype=torch.float64)
    hh = -h
    h_phi_1 = math.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1.0
    B_h = hh if variant == "bh1" else math.expm1(hh)
    R, b = [], []
    factorial_i = 1
    for i in range(1, order + 1):
        R.append(rks_t ** (i - 1))
        b.append(h_phi_k * factorial_i / B_h)
        factorial_i *= (i + 1)
        h_phi_k = h_phi_k / hh - 1.0 / factorial_i
    return rks_t, torch.stack(R), torch.tensor(b, dtype=torch.float64), h_phi_1, B_h


def _unipc_update(
    x: torch.Tensor,
    m_prev: list[torch.Tensor],
    alpha_t: float,
    sigma_t: float,
    sigma_prev_0: float,
    rks: torch.Tensor,
    R: torch.Tensor,
    b: torch.Tensor,
    h_phi_1: float,
    B_h: float,
    model_t: torch.Tensor | None = None,
) -> torch.Tensor:
    order = len(m_prev)
    m0 = m_prev[-1]
    D1s = [(m_prev[-(i + 1)] - m0) / rks[i - 1].item() for i in range(1, order)]
    x_t_ = (sigma_t / sigma_prev_0) * x - alpha_t * h_phi_1 * m0
    if model_t is None:
        if not D1s:
            return x_t_
        rhos_p = torch.tensor([0.5], dtype=torch.float64) if order == 2 else torch.linalg.solve(R[:-1, :-1], b[:-1])
        pred_res = sum(r.item() * d for r, d in zip(rhos_p, D1s))
        return x_t_ - alpha_t * B_h * pred_res
    rhos_c = torch.tensor([0.5], dtype=torch.float64) if order == 1 else torch.linalg.solve(R, b)
    corr_res = sum(r.item() * d for r, d in zip(rhos_c[:-1], D1s)) if D1s else 0.0
    return x_t_ - alpha_t * (B_h * (corr_res + rhos_c[-1].item() * (model_t - m0)))


@torch.no_grad()
def unipc2_coupled_sample(
    adapter: CountingAdapter,
    x_init: torch.Tensor,
    c_init: torch.Tensor,
    y: torch.Tensor,
    nfe: int,
    alpha: float = 1.0,
    order: int = 2,
    variant: str = "bh2",
    t_start: float = 1.0 - 1e-3,
    record_traj: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, float]] | None]:
    """Coupled UniPC-2 (bh2, data-prediction, lower_order_final) under t_c = phi_alpha(t_x).

    Because lambda_c(t) = log((1 - phi_alpha(t)) / phi_alpha(t)) = lambda_x(t) + log(alpha),
    both modalities share identical log-SNR increments h and step ratios r_k, while each
    modality uses its own exact (alpha_t, sigma_t) = (1 - t, t) and (1 - s, s) and its own
    exact data prediction x_hat_0 = x - t * v_x, c_hat_0 = c - s * v_c.
    At alpha = 1.0, this reduces identically to native synchronous UniPC-2 bh2.
    """
    assert nfe >= 1 and order >= 1 and alpha > 0.0 and variant in ("bh1", "bh2")
    adapter.reset()
    x = x_init.to(torch.float64).clone()
    c = c_init.to(torch.float64).clone()
    tx_grid = torch.linspace(t_start, 0.0, nfe + 1, dtype=torch.float64).tolist()
    tc_grid = [phi_alpha(t, alpha) for t in tx_grid]
    assert tx_grid[-1] == 0.0 and tc_grid[-1] == 0.0

    traj_raw: list[dict[str, Any]] | None = [] if record_traj else None

    def model_fn(x_cur: torch.Tensor, c_cur: torch.Tensor, tx_cur: float, tc_cur: float, k_idx: int):
        vx, vc = adapter(x_cur, tx_cur, tc_cur, y, c_cur)
        vx64, vc64 = vx.to(torch.float64), vc.to(torch.float64)
        mx = x_cur - tx_cur * vx64
        mc = c_cur - tc_cur * vc64
        if traj_raw is not None:
            traj_raw.append({
                "step": k_idx,
                "t_x": round(tx_cur, 6),
                "t_c": round(tc_cur, 6),
                "x_rms": float(x_cur.pow(2).mean().sqrt().item()),
                "c_rms": float(c_cur.pow(2).mean().sqrt().item()),
                "vx_rms": float(vx64.pow(2).mean().sqrt().item()),
                "vc_rms": float(vc64.pow(2).mean().sqrt().item()),
                "xhat0_rms": float(mx.pow(2).mean().sqrt().item()),
                "chat0_rms": float(mc.pow(2).mean().sqrt().item()),
                "_chat0": mc.float().cpu(),
            })
        return mx, mc

    tx_prev, tc_prev = tx_grid[0], tc_grid[0]
    mx, mc = model_fn(x, c, tx_prev, tc_prev, 0)
    mx_hist = [mx]
    mc_hist = [mc]
    lam_x_hist = [_log_snr_half_linear(tx_prev)]

    for step in range(1, nfe + 1):
        tx, tc = tx_grid[step], tc_grid[step]
        step_order = step if step < order else min(order, nfe + 1 - step)
        use_corrector = step < nfe

        lam_x = _log_snr_half_linear(tx)
        if not math.isfinite(lam_x):
            # Exact terminal step t_x = t_c = 0: sigma_t = 0 -> x_0_hat (first-order terminal, since lower_order_final=1)
            x = mx_hist[-1]
            c = mc_hist[-1]
            break

        coeffs = _unipc_coeffs(lam_x_hist[-step_order:], lam_x, step_order, variant)
        ax, sx = 1.0 - tx, tx
        ac, sc = 1.0 - tc, tc
        x_pred = _unipc_update(x, mx_hist[-step_order:], ax, sx, tx_prev, *coeffs)
        c_pred = _unipc_update(c, mc_hist[-step_order:], ac, sc, tc_prev, *coeffs)

        if use_corrector:
            mx_t, mc_t = model_fn(x_pred, c_pred, tx, tc, step)
            x = _unipc_update(x, mx_hist[-step_order:], ax, sx, tx_prev, *coeffs, model_t=mx_t)
            c = _unipc_update(c, mc_hist[-step_order:], ac, sc, tc_prev, *coeffs, model_t=mc_t)
            mx_hist.append(mx_t)
            mc_hist.append(mc_t)
        else:
            x, c = x_pred, c_pred

        lam_x_hist.append(lam_x)
        tx_prev, tc_prev = tx, tc
        mx_hist = mx_hist[-order:]
        mc_hist = mc_hist[-order:]
        lam_x_hist = lam_x_hist[-order:]

    assert adapter.calls == nfe, f"Expected {nfe} NFE, got {adapter.calls}"
    traj_out = _finalize_traj(traj_raw, c.float().cpu()) if traj_raw is not None else None
    return x, c, traj_out


def _finalize_traj(traj_raw: list[dict[str, Any]], c_final: torch.Tensor) -> list[dict[str, float]]:
    cf = c_final.float()
    out: list[dict[str, float]] = []
    for rec in traj_raw:
        ch = rec.pop("_chat0").float()
        cos_f = float(torch.nn.functional.cosine_similarity(ch, cf, dim=-1).mean().item())
        rec["cos_chat0_vs_cfinal"] = round(cos_f, 5)
        for k in list(rec.keys()):
            if isinstance(rec[k], float) and k not in ("t_x", "t_c", "cos_chat0_vs_cfinal"):
                rec[k] = round(rec[k], 5)
        out.append(rec)
    out.append({
        "step": len(traj_raw),
        "t_x": 0.0,
        "t_c": 0.0,
        "c_rms": round(float(cf.pow(2).mean().sqrt().item()), 5),
        "c_std_centered": round(float((cf - cf.mean(0, keepdim=True)).pow(2).mean().sqrt().item()), 5),
    })
    return out


# ---------------------------------------------------------------------------
# CPU Self-Test (verifies all 8 Section 5 checks + coupled UniPC-2 2nd order)
# ---------------------------------------------------------------------------
def run_self_test_cpu() -> None:
    print("=== P2.11 Phase A CPU Self-Test ===")
    torch.manual_seed(42)
    B = 8
    x0 = torch.randn((B, 4, 8, 8), dtype=torch.float64)
    c0 = torch.randn((B, 32), dtype=torch.float64)
    ex = torch.randn_like(x0)
    ec = torch.randn_like(c0)
    y = torch.arange(B, dtype=torch.long)

    # Check 1-5 & 7: Exact constant velocity recovery for ALL alpha & NFE (no double Jacobian, exact NFE, exact terminal times)
    def const_vel(x, tx, tc, yy, c):
        return ex - x0, ec - c0

    ad = CountingAdapter(const_vel)
    for alpha in (0.25, 0.5, 1.0, 2.0, 4.0):
        assert phi_alpha(0.0, alpha) == 0.0 and phi_alpha(1.0, alpha) == 1.0
        for nfe in (1, 2, 3, 5, 15):
            xe, ce, _ = euler_async_sample(ad, ex, ec, y, nfe=nfe, alpha=alpha)
            assert ad.calls == nfe
            assert ad.history[0] == (1.0, 1.0)
            assert (xe - x0).abs().max().item() < 1e-12, f"Euler x err alpha={alpha} nfe={nfe}"
            assert (ce - c0).abs().max().item() < 1e-12, f"Euler c err alpha={alpha} nfe={nfe}"
            # UniPC-2 starts at (t_start, phi(t_start)) from exact interpolant at t_start
            ts0 = 1.0 - 1e-3
            tc0 = phi_alpha(ts0, alpha)
            xu, cu, _ = unipc2_coupled_sample(ad, (1 - ts0) * x0 + ts0 * ex, (1 - tc0) * c0 + tc0 * ec, y, nfe=nfe, alpha=alpha, t_start=ts0)
            assert ad.calls == nfe
            assert (xu - x0).abs().max().item() < 1e-10, f"UniPC x err alpha={alpha} nfe={nfe}"
            assert (cu - c0).abs().max().item() < 1e-10, f"UniPC c err alpha={alpha} nfe={nfe}"
    print("[PASS] Checks 1-5 & 7: exact constant-velocity recovery (no double Jacobian, exact NFE, terminal t=0)")

    # Check 6: Identical initial noise & strictly disjoint screening vs confirmatory indices
    idx_sc = np.arange(SCREEN_START, SCREEN_START + SCREEN_N)
    idx_cf = np.arange(CONFIRM_START, CONFIRM_START + CONFIRM_N)
    assert len(set(idx_sc.tolist()) & set(idx_cf.tolist())) == 0
    assert np.all(np.bincount(idx_sc % 1000, minlength=1000) == 2)
    assert np.all(np.bincount(idx_cf % 1000, minlength=1000) == 10)
    z_a = make_noise(np.arange(0, 6), (4, 8, 8), NOISE_SEED, "cpu")
    z_b = torch.cat([make_noise(np.arange(0, 3), (4, 8, 8), NOISE_SEED, "cpu"), make_noise(np.arange(3, 6), (4, 8, 8), NOISE_SEED, "cpu")])
    assert torch.equal(z_a, z_b)
    print("[PASS] Check 6: disjoint class-balanced 2K screen vs 10K confirm & batch-size-invariant noise")

    # Check 8: Identical first image update across all alpha on a nonlinear coupled model (t_x only!)
    W_xc = torch.randn((32, 4 * 8 * 8), dtype=torch.float64) * 0.1
    W_cx = torch.randn((4 * 8 * 8, 32), dtype=torch.float64) * 0.1
    def nl_vel(x, tx, tc, yy, c):
        # Synchronous REGSiT-like: takes tx ONLY, plus state (x, c)
        vx = (x - torch.tanh(c @ W_xc).reshape_as(x)) / (1.0 + tx)
        vc = (c - torch.sin(x.reshape(B, -1) @ W_cx)) / (1.0 + tx)
        return vx, vc

    ad_nl = CountingAdapter(nl_vel)
    first_x1s = []
    for alpha in (0.25, 0.5, 1.0, 2.0, 4.0):
        # Capture after step 1 using a manual 1-step check
        tx0, tx1 = 1.0, 0.8
        tc0 = phi_alpha(tx0, alpha)
        assert tc0 == 1.0
        vx, _ = ad_nl(ex, tx0, tc0, y, ec)
        first_x1s.append(ex + (tx1 - tx0) * vx)
    for x1 in first_x1s[1:]:
        assert torch.equal(first_x1s[0], x1)
    # Also verify alpha=1 exact parity vs naive evaluate.py loop
    xe1, ce1, _ = euler_async_sample(ad_nl, ex, ec, y, nfe=5, alpha=1.0)
    xr, cr = ex.clone(), ec.clone()
    ts = torch.linspace(1.0, 0.0, 6, dtype=torch.float64)
    for t, tn in zip(ts[:-1], ts[1:]):
        vx, vc = nl_vel(xr, float(t), float(t), y, cr)
        xr = xr + (tn - t) * vx
        cr = cr + (tn - t) * vc
    assert (xe1 - xr).abs().max().item() < 1e-13 and (ce1 - cr).abs().max().item() < 1e-13
    print("[PASS] Check 8 & alpha=1 parity: identical first image update across all alpha; exact native Euler match")

    # Check 9: Coupled async UniPC-2 2nd-order convergence on a curved coupled analytic ODE (alpha=4.0 & 0.25)
    # Construct x(t) = (1-t) m_x(t) + t e_x(t) with smooth true velocity v_x = (x - m_x(t))/t where m_x(t) = x0 + 0.3*t*sin(c0_proj)
    # Integrate to exact reference with nfe=2000 Euler, confirm UniPC-2 << Euler at nfe=10!
    for alpha in (0.25, 1.0, 4.0):
        def curved_vel(x, tx, tc, yy, c):
            # Well-posed smooth ODE dx/dt = v_x, dc/dt_c = v_c
            vx = 0.7 * x - 0.5 * torch.tanh(0.3 * x + 0.2 * tx) - 0.2 * torch.cos((c @ W_xc).reshape_as(x))
            vc = 0.6 * c - 0.4 * torch.tanh(0.3 * c + 0.2 * tc) - 0.15 * torch.sin(x.reshape(B, -1) @ W_cx)
            return vx, vc
        ad_c = CountingAdapter(curved_vel)
        x_ref, c_ref, _ = euler_async_sample(ad_c, ex, ec, y, nfe=4000, alpha=alpha)
        xe10, ce10, _ = euler_async_sample(ad_c, ex, ec, y, nfe=10, alpha=alpha)
        xu10, cu10, _ = unipc2_coupled_sample(ad_c, ex, ec, y, nfe=10, alpha=alpha, t_start=1.0 - 1e-3)
        xu20, cu20, _ = unipc2_coupled_sample(ad_c, ex, ec, y, nfe=20, alpha=alpha, t_start=1.0 - 1e-3)
        err_ex = (xe10 - x_ref).abs().mean().item()
        err_ux = (xu10 - x_ref).abs().mean().item()
        err_ec = (ce10 - c_ref).abs().mean().item()
        err_uc = (cu10 - c_ref).abs().mean().item()
        err_uc20 = (cu20 - c_ref).abs().mean().item()
        print(f"  curved ODE alpha={alpha:4.2f} @10 NFE: Euler(x={err_ex:.5f}, c={err_ec:.5f}) vs UniPC-2(x={err_ux:.5f}, c={err_uc:.5f}; @20 c={err_uc20:.5f})")
        # Note: lower_order_final takes 1 first-order terminal step on c from phi_alpha(1/N)->0 (larger for alpha=0.25)
        assert err_ux < 0.25 * err_ex and err_uc < 0.65 * err_ec and (err_uc20 < 0.45 * err_uc or err_uc20 < 6e-4)
    print("[PASS] Check 9: coupled async UniPC-2 strongly beats async Euler at alpha=0.25, 1.0, 4.0")
    print("=== ALL PHASE A CPU SELF-TESTS PASSED ===")


# ---------------------------------------------------------------------------
# GPU Execution Helpers
# ---------------------------------------------------------------------------
def load_reg_model(ckpt_path: Path, p210_code_dir: Path, repa_dir: Path, device: str):
    sys.path.insert(0, str(p210_code_dir.resolve()))
    from common import build_model  # type: ignore
    from train_reg_vreg import strip_sd_keys  # type: ignore

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck.get("config") or ck.get("args") or {}
    if not isinstance(cfg, dict):
        cfg = vars(cfg)
    arch = str(cfg.get("arch", "reg"))
    model = build_model(str(repa_dir), device=device, cfg={"arch": arch, "modpool_dc": cfg.get("modpool_dc", 192)})
    sd_key = "ema" if "ema" in ck else "model"
    model.load_state_dict(strip_sd_keys(ck[sd_key]), strict=True)
    model.eval().requires_grad_(False)
    meta = {
        "step": int(ck.get("step", -1)),
        "mode": str(cfg.get("mode", "unknown")),
        "arch": arch,
        "weights_key": sd_key,
        "checkpoint_sha256": sha256_file(ckpt_path),
    }
    del ck
    gc.collect()
    return model, meta


def sample_and_save_npy(
    compiled_model: Any,
    vae: Any,
    solver: str,
    alpha: float,
    nfe: int,
    start_idx: int,
    n_samples: int,
    batch_size: int,
    vae_batch_size: int,
    npy_path: Path,
    grid_path: Path,
    device: str,
) -> dict[str, Any]:
    """Generate n_samples uint8 256x256 images and optionally record DIAG_N trajectory on batch 0."""
    def vel_fn(x: torch.Tensor, t_x: float, t_c: float, y: torch.Tensor, c: torch.Tensor):
        # Synchronous REGSiT: takes t_x ONLY (OOD when alpha != 1; no untrained t_c embedding).
        tv = torch.full((x.shape[0],), float(t_x), device=device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vz, vc, _ = compiled_model(x.float(), tv, y, cls_token=c.float(), return_proj=False)
        return vz.float(), vc.float()

    adapter = CountingAdapter(vel_fn)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(str(npy_path), mode="w+", dtype=np.uint8, shape=(n_samples, 256, 256, 3))

    t_denoise = 0.0
    t_decode = 0.0
    diag_traj = None
    c_final_stats: list[torch.Tensor] = []

    for off in range(0, n_samples, batch_size):
        bs = min(batch_size, n_samples - off)
        idx = np.arange(start_idx + off, start_idx + off + bs)
        x_init = make_noise(idx, (4, 32, 32), NOISE_SEED, device)
        c_init = make_noise(idx, (768,), CLS_NOISE_SEED, device)
        y = torch.tensor(idx % 1000, device=device, dtype=torch.long)

        rec = (off == 0)
        torch.cuda.synchronize()
        td0 = time.perf_counter()
        if solver == "euler":
            x_out, c_out, traj = euler_async_sample(adapter, x_init, c_init, y, nfe=nfe, alpha=alpha, record_traj=rec)
        elif solver == "unipc2":
            x_out, c_out, traj = unipc2_coupled_sample(adapter, x_init, c_init, y, nfe=nfe, alpha=alpha, record_traj=rec)
        else:
            raise ValueError(solver)
        torch.cuda.synchronize()
        t_denoise += time.perf_counter() - td0

        if rec:
            diag_traj = traj
        c_final_stats.append(c_out.float().cpu())

        tv0 = time.perf_counter()
        ims = []
        for z in x_out.split(vae_batch_size):
            with torch.autocast("cuda", dtype=torch.float16):
                im = ((vae.decode(z.float() / SD_VAE_SCALE).sample.float() + 1.0) / 2.0).clamp(0.0, 1.0)
            assert torch.isfinite(im).all(), f"Non-finite decoded image in {solver} a={alpha} nfe={nfe}"
            ims.append((im * 255.0).clamp(0.0, 255.0).permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy())
        arr[off : off + bs] = np.concatenate(ims, axis=0)
        t_decode += time.perf_counter() - tv0

    arr.flush()
    grid_std = save_grid_png(arr[:64], grid_path, nrow=8, thumb=128)
    del arr

    cf_all = torch.cat(c_final_stats, dim=0)
    cf_rms = float(cf_all.pow(2).mean().sqrt().item())
    cf_cstd = float((cf_all - cf_all.mean(0, keepdim=True)).pow(2).mean().sqrt().item())
    return {
        "solver": solver,
        "alpha": alpha,
        "ood_async_intervention": bool(abs(alpha - 1.0) > 1e-9),
        "nfe": nfe,
        "actual_nfe": nfe,
        "n_samples": n_samples,
        "start_idx": start_idx,
        "denoise_sec": round(t_denoise, 3),
        "decode_sec": round(t_decode, 3),
        "ms_per_img_denoise": round(t_denoise * 1000.0 / n_samples, 3),
        "grid_pixel_std": round(grid_std, 3),
        "c_final_rms": round(cf_rms, 4),
        "c_final_centered_rms": round(cf_cstd, 4),
        "traj": diag_traj,
    }


def run_adm_batch(
    adm_python: str,
    adm_batch_script: Path,
    evaluator_py: Path,
    ref_npz: Path,
    pb_file: Path,
    cache_dir: Path,
    work_dir: Path,
    manifest: list[dict[str, str]],
    out_json: Path,
) -> dict[str, Any]:
    man_p = work_dir / f"adm_man_{out_json.stem}.json"
    man_p.write_text(json.dumps(manifest, indent=2))
    env = os.environ.copy()
    if os.environ.get("ADM_LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = os.environ["ADM_LD_LIBRARY_PATH"]
    cmd = [
        adm_python, "-u", str(adm_batch_script),
        "--evaluator-py", str(evaluator_py),
        "--ref-npz", str(ref_npz),
        "--pb-file", str(pb_file),
        "--cache-dir", str(cache_dir),
        "--work-dir", str(work_dir / "adm_run"),
        "--manifest-json", str(man_p),
        "--out-json", str(out_json),
        "--batch-size", "64",
        "--require-gpu",
    ]
    subprocess.run(cmd, check=True, env=env)
    return json.loads(out_json.read_text())["results"]


def run_checkpoint_batch(
    ck_key: str,
    jobs: list[dict[str, Any]],
    args: argparse.Namespace,
    out_dir: Path,
    work_dir: Path,
    results: dict[str, Any],
    res_path: Path,
    keep_ckpt_cache: bool = False,
) -> None:
    """Download checkpoint once, run all pending jobs (sample + fast ADM), delete .npy (and ckpt unless keep_ckpt_cache)."""
    from diffusers import AutoencoderKL
    from huggingface_hub import hf_hub_download

    spec = CHECKPOINTS[ck_key]
    m_res = results["checkpoints"].setdefault(ck_key, {"label": spec["label"], "meta": {}, "runs": {}})
    pending = [j for j in jobs if j["key"] not in m_res["runs"] or m_res["runs"][j["key"]].get("fid") is None]
    ckpt_tmp = work_dir / f"ckpt_tmp_{ck_key}"
    if not pending:
        log(f"[SKIP] {ck_key}: all {len(jobs)} jobs already completed.")
        if not keep_ckpt_cache and ckpt_tmp.exists():
            shutil.rmtree(ckpt_tmp, ignore_errors=True)
        return

    log(f"\n=== {spec['label']} ({ck_key}): {len(pending)}/{len(jobs)} pending jobs ===")
    ckpt_tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ck_p = Path(hf_hub_download(spec["repo"], spec["ckpt"], repo_type="model", cache_dir=str(ckpt_tmp))).resolve()
    log(f"  ready {ck_p.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.1f}s")

    device = "cuda"
    model, meta = load_reg_model(ck_p, Path(args.p210_code_dir), Path(args.repa_dir), device)
    if not keep_ckpt_cache:
        shutil.rmtree(ckpt_tmp, ignore_errors=True)
    if spec["expected_sha256_prefix"]:
        assert meta["checkpoint_sha256"].startswith(spec["expected_sha256_prefix"]), (
            f"SHA mismatch for {ck_key}: {meta['checkpoint_sha256']}"
        )
    m_res["meta"] = meta
    log(f"  loaded step={meta['step']} mode={meta['mode']} arch={meta['arch']} sha={meta['checkpoint_sha256'][:12]}")

    compiled = torch.compile(model)
    vae = AutoencoderKL.from_pretrained(SD_VAE_DEC_REPO, revision=SD_VAE_DEC_REV, use_safetensors=True).to(device).eval().requires_grad_(False)

    # Warmup compile once on batch_size
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = compiled(
            torch.randn((min(args.batch, 250), 4, 32, 32), device=device),
            torch.ones((min(args.batch, 250),), device=device),
            torch.zeros((min(args.batch, 250),), device=device, dtype=torch.long),
            cls_token=torch.randn((min(args.batch, 250), 768), device=device),
            return_proj=False,
        )
    torch.cuda.synchronize()

    samp_dir = work_dir / "samples"
    samp_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []

    try:
        for j in pending:
            jkey = j["key"]
            npy_p = samp_dir / f"{ck_key}_{jkey}.npy"
            grid_p = out_dir / "grids" / f"{ck_key}_{jkey}_grid.png"
            info = sample_and_save_npy(
                compiled_model=compiled,
                vae=vae,
                solver=j["solver"],
                alpha=float(j["alpha"]),
                nfe=int(j["nfe"]),
                start_idx=int(j["start_idx"]),
                n_samples=int(j["n_samples"]),
                batch_size=int(args.batch),
                vae_batch_size=int(args.vae_batch),
                npy_path=npy_p,
                grid_path=grid_p,
                device=device,
            )
            info["stage"] = j["stage"]
            m_res["runs"][jkey] = info
            manifest.append({"key": jkey, "path": str(npy_p)})
            log(
                f"  [{ck_key} {jkey:22s}] N={j['n_samples']} denoise={info['denoise_sec']:5.1f}s "
                f"dec={info['decode_sec']:5.1f}s c_rms={info['c_final_rms']:.2f} gstd={info['grid_pixel_std']:.1f}"
            )
    finally:
        del compiled, model, vae
        gc.collect()
        torch.cuda.empty_cache()

    if manifest:
        log(f"  [adm] Scoring {len(manifest)} configs for {ck_key}...")
        adm_res = run_adm_batch(
            adm_python=args.adm_python,
            adm_batch_script=Path(args.adm_batch_script).resolve(),
            evaluator_py=(Path(args.gd_dir) / "evaluations/evaluator.py").resolve(),
            ref_npz=(Path(args.adm_dir) / "VIRTUAL_imagenet256_labeled.npz").resolve(),
            pb_file=(Path(args.adm_dir) / "classify_image_graph_def.pb").resolve(),
            cache_dir=(Path(args.adm_dir) / "ref_activations").resolve(),
            work_dir=work_dir,
            manifest=manifest,
            out_json=work_dir / f"adm_out_{ck_key}.json",
        )
        for jkey, vals in adm_res.items():
            m_res["runs"][jkey].update(vals)
        for item in manifest:
            Path(item["path"]).unlink(missing_ok=True)

    tmp = res_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(results, indent=2))
    os.replace(tmp, res_path)
    log(f"  [SAVED] {res_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-cpu", action="store_true")
    ap.add_argument("--p210-code-dir", type=str, default="")
    ap.add_argument("--repa-dir", type=str, default="")
    ap.add_argument("--gd-dir", type=str, default="")
    ap.add_argument("--adm-dir", type=str, default="")
    ap.add_argument("--adm-python", type=str, default="")
    ap.add_argument("--adm-batch-script", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="/workspace/p211_phase_a_out")
    ap.add_argument("--work-dir", type=str, default="/workspace/p211_phase_a_work")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--vae-batch", type=int, default=50)
    ap.add_argument("--skip-controls", action="store_true")
    args = ap.parse_args()

    if args.self_test_cpu:
        run_self_test_cpu()
        return

    out_dir = Path(args.out_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "p211_phase_a_results.json"

    if res_path.is_file():
        results = json.loads(res_path.read_text())
    else:
        results = {
            "meta": {
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "noise_seed": NOISE_SEED,
                "cls_noise_seed": CLS_NOISE_SEED,
                "vae": f"{SD_VAE_DEC_REPO}@{SD_VAE_DEC_REV}",
                "screen_indices": [SCREEN_START, SCREEN_START + SCREEN_N - 1],
                "confirm_indices": [CONFIRM_START, CONFIRM_START + CONFIRM_N - 1],
                "ood_note": "REGSiT takes a single scalar timestep t=t_x; alpha!=1 is an out-of-training-distribution intervention with no untrained t_c embedding.",
                "archived_10k_baselines": {
                    "coreg_50k_euler": {"2": 157.13, "3": 126.14, "5": 93.96, "15": 71.12, "250": 65.42},
                    "vreg_io_50k_euler": {"2": 105.44, "3": 75.00, "5": 58.48, "15": 58.30, "250": 61.26},
                    "vreg_io_75k_euler": {"15": 39.68, "250": 47.52},
                    "vreg_sg_50k_euler": {"15": 76.56, "250": 76.26},
                    "coreg_io_sc_50k_euler": {"15": 72.88, "250": 68.64},
                },
            },
            "selection_log": {},
            "checkpoints": {},
        }

    # --- STAGE A1: Disjoint 2K screening at 5 NFE (BEFORE touching 0..9999 confirmatory set!) ---
    def mk_job(stage: str, solver: str, alpha: float, nfe: int, start_idx: int, n_samp: int) -> dict[str, Any]:
        return {
            "stage": stage,
            "key": f"{stage}_{solver}_a{alpha_tag(alpha)}_nfe{nfe}",
            "solver": solver,
            "alpha": alpha,
            "nfe": nfe,
            "start_idx": start_idx,
            "n_samples": n_samp,
        }

    coreg_a1 = (
        [mk_job("s2k", "euler", a, 5, SCREEN_START, SCREEN_N) for a in (0.5, 1.0, 2.0, 4.0)]
        + [mk_job("s2k", "unipc2", a, 5, SCREEN_START, SCREEN_N) for a in (1.0, 2.0, 4.0)]
    )
    vreg_a1 = (
        [mk_job("s2k", "euler", a, 5, SCREEN_START, SCREEN_N) for a in (0.25, 0.5, 1.0, 2.0)]
        + [mk_job("s2k", "unipc2", a, 5, SCREEN_START, SCREEN_N) for a in (0.25, 0.5, 1.0)]
    )

    run_checkpoint_batch("coreg_50k", coreg_a1, args, out_dir, work_dir, results, res_path, keep_ckpt_cache=True)
    run_checkpoint_batch("vreg_io_50k", vreg_a1, args, out_dir, work_dir, results, res_path, keep_ckpt_cache=True)

    # --- Preregistered selection from disjoint 2K screening ONLY ---
    cr = results["checkpoints"]["coreg_50k"]["runs"]
    vr = results["checkpoints"]["vreg_io_50k"]["runs"]

    coreg_accel_best = min((2.0, 4.0), key=lambda a: cr[f"s2k_euler_a{alpha_tag(a)}_nfe5"]["fid"])
    coreg_accel_other = 4.0 if coreg_accel_best == 2.0 else 2.0
    vreg_delay_strongest = max((0.25, 0.5), key=lambda a: vr[f"s2k_euler_a{alpha_tag(a)}_nfe5"]["fid"])
    vreg_delay_other = 0.5 if vreg_delay_strongest == 0.25 else 0.25

    sel = {
        "rule": "Select solely from disjoint s2k (idx 10000..11999) 5-NFE FID before running c10k (idx 0..9999).",
        "coreg_accel_best_euler": coreg_accel_best,
        "coreg_s2k_euler_fids": {str(a): cr[f"s2k_euler_a{alpha_tag(a)}_nfe5"]["fid"] for a in (0.5, 1.0, 2.0, 4.0)},
        "coreg_s2k_unipc2_fids": {str(a): cr[f"s2k_unipc2_a{alpha_tag(a)}_nfe5"]["fid"] for a in (1.0, 2.0, 4.0)},
        "vreg_delay_strongest_euler": vreg_delay_strongest,
        "vreg_s2k_euler_fids": {str(a): vr[f"s2k_euler_a{alpha_tag(a)}_nfe5"]["fid"] for a in (0.25, 0.5, 1.0, 2.0)},
        "vreg_s2k_unipc2_fids": {str(a): vr[f"s2k_unipc2_a{alpha_tag(a)}_nfe5"]["fid"] for a in (0.25, 0.5, 1.0)},
    }
    results["selection_log"] = sel
    res_path.write_text(json.dumps(results, indent=2))
    log(f"PREREGISTERED SELECTION: {json.dumps(sel)}")

    # --- STAGE A2: Independent 10K confirmation (idx 0..9999) ---
    coreg_a2 = (
        [mk_job("c10k", "euler", 1.0, 5, CONFIRM_START, CONFIRM_N)]  # parity vs archived 93.96
        + [mk_job("c10k", "unipc2", 1.0, n, CONFIRM_START, CONFIRM_N) for n in (2, 3, 5)]
        + [mk_job("c10k", "euler", coreg_accel_best, n, CONFIRM_START, CONFIRM_N) for n in (2, 3, 5)]
        + [mk_job("c10k", "unipc2", coreg_accel_best, 5, CONFIRM_START, CONFIRM_N)]
        + [mk_job("c10k", "euler", coreg_accel_other, 5, CONFIRM_START, CONFIRM_N)]
        + [mk_job("c10k", "euler", 0.5, 5, CONFIRM_START, CONFIRM_N)]
    )
    vreg_a2 = (
        [mk_job("c10k", "unipc2", 1.0, n, CONFIRM_START, CONFIRM_N) for n in (2, 3, 5)]
        + [mk_job("c10k", "euler", vreg_delay_strongest, n, CONFIRM_START, CONFIRM_N) for n in (2, 3, 5)]
        + [mk_job("c10k", "unipc2", vreg_delay_strongest, 5, CONFIRM_START, CONFIRM_N)]
        + [mk_job("c10k", "euler", vreg_delay_other, 5, CONFIRM_START, CONFIRM_N)]
        + [mk_job("c10k", "euler", 2.0, 5, CONFIRM_START, CONFIRM_N)]
    )
    run_checkpoint_batch("coreg_50k", coreg_a2, args, out_dir, work_dir, results, res_path)
    run_checkpoint_batch("vreg_io_50k", vreg_a2, args, out_dir, work_dir, results, res_path)

    # --- STAGE A3: Optional informative controls (10K, idx 0..9999) ---
    if not args.skip_controls:
        for ck_key, jobs in [
            ("vreg_io_75k", [mk_job("c10k", "euler", 1.0, n, CONFIRM_START, CONFIRM_N) for n in (2, 3, 5)] + [mk_job("c10k", "unipc2", 1.0, 5, CONFIRM_START, CONFIRM_N)]),
            ("vreg_sg_50k", [mk_job("c10k", "euler", 1.0, 5, CONFIRM_START, CONFIRM_N)]),
            ("coreg_io_sc_50k", [mk_job("c10k", "euler", 1.0, 5, CONFIRM_START, CONFIRM_N)]),
        ]:
            try:
                run_checkpoint_batch(ck_key, jobs, args, out_dir, work_dir, results, res_path)
            except Exception as e:
                log(f"[WARN] Optional control {ck_key} failed: {e}")
                results["checkpoints"].setdefault(ck_key, {})["error"] = str(e)
                res_path.write_text(json.dumps(results, indent=2))

    # Print crisp summary
    log("\n=== P2.11 PHASE A SUMMARY ===")
    for ck_key, mv in results["checkpoints"].items():
        log(f"\n[{mv['label']}]")
        for jkey, r in sorted(mv["runs"].items()):
            log(f"  {jkey:26s} FID={r['fid']:6.2f} sFID={r['sfid']:6.2f} IS={r['is']:5.2f} P={r['precision']:.4f} R={r['recall']:.4f} cRMS={r['c_final_rms']:.2f} ({r['denoise_sec']:.1f}s)")
    p_got = results["checkpoints"]["coreg_50k"]["runs"]["c10k_euler_a1_nfe5"]["fid"]
    log(f"\nParity check CoREG @50K Euler a=1 5 NFE (10K): new={p_got:.4f} vs archived=93.9589 (diff={p_got - 93.9589:+.4f})")
    log("PHASE A DONE!")


if __name__ == "__main__":
    main()
