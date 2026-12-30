#!/usr/bin/env python3
"""Self-contained coupled ODE/SDE samplers with CFG_c, class-CFG, async alpha, and c0_override.

Conventions (exact parity with REPA / REG / P2.11 / P18):
  - t = 1.0: pure Gaussian noise; t = 0.0: clean data.
  - Linear interpolant: x(t) = (1 - t) x_0 + t eps_x, c(s) = (1 - s) c_0 + s eps_c.
  - Mobius clock: s = phi_alpha(t, alpha) = t / (t + alpha * (1 - t)).
  - CFG_c: keep y IDENTICAL, contrast c_t vs eps_c for v_x, keep v_c STRICTLY unguided (c_t branch).
  - class-CFG (cfg_y): contrast y vs NULL_LABEL (1000) keeping c_t identical; guide both v_x and v_c.
  - c0_override (gt_corrupted Oracle & Stage 2C): sets c_t = (1 - s) c0_override + s eps_c
    and physically skips final_linear_cls (compute_v_cls=False).
"""
from __future__ import annotations

import math
from typing import Callable

import torch

from models_fast import NULL_LABEL


def phi_alpha(t: float, alpha: float) -> float:
    # alpha=inf: clean CLS at EVERY step. A large finite alpha (1e6) is not the same: phi(1.0)=1 feeds pure noise at step 1.
    if math.isinf(alpha):
        return 0.0
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return float(t / (t + alpha * (1.0 - t)))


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
        factorial_i *= i + 1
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


def make_guided_vel_fn(model, dev: torch.device, compute_v_cls: bool = True, use_bf16: bool = True):
    """Build velocity closure supporting unguided, CFG_c, class-CFG, and compute_v_cls=False fast path."""
    amp_ok = use_bf16 and dev.type == "cuda"

    def _pair(
        x: torch.Tensor,
        tx: float,
        y: torch.Tensor,
        c: torch.Tensor,
        y_alt: torch.Tensor | None = None,
        c_alt: torch.Tensor | None = None,
        weight: float = 1.0,
        guide_c: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B = x.shape[0]
        if y_alt is None:
            tv = torch.full((B,), float(tx), device=dev, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                vx, vc, _ = model(x.float(), tv, y, cls_token=c.float(), return_proj=False, compute_v_cls=compute_v_cls)
            return vx.float(), (vc.float() if vc is not None else None)
        x_cat = torch.cat([x.float(), x.float()], dim=0)
        c_cat = torch.cat([c.float(), c_alt.float()], dim=0)
        y_cat = torch.cat([y, y_alt], dim=0)
        tv = torch.full((2 * B,), float(tx), device=dev, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
            vx_cat, vc_cat, _ = model(x_cat, tv, y_cat, cls_token=c_cat, return_proj=False, compute_v_cls=compute_v_cls)
        vx_c, vx_u = vx_cat[:B].float(), vx_cat[B:].float()
        vx_g = vx_c + (weight - 1.0) * (vx_c - vx_u)
        if not compute_v_cls or vc_cat is None:
            return vx_g, None
        vc_c, vc_u = vc_cat[:B].float(), vc_cat[B:].float()
        vc_g = (vc_c + (weight - 1.0) * (vc_c - vc_u)) if guide_c else vc_c
        return vx_g, vc_g

    return _pair


def _step_vel(
    vel_pair: Callable,
    x: torch.Tensor,
    tx: float,
    y: torch.Tensor,
    c: torch.Tensor,
    eps_c: torch.Tensor,
    guidance: str,
    weight: float,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    if guidance == "none" or abs(weight - 1.0) < 1e-12:
        vx, vc = vel_pair(x, tx, y, c, y_alt=None, c_alt=None, weight=1.0, guide_c=False)
        return vx, vc, 1
    if guidance == "cfg_c":
        vx, vc = vel_pair(x, tx, y, c, y_alt=y, c_alt=eps_c, weight=weight, guide_c=False)
        return vx, vc, 2
    if guidance == "cfg_y":
        y_null = torch.full_like(y, NULL_LABEL)
        vx, vc = vel_pair(x, tx, y, c, y_alt=y_null, c_alt=c, weight=weight, guide_c=True)
        return vx, vc, 2
    raise ValueError(f"Unknown guidance mode: {guidance}")


@torch.no_grad()
def euler_guided_sample(
    vel_pair: Callable,
    x_init: torch.Tensor,
    c_init: torch.Tensor,
    y: torch.Tensor,
    nfe_steps: int,
    alpha: float = 1.0,
    guidance: str = "none",
    weight: float = 1.0,
    c0_override: torch.Tensor | None = None,
    cfg_tmax: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    x = x_init.to(torch.float64).clone()
    eps_c = c_init.to(torch.float64)
    c = eps_c.clone()
    c0_ov = c0_override.to(torch.float64) if c0_override is not None else None
    tx_grid = torch.linspace(1.0, 0.0, nfe_steps + 1, dtype=torch.float64).tolist()
    tc_grid = [phi_alpha(t, alpha) for t in tx_grid]
    nfe_calls = 0
    for k in range(nfe_steps):
        tx, txn = tx_grid[k], tx_grid[k + 1]
        tc, tcn = tc_grid[k], tc_grid[k + 1]
        if c0_ov is not None:
            c = (1.0 - tc) * c0_ov + tc * eps_c
        vx, vc, used = _step_vel(vel_pair, x, tx, y, c, eps_c, guidance if tx <= cfg_tmax + 1e-9 else "none", weight)
        nfe_calls += used
        x = x + (txn - tx) * vx.to(torch.float64)
        if c0_ov is None:
            assert vc is not None
            c = c + (tcn - tc) * vc.to(torch.float64)
    if c0_ov is not None:
        c = c0_ov
    return x, c, nfe_calls


@torch.no_grad()
def unipc2_guided_sample(
    vel_pair: Callable,
    x_init: torch.Tensor,
    c_init: torch.Tensor,
    y: torch.Tensor,
    nfe_steps: int,
    alpha: float = 1.0,
    guidance: str = "none",
    weight: float = 1.0,
    order: int = 2,
    variant: str = "bh2",
    t_start: float = 1.0 - 1e-3,
    c0_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Coupled UniPC-2 (bh2) with exact NFE accounting, async alpha, CFG_c/class-CFG, and c0_override."""
    assert nfe_steps >= 1 and alpha > 0.0
    x = x_init.to(torch.float64).clone()
    eps_c = c_init.to(torch.float64)
    c = eps_c.clone()
    c0_ov = c0_override.to(torch.float64) if c0_override is not None else None
    t_grid = torch.linspace(t_start, 0.0, nfe_steps + 1, dtype=torch.float64).tolist()
    s_grid = [phi_alpha(t, alpha) for t in t_grid]
    lam_grid = [_log_snr_half_linear(t) for t in t_grid]
    mx_hist: list[torch.Tensor] = []
    mc_hist: list[torch.Tensor] = []
    lam_hist: list[float] = []
    x_prev, c_prev = x, c
    nfe_calls = 0

    def _eval(xc, tx, tc, cc):
        nonlocal nfe_calls
        if c0_ov is not None:
            cc = (1.0 - tc) * c0_ov + tc * eps_c
        vx, vc, used = _step_vel(vel_pair, xc, tx, y, cc, eps_c, guidance, weight)
        nfe_calls += used
        vx64 = vx.to(torch.float64)
        mx = xc - tx * vx64
        if c0_ov is not None:
            return mx, c0_ov
        assert vc is not None
        return mx, cc - tc * vc.to(torch.float64)

    for step in range(nfe_steps):
        t_cur, t_next = t_grid[step], t_grid[step + 1]
        s_cur, s_next = s_grid[step], s_grid[step + 1]
        mx_cur, mc_cur = _eval(x, t_cur, s_cur, c)

        # Correct previous predictor using current eval (skip on very first step)
        if step > 0:
            corr_order = min(order, len(mx_hist))
            rks, R, b, h_phi_1, B_h = _unipc_coeffs(lam_hist[-corr_order:], lam_grid[step], corr_order, variant)
            x = _unipc_update(
                x_prev, mx_hist[-corr_order:], 1.0 - t_cur, t_cur, t_grid[step - 1],
                rks, R, b, h_phi_1, B_h, model_t=mx_cur,
            )
            if c0_ov is None:
                c = _unipc_update(
                    c_prev, mc_hist[-corr_order:], 1.0 - s_cur, s_cur, s_grid[step - 1],
                    rks, R, b, h_phi_1, B_h, model_t=mc_cur,
                )

        mx_hist.append(mx_cur)
        mc_hist.append(mc_cur)
        lam_hist.append(lam_grid[step])
        if len(mx_hist) > order:
            mx_hist = mx_hist[-order:]
            mc_hist = mc_hist[-order:]
            lam_hist = lam_hist[-order:]

        # Final step: exact linear step to t=0 from data prediction
        if step == nfe_steps - 1:
            x = mx_cur
            c = c0_ov if c0_ov is not None else mc_cur
            break

        x_prev, c_prev = x, c
        pred_order = min(order, len(mx_hist))
        # Lower-order final step for stability (standard UniPC)
        if step == nfe_steps - 2:
            pred_order = 1
        rks, R, b, h_phi_1, B_h = _unipc_coeffs(lam_hist[-pred_order:], lam_grid[step + 1], pred_order, variant)
        x = _unipc_update(
            x, mx_hist[-pred_order:], 1.0 - t_next, t_next, t_cur,
            rks, R, b, h_phi_1, B_h, model_t=None,
        )
        if c0_ov is None:
            c = _unipc_update(
                c, mc_hist[-pred_order:], 1.0 - s_next, s_next, s_cur,
                rks, R, b, h_phi_1, B_h, model_t=None,
            )
        else:
            c = (1.0 - s_next) * c0_ov + s_next * eps_c
    return x, c, nfe_calls


def _score_from_vel_linear(v: torch.Tensor, z: torch.Tensor, t: float) -> torch.Tensor:
    """Exact REPA/REG linear-path score: s(z, t) = -(z + (1 - t) * v) / t  (for t > 0)."""
    # For x_t = (1-t)x_0 + t*eps, v = eps - x_0 => eps = x_t + (1-t)v => score = -eps / t.
    if t <= 1e-8:
        return torch.zeros_like(v)
    return -(z + (1.0 - t) * v) / t


@torch.no_grad()
def sde250_guided_async(
    vel_pair: Callable,
    x_init: torch.Tensor,
    c_init: torch.Tensor,
    y: torch.Tensor,
    seed: int,
    alpha: float = 1.0,
    steps: int = 250,
    guidance: str = "none",
    weight: float = 1.0,
    c0_override: torch.Tensor | None = None,
    cfg_tmax: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """REG Euler-Maruyama SDE with time-changed semantic clock s = phi_alpha(t), CFG_c / class-CFG / c0_override.

    Matches REG's official euler_maruyama_sampler (w(t) = 2t, linspace(1.0, 0.04, steps) + [0.0]).
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    ts = torch.cat([torch.linspace(1.0, 0.04, steps, dtype=torch.float64), torch.zeros(1, dtype=torch.float64)]).tolist()
    x = x_init.to(torch.float64).clone()
    eps_c = c_init.to(torch.float64)
    c = eps_c.clone()
    c0_ov = c0_override.to(torch.float64) if c0_override is not None else None
    nfe_calls = 0

    for i in range(steps):
        t, tn = ts[i], ts[i + 1]
        s, sn = phi_alpha(t, alpha), phi_alpha(tn, alpha)
        dt, ds = tn - t, sn - s
        if c0_ov is not None:
            c = (1.0 - s) * c0_ov + s * eps_c
        last = i == steps - 1
        if not last:
            ex = torch.randn_like(x)
            ec = torch.randn_like(c) if c0_ov is None else None
        vx, vc, used = _step_vel(vel_pair, x, t, y, c, eps_c, guidance if t <= cfg_tmax + 1e-9 else "none", weight)
        nfe_calls += used
        vx64 = vx.to(torch.float64)
        wt = 2.0 * t
        dx = vx64 - 0.5 * wt * _score_from_vel_linear(vx64, x, t)
        x = x + dx * dt
        if not last:
            x = x + math.sqrt(wt) * ex * math.sqrt(abs(dt))
        if c0_ov is None:
            assert vc is not None
            vc64 = vc.to(torch.float64)
            ws = 2.0 * s
            dc = vc64 - 0.5 * ws * _score_from_vel_linear(vc64, c, s)
            c = c + dc * ds
            if not last:
                c = c + math.sqrt(ws) * ec * math.sqrt(abs(ds))
    if c0_ov is not None:
        c = c0_ov
    return x, c, nfe_calls
