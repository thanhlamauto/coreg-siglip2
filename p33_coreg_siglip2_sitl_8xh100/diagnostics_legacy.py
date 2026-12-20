#!/usr/bin/env python3
"""P1.9 Stage A Follow-up — Comprehensive Free Colab Diagnostics ($0.00 Paid GPU).

Phases:
  Phase 0: Cryptographic & loadability verification of HF backups (5K common + 7K SC + 7K SC-Noise):
           verifies model, ema, vreg_tail, opt, rng_cpu, rng_cuda, rng_numpy, exact steps, 0 NaN/Inf.
  Part A:  Representation content (layout, color, texture, class + within-class attribute probes)
           under train-fold Z-score and L2 normalization with nested 4-fold CV Ridge + paired
           bootstrap 95% CIs vs Frozen DINO and between CoREG-SC & CoREG-SC-Noise.
  Part B:  Principal-Component information allocation (train-fold-only PCA: Top 8/16/32/64,
           Remaining PCs 65..768, and Full) vs Frozen DINO at identical dimensionalities.
  Part C:  Semantic realizability:
           - C1: One-step semantic FM raw/norm risk & endpoint reconstruction MSE/cosine across
                 t in {0.1, 0.3, 0.5, 0.7, 0.9} (RAW SiT & EMA SiT reported separately).
           - C2: Small-sample multi-step ODE rollout (N=128, 25 Euler steps):
                 (i)  Image-coupled semantic rollout from pure noise -> Model-Realized Utility vs
                      Oracle Utility & realization efficiency + endpoint fidelity.
                 (ii) Free joint ODE rollout from (z_1, c_1) ~ N(0, I) -> generated c_0 scale,
                      effective rank, and MMD^2 vs real encoder manifold.
  Part D:  Generator utilization under causal semantic interventions with identical noise draws:
           Matched, Same-Class Swapped, Different-Class Swapped, and Null (RAW SiT & EMA SiT separate).
"""
from __future__ import annotations

import copy
import gc
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ID = "LamTNguyen/m2-cont-probe-100k-150k"
SD_VAE_REPO = "stabilityai/sd-vae-ft-ema"
SD_VAE_SCALE = 0.18215
SIGMAS = (0.1, 0.3, 0.5, 0.7, 0.9)
RIDGE_ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
CLS_ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)
RMS_EPS = 1e-6


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [p19-diag] {msg}", flush=True)


def ensure_repa_sit(repa_dir: Path) -> Any:
    if not (repa_dir / "models" / "sit.py").is_file():
        repa_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "https://github.com/sihyun-yu/REPA.git", str(repa_dir)], check=True)
        subprocess.run(["git", "-C", str(repa_dir), "checkout", "-q", "67f714503e3892f993844aab088ffc5791c92613"], check=True)
    if str(repa_dir) not in sys.path:
        sys.path.insert(0, str(repa_dir))
    spec = importlib.util.spec_from_file_location("repa_sit", str(repa_dir / "models" / "sit.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["repa_sit"] = mod
    spec.loader.exec_module(mod)
    return mod


def compute_targets(imgs_01: torch.Tensor) -> dict[str, torch.Tensor]:
    lay = F.adaptive_avg_pool2d(imgs_01, (4, 4)).flatten(1).double()
    col = torch.cat([imgs_01.mean(dim=(2, 3)), imgs_01.std(dim=(2, 3))], dim=1).double()
    gray = imgs_01.mean(dim=1, keepdim=True)
    gx = gray[:, :, :, 1:] - gray[:, :, :, :-1]
    gy = gray[:, :, 1:, :] - gray[:, :, :-1, :]
    tex_map = gx[:, :, :-1, :].abs() + gy[:, :, :, :-1].abs()
    tex = F.adaptive_avg_pool2d(tex_map, (4, 4)).flatten(1).double()
    return {"layout": lay, "color": col, "texture": tex}


def make_stratified_folds(y_loc: np.ndarray, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(y_loc)), y_loc)]


def _ridge_fit_pred(Xtr: torch.Tensor, Ytr: torch.Tensor, Xte: torch.Tensor, alpha: float) -> torch.Tensor:
    mx, my = Xtr.mean(0, keepdim=True), Ytr.mean(0, keepdim=True)
    Xc, Yc = Xtr - mx, Ytr - my
    if Xc.shape[1] <= Xc.shape[0]:
        # Primal solve (faster when D <= N, e.g. Top-8/16/32/64 PCs)
        A = Xc.T @ Xc + alpha * torch.eye(Xc.shape[1], dtype=torch.float64)
        W = torch.linalg.solve(A, Xc.T @ Yc)
        return (Xte - mx) @ W + my
    else:
        # Dual solve (faster when D > N, e.g. 768D / 704D)
        K = Xc @ Xc.T + alpha * torch.eye(Xc.shape[0], dtype=torch.float64)
        A = torch.linalg.solve(K, Yc)
        return (Xte - mx) @ (Xc.T @ A) + my


def _r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    denom = (target - target.mean(0, keepdim=True)).pow(2).mean().clamp_min(1e-12)
    return float(1.0 - (pred - target).pow(2).mean() / denom)


def _norm_features(Xtr: torch.Tensor, Xte: torch.Tensor, norm_mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    if norm_mode == "raw":
        return Xtr, Xte
    elif norm_mode == "zscore":
        m = Xtr.mean(0, keepdim=True)
        s = Xtr.std(0, keepdim=True).clamp_min(1e-6)
        return (Xtr - m) / s, (Xte - m) / s
    elif norm_mode == "l2":
        return F.normalize(Xtr, dim=-1), F.normalize(Xte, dim=-1)
    raise ValueError(norm_mode)


def nested_cv_ridge(
    X: torch.Tensor,
    Y: torch.Tensor,
    folds: list[tuple[np.ndarray, np.ndarray]],
    norm_mode: str,
    y_loc: torch.Tensor | None = None,
    within_class_mode: str = "none",  # "none" | "target_only" | "both_xy"
) -> dict[str, Any]:
    """5-fold stratified CV with inner 4-fold nested CV alpha selection.
    Returns fold mean/std AND full out-of-fold predictions & targets for exact paired bootstrap CIs!
    """
    Xd = X.double()
    Yd = Y.double()
    N = len(Xd)
    pred_oof = torch.zeros_like(Yd)
    tgt_oof = torch.zeros_like(Yd)
    fold_r2s: list[float] = []
    chosen_alphas: list[float] = []
    n_cls = int(y_loc.max().item()) + 1 if y_loc is not None else 0

    for tr_np, te_np in folds:
        tr = torch.as_tensor(tr_np, dtype=torch.long)
        te = torch.as_tensor(te_np, dtype=torch.long)
        Xtr_raw, Xte_raw = Xd[tr], Xd[te]
        Ytr_cur, Yte_cur = Yd[tr], Yd[te]

        if within_class_mode != "none":
            assert y_loc is not None
            y_tr, y_te = y_loc[tr], y_loc[te]
            # Fit class means STRICTLY on train fold (zero test leakage!)
            cls_my = torch.stack([Ytr_cur[y_tr == c].mean(0) for c in range(n_cls)], dim=0)
            Ytr_cur = Ytr_cur - cls_my[y_tr]
            Yte_cur = Yte_cur - cls_my[y_te]
            if within_class_mode == "both_xy":
                cls_mx = torch.stack([Xtr_raw[y_tr == c].mean(0) for c in range(n_cls)], dim=0)
                Xtr_raw = Xtr_raw - cls_mx[y_tr]
                Xte_raw = Xte_raw - cls_mx[y_te]

        Xtr, Xte = _norm_features(Xtr_raw, Xte_raw, norm_mode)

        best_a, best_sc = float(RIDGE_ALPHAS[0]), -1e9
        tr_idx = torch.arange(len(Xtr))
        for a in RIDGE_ALPHAS:
            sc_l = []
            for nf in range(4):
                vm = tr_idx % 4 == nf
                tm = ~vm
                p_v = _ridge_fit_pred(Xtr[tm], Ytr_cur[tm], Xtr[vm], float(a))
                sc_l.append(_r2_score(p_v, Ytr_cur[vm]))
            ms = float(np.mean(sc_l))
            if ms > best_sc:
                best_sc, best_a = ms, float(a)

        pred_te = _ridge_fit_pred(Xtr, Ytr_cur, Xte, best_a)
        pred_oof[te] = pred_te
        tgt_oof[te] = Yte_cur
        fold_r2s.append(_r2_score(pred_te, Yte_cur))
        chosen_alphas.append(best_a)

    return {
        "r2_fold_mean": round(float(np.mean(fold_r2s)), 4),
        "r2_fold_std": round(float(np.std(fold_r2s)), 4),
        "r2_oof_global": round(_r2_score(pred_oof, tgt_oof), 4),
        "median_alpha": float(np.median(chosen_alphas)),
        "fold_r2s": [round(x, 4) for x in fold_r2s],
        "_pred_oof": pred_oof,
        "_tgt_oof": tgt_oof,
    }


def nested_cv_class_probe(
    X: torch.Tensor,
    y_loc: torch.Tensor,
    folds: list[tuple[np.ndarray, np.ndarray]],
    norm_mode: str,
) -> dict[str, Any]:
    """5-fold stratified linear class probe (nested CV ridge classifier) with per-sample correctness vector."""
    Xd = X.double()
    n_cls = int(y_loc.max().item()) + 1
    Y_oh = F.one_hot(y_loc.long(), n_cls).double()
    correct_oof = np.zeros(len(Xd), dtype=np.float64)
    fold_accs: list[float] = []
    chosen_alphas: list[float] = []

    for tr_np, te_np in folds:
        tr = torch.as_tensor(tr_np, dtype=torch.long)
        te = torch.as_tensor(te_np, dtype=torch.long)
        Xtr, Xte = _norm_features(Xd[tr], Xd[te], norm_mode)
        Ytr = Y_oh[tr]
        y_tr_l = y_loc[tr]
        best_a, best_ac = float(CLS_ALPHAS[0]), -1.0
        tr_idx = torch.arange(len(Xtr))
        for a in CLS_ALPHAS:
            ac_l = []
            for nf in range(4):
                vm = tr_idx % 4 == nf
                tm = ~vm
                p_v = _ridge_fit_pred(Xtr[tm], Ytr[tm], Xtr[vm], float(a))
                ac_l.append(float((p_v.argmax(-1) == y_tr_l[vm]).float().mean().item()))
            ma = float(np.mean(ac_l))
            if ma > best_ac:
                best_ac, best_a = ma, float(a)
        pred_te = _ridge_fit_pred(Xtr, Ytr, Xte, best_a)
        corr = (pred_te.argmax(-1) == y_loc[te]).float().numpy()
        correct_oof[te_np] = corr
        fold_accs.append(float(corr.mean()) * 100.0)
        chosen_alphas.append(best_a)

    return {
        "acc_pct_mean": round(float(np.mean(fold_accs)), 2),
        "acc_pct_std": round(float(np.std(fold_accs)), 2),
        "median_alpha": float(np.median(chosen_alphas)),
        "fold_accs": [round(x, 2) for x in fold_accs],
        "_correct_oof": correct_oof,
    }


def paired_bootstrap_r2_diff(
    pred_a: torch.Tensor, tgt_a: torch.Tensor, pred_b: torch.Tensor, tgt_b: torch.Tensor, n_boot: int = 2000, seed: int = 123
) -> dict[str, float]:
    """Paired bootstrap CI for R^2(A) - R^2(B) over N identical images."""
    rng = np.random.RandomState(seed)
    err_a = (pred_a - tgt_a).pow(2).mean(dim=1).numpy()
    err_b = (pred_b - tgt_b).pow(2).mean(dim=1).numpy()
    ya = tgt_a.numpy()
    yb = tgt_b.numpy()
    N = len(err_a)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, N, size=N)
        va = np.mean((ya[idx] - ya[idx].mean(axis=0, keepdims=True)) ** 2) + 1e-12
        vb = np.mean((yb[idx] - yb[idx].mean(axis=0, keepdims=True)) ** 2) + 1e-12
        r2_a = 1.0 - err_a[idx].mean() / va
        r2_b = 1.0 - err_b[idx].mean() / vb
        diffs[b] = r2_a - r2_b
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    # Two-sided bootstrap p-value
    p_val = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "diff_mean": round(float(diffs.mean()), 4),
        "diff_se": round(float(diffs.std()), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "p_boot_2sided": round(min(1.0, p_val), 4),
    }


def paired_bootstrap_acc_diff(corr_a: np.ndarray, corr_b: np.ndarray, n_boot: int = 2000, seed: int = 123) -> dict[str, float]:
    rng = np.random.RandomState(seed)
    N = len(corr_a)
    d = (corr_a - corr_b) * 100.0
    idx = rng.randint(0, N, size=(n_boot, N))
    diffs = d[idx].mean(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p_val = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "diff_pct_mean": round(float(d.mean()), 2),
        "diff_pct_se": round(float(diffs.std()), 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
        "p_boot_2sided": round(min(1.0, p_val), 4),
    }


def run_pca_subspace_probes(
    X: torch.Tensor,
    targets: dict[str, torch.Tensor],
    y_loc: torch.Tensor,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Part B: Fit PCA strictly on each train fold; evaluate Top 8/16/32/64, Remaining (65..), Full."""
    Xd = X.double()
    n_cls = int(y_loc.max().item()) + 1
    Y_oh = F.one_hot(y_loc.long(), n_cls).double()
    slices = [
        ("top8", 0, 8),
        ("top16", 0, 16),
        ("top32", 0, 32),
        ("top64", 0, 64),
        ("remaining_65plus", 64, None),
        ("full", 0, None),
    ]
    # Collect fold-wise PCA projections once per fold (strictly zero test leakage!)
    fold_projs: list[dict[str, Any]] = []
    cum_var_folds: dict[str, list[float]] = {name: [] for name, _, _ in slices}

    for tr_np, te_np in folds:
        tr = torch.as_tensor(tr_np, dtype=torch.long)
        te = torch.as_tensor(te_np, dtype=torch.long)
        Xtr, Xte = Xd[tr], Xd[te]
        mx = Xtr.mean(0, keepdim=True)
        Xc_tr, Xc_te = Xtr - mx, Xte - mx
        # Full SVD on train fold ONLY: Xc_tr = U S V^T
        _, S, Vh = torch.linalg.svd(Xc_tr, full_matrices=False)
        eigs = S.pow(2)
        tot_e = float(eigs.sum().item()) + 1e-12
        Z_tr = Xc_tr @ Vh.T  # (N_tr, R)
        Z_te = Xc_te @ Vh.T  # (N_te, R)
        for name, a, b in slices:
            eb = eigs[a:b].sum().item()
            cum_var_folds[name].append(float(eb / tot_e))
        fold_projs.append({"tr": tr, "te": te, "Z_tr": Z_tr, "Z_te": Z_te})

    out: dict[str, Any] = {
        "train_fold_var_frac": {name: round(float(np.mean(v)), 5) for name, v in cum_var_folds.items()},
        "subspaces": {},
    }

    for name, a, b in slices:
        sub_res: dict[str, Any] = {}
        for norm_mode in ("raw", "zscore"):
            m_res: dict[str, Any] = {}
            # 1. Attribute probes (standard + within-class target)
            for tname, Y_t in targets.items():
                for wc_tag, wc_mode in (("", "none"), ("_wc", "target_only")):
                    fold_r2s = []
                    for fp in fold_projs:
                        tr, te = fp["tr"], fp["te"]
                        Ztr_s = fp["Z_tr"][:, a:b]
                        Zte_s = fp["Z_te"][:, a:b]
                        Ytr_c, Yte_c = Y_t[tr], Y_t[te]
                        if wc_mode == "target_only":
                            cls_my = torch.stack([Ytr_c[y_loc[tr] == c].mean(0) for c in range(n_cls)], dim=0)
                            Ytr_c = Ytr_c - cls_my[y_loc[tr]]
                            Yte_c = Yte_c - cls_my[y_loc[te]]
                        Ztr_n, Zte_n = _norm_features(Ztr_s, Zte_s, norm_mode)
                        best_al, best_sc = float(RIDGE_ALPHAS[0]), -1e9
                        tr_idx = torch.arange(len(Ztr_n))
                        for al in RIDGE_ALPHAS:
                            sc_l = []
                            for nf in range(4):
                                vm = tr_idx % 4 == nf
                                tm = ~vm
                                sc_l.append(_r2_score(_ridge_fit_pred(Ztr_n[tm], Ytr_c[tm], Ztr_n[vm], float(al)), Ytr_c[vm]))
                            ms = float(np.mean(sc_l))
                            if ms > best_sc:
                                best_sc, best_al = ms, float(al)
                        p_te = _ridge_fit_pred(Ztr_n, Ytr_c, Zte_n, best_al)
                        fold_r2s.append(_r2_score(p_te, Yte_c))
                    m_res[f"{tname}{wc_tag}_r2"] = {
                        "mean": round(float(np.mean(fold_r2s)), 4),
                        "std": round(float(np.std(fold_r2s)), 4),
                    }
            # 2. Class probe
            fold_accs = []
            for fp in fold_projs:
                tr, te = fp["tr"], fp["te"]
                Ztr_n, Zte_n = _norm_features(fp["Z_tr"][:, a:b], fp["Z_te"][:, a:b], norm_mode)
                Ytr_c = Y_oh[tr]
                best_al, best_ac = float(CLS_ALPHAS[0]), -1.0
                tr_idx = torch.arange(len(Ztr_n))
                for al in CLS_ALPHAS:
                    ac_l = []
                    for nf in range(4):
                        vm = tr_idx % 4 == nf
                        tm = ~vm
                        pv = _ridge_fit_pred(Ztr_n[tm], Ytr_c[tm], Ztr_n[vm], float(al))
                        ac_l.append(float((pv.argmax(-1) == y_loc[tr][vm]).float().mean().item()))
                    ma = float(np.mean(ac_l))
                    if ma > best_ac:
                        best_ac, best_al = ma, float(al)
                p_te = _ridge_fit_pred(Ztr_n, Ytr_c, Zte_n, best_al)
                fold_accs.append(float((p_te.argmax(-1) == y_loc[te]).float().mean().item()) * 100.0)
            m_res["class_acc_pct"] = {"mean": round(float(np.mean(fold_accs)), 2), "std": round(float(np.std(fold_accs)), 2)}
            sub_res[norm_mode] = m_res
        out["subspaces"][name] = sub_res
    return out


def compute_mmd2_rbf(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Multi-scale RBF MMD^2 between two representation sets X, Y (normalized by median pairwise distance)."""
    Xd, Yd = X.double(), Y.double()
    d_xx = torch.cdist(Xd, Xd).pow(2)
    d_yy = torch.cdist(Yd, Yd).pow(2)
    d_xy = torch.cdist(Xd, Yd).pow(2)
    med = float(torch.median(d_yy[d_yy > 0]).item())
    if med <= 1e-12:
        med = 1.0
    mmd2 = 0.0
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
        bw = med * scale
        Kxx = torch.exp(-d_xx / (2.0 * bw))
        Kyy = torch.exp(-d_yy / (2.0 * bw))
        Kxy = torch.exp(-d_xy / (2.0 * bw))
        n, m = len(Xd), len(Yd)
        term_xx = (Kxx.sum() - Kxx.diag().sum()) / max(n * (n - 1), 1)
        term_yy = (Kyy.sum() - Kyy.diag().sum()) / max(m * (m - 1), 1)
        term_xy = Kxy.mean()
        mmd2 += float((term_xx + term_yy - 2.0 * term_xy).item())
    return round(mmd2 / 5.0, 6)


@torch.no_grad()
def eval_part_c_and_d_for_net(
    net: nn.Module,
    z0_all: torch.Tensor,
    y_in1k: torch.Tensor,
    c0_all: torch.Tensor,
    eps_z_all: torch.Tensor,
    eps_c_all: torch.Tensor,
    perm_same: torch.Tensor,
    perm_diff: torch.Tensor,
    dev: torch.device,
    rollout_n: int = 128,
    rollout_steps: int = 25,
) -> dict[str, Any]:
    """Runs Part C1 (one-step semantic realizability), Part C2 (25-step rollouts), and Part D (causal utilization)."""
    net.eval()
    N = len(z0_all)
    bs = 100

    # ---- PART C1 & PART D (same fixed noise draws across all interventions & noise levels!) ----
    c1_by_t: dict[str, dict[str, float]] = {}
    d_by_t: dict[str, dict[str, float]] = {}

    c0_same = c0_all[perm_same]
    c0_diff = c0_all[perm_diff]

    for sig in SIGMAS:
        tot_matched = tot_same = tot_diff = tot_null = 0.0
        tot_sem_mse = tot_sem_tgt = tot_c0_mse = tot_c0_sq = 0.0
        cos_list: list[torch.Tensor] = []

        for b0 in range(0, N, bs):
            b1 = min(b0 + bs, N)
            z0 = z0_all[b0:b1].to(dev)
            ez = eps_z_all[b0:b1].to(dev)
            yb = y_in1k[b0:b1].to(dev)
            ec = eps_c_all[b0:b1].to(dev)
            c0 = c0_all[b0:b1].to(dev)
            cs = c0_same[b0:b1].to(dev)
            cd = c0_diff[b0:b1].to(dev)

            zt = (1.0 - sig) * z0 + sig * ez
            vz_tgt = ez - z0
            vc_tgt = ec - c0
            tt = torch.full((b1 - b0,), sig, device=dev, dtype=torch.float32)

            ct_match = (1.0 - sig) * c0 + sig * ec
            ct_same = (1.0 - sig) * cs + sig * ec
            ct_diff = (1.0 - sig) * cd + sig * ec
            ct_null = ec

            with torch.autocast("cuda", dtype=torch.bfloat16):
                vz_m, vc_m, _ = net(zt, tt, yb, cls_token=ct_match, return_proj=False)
                vz_s, _, _ = net(zt, tt, yb, cls_token=ct_same, return_proj=False)
                vz_d, _, _ = net(zt, tt, yb, cls_token=ct_diff, return_proj=False)
                vz_n, _, _ = net(zt, tt, yb, cls_token=ct_null, return_proj=False)

            nb = float(b1 - b0)
            tot_matched += float(((vz_m.float() - vz_tgt) ** 2).mean().item()) * nb
            tot_same += float(((vz_s.float() - vz_tgt) ** 2).mean().item()) * nb
            tot_diff += float(((vz_d.float() - vz_tgt) ** 2).mean().item()) * nb
            tot_null += float(((vz_n.float() - vz_tgt) ** 2).mean().item()) * nb

            vc_f = vc_m.float()
            tot_sem_mse += float(((vc_f - vc_tgt) ** 2).mean().item()) * nb
            tot_sem_tgt += float((vc_tgt ** 2).mean().item()) * nb
            c0_hat = ct_match - sig * vc_f
            tot_c0_mse += float(((c0_hat - c0) ** 2).mean().item()) * nb
            tot_c0_sq += float((c0 ** 2).mean().item()) * nb
            cos_list.append(F.cosine_similarity(c0_hat, c0, dim=-1).cpu())

        rm, rs, rd, rn = tot_matched / N, tot_same / N, tot_diff / N, tot_null / N
        sem_mse = tot_sem_mse / N
        sem_norm = tot_sem_mse / max(tot_sem_tgt, 1e-12)
        c0_mse = tot_c0_mse / N
        c0_norm = tot_c0_mse / max(tot_c0_sq, 1e-12)
        c0_cos = float(torch.cat(cos_list).mean().item())

        tag = f"s{sig:.1f}"
        c1_by_t[tag] = {
            "sem_fm_raw_mse": round(sem_mse, 5),
            "sem_fm_norm_risk": round(sem_norm, 5),
            "c0_recon_raw_mse": round(c0_mse, 5),
            "c0_recon_norm_mse": round(c0_norm, 5),
            "c0_recon_cosine": round(c0_cos, 5),
        }
        d_by_t[tag] = {
            "r_matched": round(rm, 5),
            "r_same_class_swap": round(rs, 5),
            "r_diff_class_swap": round(rd, 5),
            "r_null": round(rn, 5),
            "oracle_utility": round(rn - rm, 5),
            "instance_specificity_gap": round(rs - rm, 5),
            "class_swap_penalty": round(rd - rs, 5),
            "same_swap_vs_null": round(rs - rn, 5),
            "diff_swap_vs_null": round(rd - rn, 5),
        }

    c1_mean = {k: round(float(np.mean([c1_by_t[f"s{s:.1f}"][k] for s in SIGMAS])), 5) for k in c1_by_t["s0.5"]}
    d_mean = {k: round(float(np.mean([d_by_t[f"s{s:.1f}"][k] for s in SIGMAS])), 5) for k in d_by_t["s0.5"]}

    # ---- PART C2: Small-Sample 25-Step Multi-Step ODE Rollout (N=128) ----
    # Balanced 128-image subset across all 10 Imagenette classes
    sub_idx = torch.linspace(0, N - 1, rollout_n).round().long()
    z0_r = z0_all[sub_idx].to(dev)
    y_r = y_in1k[sub_idx].to(dev)
    c0_r = c0_all[sub_idx].to(dev)
    ez_r = eps_z_all[sub_idx].to(dev)
    ec_r = eps_c_all[sub_idx].to(dev)
    vz_tgt_r = ez_r - z0_r

    t_grid = torch.linspace(1.0, 0.0, rollout_steps + 1, dtype=torch.float64)
    # Evaluation checkpoints along rollout closest to {0.9, 0.7, 0.5, 0.3, 0.1}
    eval_t_targets = {0.9, 0.7, 0.5, 0.3, 0.1}
    eval_step_map = {}
    for target_t in eval_t_targets:
        k_best = int(torch.argmin((t_grid[:-1] - target_t).abs()).item())
        eval_step_map[k_best] = f"t{float(t_grid[k_best]):.2f}"

    # C2(i): Image-coupled semantic rollout from pure noise c_1 = eps_c (ZERO oracle semantic info!)
    c_roll = ec_r.to(torch.float64).clone()
    coupled_steps_res: dict[str, dict[str, float]] = {}
    for k, (tc, tn) in enumerate(zip(t_grid[:-1], t_grid[1:])):
        dt = float(tn - tc)
        tf = float(tc)
        zt_cur = (1.0 - tf) * z0_r + tf * ez_r
        tt = torch.full((rollout_n,), tf, device=dev, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vz_roll, vc_roll, _ = net(zt_cur, tt, y_r, cls_token=c_roll.float(), return_proj=False)
        if k in eval_step_map:
            ct_orc = (1.0 - tf) * c0_r + tf * ec_r
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vz_orc, _, _ = net(zt_cur, tt, y_r, cls_token=ct_orc, return_proj=False)
                vz_nul, _, _ = net(zt_cur, tt, y_r, cls_token=ec_r, return_proj=False)
            r_real = float(((vz_roll.float() - vz_tgt_r) ** 2).mean().item())
            r_orc = float(((vz_orc.float() - vz_tgt_r) ** 2).mean().item())
            r_nul = float(((vz_nul.float() - vz_tgt_r) ** 2).mean().item())
            c_hat_cur = c_roll.float() - tf * vc_roll.float()
            coupled_steps_res[eval_step_map[k]] = {
                "r_oracle": round(r_orc, 5),
                "r_realized": round(r_real, 5),
                "r_null": round(r_nul, 5),
                "oracle_utility": round(r_nul - r_orc, 5),
                "realized_utility": round(r_nul - r_real, 5),
                "realization_efficiency": round((r_nul - r_real) / max(abs(r_nul - r_orc), 1e-6), 4),
                "c_hat_cosine": round(float(F.cosine_similarity(c_hat_cur, c0_r, dim=-1).mean().item()), 5),
            }
        c_roll = c_roll + dt * vc_roll.to(torch.float64)

    c_roll_0 = c_roll.float()
    c0_r_sq = float((c0_r ** 2).mean().item())
    roll_c0_mse = float(((c_roll_0 - c0_r) ** 2).mean().item())
    roll_c0_cos = float(F.cosine_similarity(c_roll_0, c0_r, dim=-1).mean().item())
    roll_c0_rms = float(c_roll_0.pow(2).mean(dim=-1).sqrt().mean().item())
    real_c0_rms = float(c0_r.pow(2).mean(dim=-1).sqrt().mean().item())
    mean_orc_u = float(np.mean([v["oracle_utility"] for v in coupled_steps_res.values()]))
    mean_real_u = float(np.mean([v["realized_utility"] for v in coupled_steps_res.values()]))

    # C2(ii): Free joint ODE rollout from pure noise (z_1, c_1) ~ N(0, I) (exact inference dynamics!)
    z_gen = ez_r.to(torch.float64).clone()
    c_gen = ec_r.to(torch.float64).clone()
    for tc, tn in zip(t_grid[:-1], t_grid[1:]):
        dt = float(tn - tc)
        tt = torch.full((rollout_n,), float(tc), device=dev, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vz_g, vc_g, _ = net(z_gen.float(), tt, y_r, cls_token=c_gen.float(), return_proj=False)
        z_gen = z_gen + dt * vz_g.to(torch.float64)
        c_gen = c_gen + dt * vc_g.to(torch.float64)

    c_gen_0 = c_gen.float().cpu()
    c0_r_cpu = c0_r.cpu()
    z_gen_0 = z_gen.float().cpu()
    # Effective rank of generated c_0 vs real c_0
    def _erank(X: torch.Tensor) -> tuple[float, float]:
        xc = X.double() - X.double().mean(0, keepdim=True)
        e = torch.linalg.svdvals(xc).pow(2)
        p = e / e.sum().clamp_min(1e-30)
        pnz = p[p > 1e-12]
        return round(float((e.sum().pow(2) / e.pow(2).sum().clamp_min(1e-30)).item()), 2), round(float(torch.exp(-(pnz * pnz.log()).sum()).item()), 2)

    gen_pr, gen_ent = _erank(c_gen_0)
    real_pr, real_ent = _erank(c0_r_cpu)
    gen_mmd2 = compute_mmd2_rbf(c_gen_0, c0_r_cpu)

    return {
        "part_c1_onestep_by_t": c1_by_t,
        "part_c1_onestep_mean": c1_mean,
        "part_c2_coupled_rollout": {
            "n_samples": rollout_n,
            "n_euler_steps": rollout_steps,
            "by_t": coupled_steps_res,
            "mean_oracle_utility": round(mean_orc_u, 5),
            "mean_realized_utility": round(mean_real_u, 5),
            "mean_realization_efficiency": round(mean_real_u / max(abs(mean_orc_u), 1e-6), 4),
            "endpoint_raw_mse": round(roll_c0_mse, 5),
            "endpoint_norm_mse": round(roll_c0_mse / max(c0_r_sq, 1e-12), 5),
            "endpoint_cosine": round(roll_c0_cos, 5),
            "endpoint_rms": round(roll_c0_rms, 5),
            "real_c0_rms": round(real_c0_rms, 5),
            "endpoint_rms_ratio": round(roll_c0_rms / max(real_c0_rms, 1e-12), 4),
        },
        "part_c2_free_joint_rollout": {
            "n_samples": rollout_n,
            "n_euler_steps": rollout_steps,
            "gen_c0_rms": round(float(c_gen_0.pow(2).mean(dim=-1).sqrt().mean().item()), 5),
            "real_c0_rms": round(real_c0_rms, 5),
            "gen_c0_rms_ratio": round(float(c_gen_0.pow(2).mean(dim=-1).sqrt().mean().item()) / max(real_c0_rms, 1e-12), 4),
            "gen_c0_erank_part": gen_pr,
            "gen_c0_erank_ent": gen_ent,
            "real_c0_erank_part": real_pr,
            "real_c0_erank_ent": real_ent,
            "gen_vs_real_c0_mmd2_rbf": gen_mmd2,
            "gen_z0_std": round(float(z_gen_0.std().item()), 4),
            "gen_all_finite": bool(torch.isfinite(c_gen_0).all() and torch.isfinite(z_gen_0).all()),
        },
        "part_d_utilization_by_t": d_by_t,
        "part_d_utilization_mean": d_mean,
    }

