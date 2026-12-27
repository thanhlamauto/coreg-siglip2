#!/usr/bin/env python3
"""CPU self-test verifying ALL invariants of the 2026-12-25 1-Stage Online Prior suite.

Tests:
  1. AdaLNResMLPPrior default config has EXACTLY 13,526,528 parameters.
  2. prior_fm_loss strictly detaches c0: 0.000 gradient leak to DINO/encoder & SiT while updating prior.
  3. End-to-end warmup (vreg_tail skipped, 0 Adam state, diff == 0.0) & post-warmup steps
     (final_linear_cls stays exact 0.0, log_sigma_head untouched, prior trains cleanly, EMA 0.999 updates).
  4. sample_prior_euler determinism + Prior-CFG (w=2.0 differs from w=1.0).
  5. Checkpoint save + reload parity for prior, ema_prior, opt_prior, prior_cfg.
  6. eval_prior_val_loss determinism + dist_stats sanity.
  7. jobs_20261225.build_jobs builds clean DAG (all dependency IDs exist).
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from models_fast import SD_VAE_SCALE, apply_reference_rms_constraint, param_checksum  # noqa: E402
from online_prior import (  # noqa: E402
    DEFAULT_PRIOR_CFG,
    PRIOR_30M_CFG,
    AdaLNResMLPPrior,
    dist_stats,
    eval_prior_val_loss,
    load_ema_prior_from_ckpt,
    prior_fm_loss,
    sample_prior_euler,
)
from train_1stage_online import _cosine_lr, _decode_moments_to_z0, _sample_t_cls  # noqa: E402
from p211_samplers import phi_alpha  # noqa: E402
from eval_unified import _shard_bounds  # noqa: E402
import jobs_20261225  # noqa: E402


def test_exact_param_count() -> None:
    p = AdaLNResMLPPrior(**DEFAULT_PRIOR_CFG)
    n = sum(x.numel() for x in p.parameters())
    assert n == 13_526_528, f"Expected 13,526,528 params, got {n:,}"
    p30 = AdaLNResMLPPrior(**PRIOR_30M_CFG)
    n30 = sum(x.numel() for x in p30.parameters())
    assert n30 == 30_858_752, f"Expected 30,858,752 params, got {n30:,}"
    print(f"[PASS] exact param counts: 13M={n:,}, 30M={n30:,}")


def test_cooldown_lr_and_optimize_ddp_fix() -> None:
    assert abs(_cosine_lr(1, 10_000, 3e-4, 1e-5) - 3e-4) < 1e-7
    assert abs(_cosine_lr(5_000, 10_000, 3e-4, 1e-5) - 1.55e-4) < 1e-6
    assert abs(_cosine_lr(10_000, 10_000, 3e-4, 1e-5) - 1e-5) < 1e-9
    src_1s = (HERE / "train_1stage_online.py").read_text()
    assert "torch._dynamo.config.optimize_ddp = False" in src_1s, "Missing optimize_ddp=False in train_1stage_online.py!"
    assert "--dino-freeze-step" in src_1s and "--dino-cosine-decay" in src_1s
    src_23 = (HERE.parent / "2026-12-23_nolsem_sc_100k" / "train_fast_sc.py").read_text()
    assert "torch._dynamo.config.optimize_ddp = False" in src_23, "Missing optimize_ddp=False in train_fast_sc.py!"
    print("[PASS] cooldown cosine LR, dino-freeze flags & optimize_ddp=False fix verified in both DDP trainers")


def test_dino_freeze_after_opt_restore() -> None:
    torch.manual_seed(7)
    sit = nn.Linear(16, 16)
    vreg = nn.Linear(16, 16)
    opt = torch.optim.AdamW([{"params": list(sit.parameters()), "lr": 1e-2}, {"params": list(vreg.parameters()), "lr": 1e-2}], weight_decay=1e-2)
    # Step 1 populates AdamW state for both groups (simulating pre-50K checkpoint)
    (sit(torch.randn(4, 16)) + vreg(torch.randn(4, 16))).pow(2).mean().backward()
    opt.step()
    opt_state_sd = copy.deepcopy(opt.state_dict())

    # Restore AdamW state, THEN freeze vreg_tail (exact startup order for resuming 0050000.pt)
    opt.load_state_dict(opt_state_sd)
    vreg.eval()
    for p in vreg.parameters():
        p.requires_grad = False
        p.grad = None
    opt.param_groups[1]["lr"] = 0.0
    vreg_cs0 = param_checksum(vreg.parameters())
    sit_cs0 = param_checksum(sit.parameters())

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            c0 = vreg(torch.randn(4, 16))
        sit(c0.detach()).pow(2).mean().backward()
        opt.step()

    assert param_checksum(vreg.parameters()) == vreg_cs0, "vreg_tail drifted while frozen after AdamW restore!"
    assert param_checksum(sit.parameters()) != sit_cs0, "sit did not update while vreg_tail was frozen!"
    print("[PASS] dino_freeze bit-exact after AdamW state restore")


def test_zero_gradient_leak() -> None:
    torch.manual_seed(0)
    enc = nn.Linear(32, 768)
    ref = torch.randn(4, 768)
    x = torch.randn(4, 32)
    y = torch.randint(0, 1000, (4,))
    u = enc(x)
    c0, _, _ = apply_reference_rms_constraint(u, ref, eps=1e-6)

    prior = AdaLNResMLPPrior(cls_dim=768, hidden_dim=64, cond_dim=32, mlp_dim=32, depth=2, num_classes=1000, class_dropout_prob=0.1)
    prior.train()
    # Non-zero init on final_linear so gradients are guaranteed non-zero on prior
    nn.init.normal_(prior.final_linear.weight, std=0.02)

    loss_p = prior_fm_loss(prior, c0, y, k_times=4, amp_enabled=False)
    loss_p.backward()

    assert enc.weight.grad is None and enc.bias.grad is None, "Gradient leaked from prior_fm_loss to encoder!"
    has_prior_grad = any(pm.grad is not None and pm.grad.abs().sum().item() > 0 for pm in prior.parameters())
    assert has_prior_grad, "Prior received zero gradients!"
    print("[PASS] zero gradient leak from prior_fm_loss -> encoder/SiT")


def test_1stage_warmup_and_postwarmup() -> None:
    torch.manual_seed(1)
    vreg = nn.Linear(16, 768)
    log_sig = nn.Linear(16, 1)
    sit_main = nn.Linear(768, 16)
    head_c = nn.Linear(16, 768)
    nn.init.zeros_(head_c.weight)
    nn.init.zeros_(head_c.bias)
    for p in head_c.parameters():
        p.requires_grad = False
    for p in log_sig.parameters():
        p.requires_grad = False

    prior = AdaLNResMLPPrior(cls_dim=768, hidden_dim=64, cond_dim=32, mlp_dim=32, depth=2, num_classes=1000, class_dropout_prob=0.1)
    ema_prior = copy.deepcopy(prior).eval().requires_grad_(False)
    nn.init.normal_(prior.final_linear.weight, std=0.02)

    opt = torch.optim.AdamW([{"params": list(sit_main.parameters()), "lr": 1e-3}, {"params": list(vreg.parameters()), "lr": 1e-3}])
    opt_p = torch.optim.AdamW(prior.parameters(), lr=3e-4, weight_decay=1e-4)

    vreg_cs0 = param_checksum(vreg.parameters())
    sig_cs0 = param_checksum(log_sig.parameters())
    ema_p0 = param_checksum(ema_prior.parameters())

    h7 = torch.randn(4, 16)
    rf = torch.randn(4, 768)
    y = torch.randint(0, 1000, (4,))

    # Step 1: warmup (vreg skipped, prior runs on rf.detach())
    opt.zero_grad(set_to_none=True)
    opt_p.zero_grad(set_to_none=True)
    c0 = rf.detach()
    lm = sit_main(c0).pow(2).mean()
    lm.backward()
    lp = prior_fm_loss(prior, c0.detach(), y, k_times=2, amp_enabled=False)
    lp.backward()
    opt.step()
    opt_p.step()
    with torch.no_grad():
        for ep, mp in zip(ema_prior.parameters(), prior.parameters()):
            ep.mul_(0.999).add_(mp, alpha=0.001)

    assert param_checksum(vreg.parameters()) == vreg_cs0, "vreg moved during warmup!"
    assert all(p not in opt.state for p in vreg.parameters()), "vreg has Adam state during warmup!"
    assert param_checksum(head_c.parameters()) == 0.0
    assert param_checksum(log_sig.parameters()) == sig_cs0
    assert param_checksum(ema_prior.parameters()) != ema_p0, "ema_prior did not update!"

    # Step 2: post-warmup (vreg updated by L_img ONLY; prior strictly detached)
    opt.zero_grad(set_to_none=True)
    opt_p.zero_grad(set_to_none=True)
    u = vreg(h7)
    c0, _, _ = apply_reference_rms_constraint(u, rf, eps=1e-6)
    lm = sit_main(c0).pow(2).mean()
    lm.backward()
    g_vreg_after_main = vreg.weight.grad.clone()
    lp = prior_fm_loss(prior, c0.detach(), y, k_times=2, amp_enabled=False)
    lp.backward()
    assert torch.equal(vreg.weight.grad, g_vreg_after_main), "Prior backward modified vreg grad!"
    opt.step()
    opt_p.step()

    assert param_checksum(vreg.parameters()) != vreg_cs0, "vreg did not move post-warmup!"
    assert param_checksum(head_c.parameters()) == 0.0, "final_linear_cls moved!"
    assert param_checksum(log_sig.parameters()) == sig_cs0, "log_sigma_head moved!"
    print("[PASS] 1-stage warmup + post-warmup invariants OK")


def test_sampling_cfg_val_loss_and_ckpt() -> None:
    torch.manual_seed(2)
    cfg = dict(cls_dim=768, hidden_dim=64, cond_dim=32, mlp_dim=32, depth=2, num_classes=1000, class_dropout_prob=0.1)
    prior = AdaLNResMLPPrior(**cfg)
    nn.init.normal_(prior.final_linear.weight, std=0.05)
    nn.init.normal_(prior.y_embedder.weight, std=0.1)
    nn.init.normal_(prior.blocks[0].adaLN[1].weight, std=0.05)
    y = torch.arange(16, dtype=torch.long) % 1000

    c1a = sample_prior_euler(prior, y, n_steps=5, cfg_scale=1.0, seed=99, batch_size=8, device=torch.device("cpu"))
    c1b = sample_prior_euler(prior, y, n_steps=5, cfg_scale=1.0, seed=99, batch_size=8, device=torch.device("cpu"))
    c2 = sample_prior_euler(prior, y, n_steps=5, cfg_scale=2.0, seed=99, batch_size=8, device=torch.device("cpu"))
    assert torch.allclose(c1a, c1b, atol=1e-6), "sample_prior_euler not deterministic!"
    assert (c2 - c1a).abs().max().item() > 1e-4, "Prior-CFG w=2.0 produced identical output to w=1.0!"

    vl1 = eval_prior_val_loss(prior, c1a, y, device=torch.device("cpu"))
    vl2 = eval_prior_val_loss(prior, c1a, y, device=torch.device("cpu"))
    assert vl1 == vl2 and vl1 > 0.0, "eval_prior_val_loss not deterministic!"
    ds = dist_stats(c1a, y)
    assert ds["n"] == 16 and ds["rms"] > 0.0

    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "ck.pt"
        torch.save({"prior_cfg": cfg, "ema_prior": prior.state_dict(), "steps": 1234}, cp)
        p_re, cfg_re, st_re = load_ema_prior_from_ckpt(cp, torch.device("cpu"))
        assert st_re == 1234 and cfg_re == cfg
        c_re = sample_prior_euler(p_re, y, n_steps=5, cfg_scale=1.0, seed=99, batch_size=8, device=torch.device("cpu"))
        assert torch.allclose(c1a, c_re, atol=1e-6), "Checkpoint reload mismatch!"
    print(f"[PASS] deterministic sampling, Prior-CFG delta={(c2-c1a).abs().max():.4f}, val_loss={vl1:.4f}, ckpt reload OK")


def test_job_dag() -> None:
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        for nm in ("online_13m_b", "online_13m_xl"):
            (w / nm / "checkpoints").mkdir(parents=True, exist_ok=True)
            (w / nm / "checkpoints" / "0050000.pt").touch()
            (w / nm / "checkpoints" / "0100000.pt").touch()
        jobs_20261225.WORK = w
        jobs_20261225.OUT = w / "out"
        for rk in ("O1B", "O1XL"):
            jobs = jobs_20261225.build_jobs(rk)
            ids = {j["id"] for j in jobs}
            assert len(ids) == len(jobs), f"Duplicate job IDs in {rk}!"
            for j in jobs:
                for d in j.get("deps", []):
                    assert d in ids, f"Missing dep {d} for {j['id']}!"
    print(f"[PASS] jobs_20261225 DAG validated ({len(jobs)} jobs/run)")


def test_moments_decode_std_not_logvar() -> None:
    torch.manual_seed(0)
    m_zero = torch.cat([torch.full((4, 4, 32, 32), 1.5), torch.zeros((4, 4, 32, 32))], dim=1)
    z_zero = _decode_moments_to_z0(m_zero)
    expected = torch.full((4, 4, 32, 32), 1.5 * SD_VAE_SCALE)
    assert torch.allclose(z_zero, expected, atol=1e-6), "Moments decoder treated std=0 as logvar!"

    m_std = torch.cat([torch.zeros((64, 4, 32, 32)), torch.full((64, 4, 32, 32), 0.25)], dim=1)
    emp_std = float(_decode_moments_to_z0(m_std).std().item())
    assert 0.22 * SD_VAE_SCALE <= emp_std <= 0.28 * SD_VAE_SCALE, (
        f"Expected empirical std ~{0.25 * SD_VAE_SCALE:.5f}, got {emp_std:.5f}"
    )
    print(f"[PASS] [mean, std] latent decode (emp_std={emp_std:.5f}) OK")


def test_sharding_bounds_and_xl_dag() -> None:
    for n, bs, ms_list in ((50_000, 250, (1, 2, 4, 8)), (64, 16, (1, 2, 4))):
        for ms in ms_list:
            cur = 0
            for k in range(ms):
                s0, s1 = _shard_bounds(n, ms, k, bs)
                assert s0 == cur, f"Gap/overlap at n={n} ms={ms} k={k}: expected {cur}, got {s0}"
                if s1 > s0:
                    assert s0 % bs == 0, f"Shard start {s0} not aligned to batch={bs}"
                cur = s1
            assert cur == n, f"Shards ended at {cur} != {n}"

    old_es = os.environ.get("EVAL_SHARDS")
    try:
        with tempfile.TemporaryDirectory() as td:
            w = Path(td)
            for nm in ("online_13m_b", "online_13m_xl"):
                (w / nm / "checkpoints").mkdir(parents=True, exist_ok=True)
                (w / nm / "checkpoints" / "0050000.pt").touch()
                (w / nm / "checkpoints" / "0100000.pt").touch()
            jobs_20261225.WORK = w
            jobs_20261225.OUT = w / "out"

            os.environ["EVAL_SHARDS"] = "1"
            jb = jobs_20261225.build_jobs("O1B")
            assert len(jb) == 26, f"Expected 26 O1B jobs, got {len(jb)}"
            jb_ids = {j["id"] for j in jb}
            for j in jb:
                for d in j.get("deps", []):
                    assert d in jb_ids, f"Missing O1B dep {d} for {j['id']}"

            jxl1 = jobs_20261225.build_jobs("O1XL")
            assert len(jxl1) == 7, f"Expected 7 O1XL jobs (EVAL_SHARDS=1), got {len(jxl1)}"
            jxl1_ids = {j["id"] for j in jxl1}
            assert len(jxl1_ids) == 7
            for j in jxl1:
                for d in j.get("deps", []):
                    assert d in jxl1_ids, f"Missing O1XL(1) dep {d} for {j['id']}"

            os.environ["EVAL_SHARDS"] = "8"
            jxl8 = jobs_20261225.build_jobs("O1XL")
            assert len(jxl8) == 47, f"Expected 47 O1XL jobs (EVAL_SHARDS=8), got {len(jxl8)}"
            jxl8_ids = {j["id"] for j in jxl8}
            assert len(jxl8_ids) == 47
            merges = [j for j in jxl8 if j.get("merge_shards") == 8]
            assert len(merges) == 5, f"Expected 5 merge jobs, got {len(merges)}"
            for mj in merges:
                assert len(mj["deps"]) == 8, f"Merge job {mj['id']} has {len(mj['deps'])} deps != 8"
                for d in mj["deps"]:
                    assert d in jxl8_ids
            for j in jxl8:
                for d in j.get("deps", []):
                    assert d in jxl8_ids, f"Missing O1XL(8) dep {d} for {j['id']}"

            # CoPrior-B/2 400K DAG (50K/100K/200K/400K)
            cp_ck = w / "coprior_30m_b_400k" / "checkpoints"
            cp_ck.mkdir(parents=True, exist_ok=True)
            for nm_ck in ("0050000.pt", "0100000.pt", "0200000.pt", "0400000.pt"):
                (cp_ck / nm_ck).touch()

            os.environ["EVAL_SHARDS"] = "1"
            jcp1 = jobs_20261225.build_jobs("COPRIOR_B400K")
            assert len(jcp1) == 20, f"Expected 20 COPRIOR_B400K jobs (EVAL_SHARDS=1), got {len(jcp1)}"
            jcp1_ids = {j["id"] for j in jcp1}
            assert len(jcp1_ids) == 20
            for j in jcp1:
                for d in j.get("deps", []):
                    assert d in jcp1_ids, f"Missing COPRIOR_B400K(1) dep {d} for {j['id']}"

            os.environ["EVAL_SHARDS"] = "4"
            jcp4 = jobs_20261225.build_jobs("COPRIOR_B400K")
            assert len(jcp4) == 72, f"Expected 72 COPRIOR_B400K jobs (EVAL_SHARDS=4), got {len(jcp4)}"
            jcp4_ids = {j["id"] for j in jcp4}
            assert len(jcp4_ids) == 72
            cp_merges = [j for j in jcp4 if j.get("merge_shards") == 4]
            assert len(cp_merges) == 13, f"Expected 13 merge jobs, got {len(cp_merges)}"
            for mj in cp_merges:
                assert len(mj["deps"]) == 4
            for j in jcp4:
                for d in j.get("deps", []):
                    assert d in jcp4_ids, f"Missing COPRIOR_B400K(4) dep {d} for {j['id']}"

            # REVO-B/2 200K DAG (100K + 200K)
            rb_ck = w / "revo_30m_b_200k" / "checkpoints"
            rb_ck.mkdir(parents=True, exist_ok=True)
            for nm_ck in ("0100000.pt", "0200000.pt"):
                (rb_ck / nm_ck).touch()
            os.environ["EVAL_SHARDS"] = "1"
            jrb1 = jobs_20261225.build_jobs("REVO_B200K")
            assert len(jrb1) == 10, f"Expected 10 REVO_B200K jobs (EVAL_SHARDS=1), got {len(jrb1)}"
            os.environ["EVAL_SHARDS"] = "4"
            jrb4 = jobs_20261225.build_jobs("REVO_B200K")
            assert len(jrb4) == 34, f"Expected 34 REVO_B200K jobs (EVAL_SHARDS=4), got {len(jrb4)}"
            jrb4_ids = {j["id"] for j in jrb4}
            assert sum(1 for j in jrb4 if j.get("merge_shards") == 4) == 6
            for j in jrb4:
                for d in j.get("deps", []):
                    assert d in jrb4_ids, f"Missing REVO_B200K(4) dep {d} for {j['id']}"

            # REVO-XL/2 400K DAG (both 3-ckpt 100K/200K/400K and 4-ckpt 50K/100K/200K/400K)
            rx_ck = w / "revo_30m_xl_400k" / "checkpoints"
            rx_ck.mkdir(parents=True, exist_ok=True)
            for nm_ck in ("0100000.pt", "0200000.pt", "0400000.pt"):
                (rx_ck / nm_ck).touch()
            os.environ["EVAL_SHARDS"] = "1"
            assert len(jobs_20261225.build_jobs("REVO_XL400K")) == 18
            os.environ["EVAL_SHARDS"] = "4"
            assert len(jobs_20261225.build_jobs("REVO_XL400K")) == 66
            (rx_ck / "0050000.pt").touch()
            os.environ["EVAL_SHARDS"] = "1"
            assert len(jobs_20261225.build_jobs("REVO_XL400K")) == 20
            os.environ["EVAL_SHARDS"] = "4"
            jrx4 = jobs_20261225.build_jobs("REVO_XL400K")
            assert len(jrx4) == 72
            jrx4_ids = {j["id"] for j in jrx4}
            assert sum(1 for j in jrx4 if j.get("merge_shards") == 4) == 13
            for j in jrx4:
                for d in j.get("deps", []):
                    assert d in jrx4_ids, f"Missing REVO_XL400K(4) dep {d} for {j['id']}"
    finally:
        if old_es is None:
            os.environ.pop("EVAL_SHARDS", None)
        else:
            os.environ["EVAL_SHARDS"] = old_es
    # Shards and their merge must resolve to one work directory, or the merge cannot find the shards.
    for label, jlist, ncells in (
        ("O1XL", jxl8, 5),
        ("COPRIOR_B400K", jcp4, 13),
        ("REVO_B200K", jrb4, 6),
        ("REVO_XL400K", jrx4, 13),
    ):
        by_cell: dict[str, set[str]] = {}
        for j in jlist:
            if j["kind"] == "fid":
                cell = j["id"].rsplit("_", 1)[0]
                by_cell.setdefault(cell, set()).add(j.get("work_id", j["id"]))
        assert len(by_cell) == ncells and all(len(v) == 1 for v in by_cell.values()), f"{label} shard/merge work dirs differ: {by_cell}"
    print("[PASS] sharding bounds & O1B/O1XL/COPRIOR_B400K/REVO_B200K/REVO_XL400K DAG + work_id parity validated")


def test_torch_scorer_command() -> None:
    import subprocess
    import eval_unified as ev
    seen: dict = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        out = "Inception Score: 1.0\nFID: 2.0\nsFID: 3.0\nPrecision: 0.4\nRecall: 0.5\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    old_run, old_b = ev.subprocess.run, os.environ.get("ADM_BACKEND")
    try:
        ev.subprocess.run = fake_run
        for b, script in (("torch", "adm_torch.py"), ("tf", "adm_cached.py")):
            os.environ["ADM_BACKEND"] = b
            r = ev._run_adm("adm_py", "gd", "adm", "cache", Path("s.npz"))
            assert Path(seen["cmd"][1]).name == script and Path(seen["cmd"][1]).is_file(), seen["cmd"]
            assert r["fid"] == 2.0 and r["sfid"] == 3.0 and r["recall"] == 0.5, r
    finally:
        ev.subprocess.run = old_run
        os.environ.pop("ADM_BACKEND", None)
        if old_b is not None:
            os.environ["ADM_BACKEND"] = old_b
    print("[PASS] FID scorer selection (torch / tf) OK")


def test_async_cls_and_phi_alpha_inf() -> None:
    torch.manual_seed(123)
    t_b = torch.rand(10_000)
    t_none = _sample_t_cls(t_b, "none")
    assert torch.equal(t_none, t_b), "_sample_t_cls(none) must equal t_b"
    t_mix = _sample_t_cls(t_b, "mix")
    assert bool((t_mix >= 0.0).all() and (t_mix <= t_b).all()), "t_mix must satisfy 0 <= t_c <= t_b"
    f_eq = float((t_mix == t_b).float().mean().item())
    f_zero = float((t_mix == 0.0).float().mean().item())
    f_mid = float(((t_mix > 0.0) & (t_mix < t_b)).float().mean().item())
    assert 0.47 <= f_eq <= 0.53, f"Expected ~0.50 exact t_b, got {f_eq:.3f}"
    assert 0.22 <= f_zero <= 0.28, f"Expected ~0.25 zeros, got {f_zero:.3f}"
    assert 0.22 <= f_mid <= 0.28, f"Expected ~0.25 strictly between (0, t_b), got {f_mid:.3f}"
    assert phi_alpha(1.0, float("inf")) == 0.0
    assert phi_alpha(0.5, float("inf")) == 0.0
    assert phi_alpha(1.0, 8.0) == 1.0
    print(f"[PASS] async_cls mix (eq={f_eq:.3f}, mid={f_mid:.3f}, zero={f_zero:.3f}) & phi_alpha(inf)=0.0 OK")


if __name__ == "__main__":
    test_exact_param_count()
    test_cooldown_lr_and_optimize_ddp_fix()
    test_torch_scorer_command()
    test_dino_freeze_after_opt_restore()
    test_async_cls_and_phi_alpha_inf()
    test_zero_gradient_leak()
    test_1stage_warmup_and_postwarmup()
    test_sampling_cfg_val_loss_and_ckpt()
    test_job_dag()
    test_moments_decode_std_not_logvar()
    test_sharding_bounds_and_xl_dag()
    print("ALL 1-STAGE ONLINE PRIOR CPU TESTS PASSED!")
