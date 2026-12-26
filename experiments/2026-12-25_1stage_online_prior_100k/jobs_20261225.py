#!/usr/bin/env python3
"""Multi-GPU file-locked evaluator for 2026-12-25 1-Stage Decoupled Co-Evolution (NO Stage 2 wait!).

Supports runs:
  O1B           -> online_13m_b       (SiT-B/2, 13.53M Online Detached Prior, Option 1)
  O1XL          -> online_13m_xl      (SiT-XL/2, 13.53M Online Detached Prior, Option 1)
  COPRIOR_B400K -> coprior_30m_b_400k (CoPrior-B/2, 30.86M Prior + 10K cooldown, 400K)
  REVO_B200K    -> revo_30m_b_200k    (REVO-B/2, 30.86M Prior, freeze DINO@50K, p_drop_c=0.10, 200K)
  REVO_XL400K   -> revo_30m_xl_400k   (REVO-XL/2, 30.86M Prior, freeze DINO@50K, p_drop_c=0.10, 400K)

Evaluates checkpoints directly from the single-stage run:
  - O1B (SiT-B/2, 26 jobs/run):
      50K (6 jobs, all FID-10K): oracle_prep, export_c0 w=1.0 (+ audit),
        Oracle (Euler-5 a=1), Online Prior w=1.0 (Euler-5 a=1,8; SDE-250 a=1)
      100K (20 jobs): Prep (7), Oracle (2), Online Prior w=1.0 (5, incl. SDE-250 FID-50K),
        Prior-CFG (5, +0 SiT NFEs), CFG_c (1, + --clip-div)
  - O1XL (SiT-XL/2, 100K-only, 5 FID-50K cells, multi-GPU sharded via EVAL_SHARDS):
      Prep (2): export_c0 50K w=1.0, export_c0 50K w=1.5
      5 FID-50K cells (--compile-eval, bit-exact sharding + merge):
        1. SDE-250 a=1 (Online Prior w=1.0)
        2. SDE-250 a=8 (Online Prior w=1.0)
        3. SDE-250 a=8 (Prior-CFG w=1.5, +0 SiT NFEs)
        4. Euler-2 a=8 (Online Prior w=1.0)
        5. Euler-3 a=8 (Online Prior w=1.0)
  - COPRIOR_B400K (CoPrior-B/2, 400K, all FID-50K, multi-GPU sharded via EVAL_SHARDS):
      50K / 100K / 200K (each: 1 export_c0 w=1.0 + 1 sharded FID-50K SDE-250 a=1 w=1.0)
      400K (4 export_c0 w=1.0/1.5/2.0/3.0 + 10 sharded FID-50K cells covering Table 1 & Table 2)
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WORK", "/tmp/work_20261225"))
OUT = Path(os.environ.get("OUT", "/tmp/out_20261225"))
EVAL_DIR = Path(os.environ.get("EVAL_DIR", "/tmp/eval_assets"))
ADM_DIR = Path(os.environ.get("ADM_DIR", "/tmp/adm"))
ADM_CACHE = Path(os.environ.get("ADM_CACHE_DIR", "/tmp/adm_cache"))
REPA_DIR = Path(os.environ.get("REPA_DIR", "/tmp/repos/REPA"))
GD_DIR = Path(os.environ.get("GD_DIR", "/tmp/repos/guided-diffusion"))
ADM_PYTHON = os.environ.get("ADM_PYTHON", sys.executable)
TEST_MODE = os.environ.get("COREG_TEST", "0") == "1"

RUN_MAP = {
    "O1B": ("online_13m_b", "B"),
    "O1XL": ("online_13m_xl", "XL"),
    "COPRIOR_B400K": ("coprior_30m_b_400k", "B"),
    "REVO_B200K": ("revo_30m_b_200k", "B"),
    "REVO_XL400K": ("revo_30m_xl_400k", "XL"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [jobs] {msg}", flush=True)


def _eval_cmd_base(csv_p: Path, out_p: Path) -> list[str]:
    return [
        sys.executable, str(HERE / "eval_unified.py"), "fid",
        "--csv", str(csv_p), "--out", str(out_p),
        "--repa-dir", str(REPA_DIR), "--gd-dir", str(GD_DIR),
        "--adm-dir", str(ADM_DIR), "--adm-cache", str(ADM_CACHE),
        "--adm-python", ADM_PYTHON,
    ]


def _append_csv_locked(dst: Path, src: Path) -> None:
    lock_p = dst.with_suffix(".lock")
    with open(lock_p, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            write_hdr = not dst.exists() or dst.stat().st_size == 0
            with open(src) as fs, open(dst, "a", newline="") as fd:
                reader = list(csv.reader(fs))
                if not reader:
                    return
                w = csv.writer(fd)
                if write_hdr:
                    w.writerow(reader[0])
                for row in reader[1:]:
                    w.writerow(row)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _export_prior(ckpt: Path, out_pt: Path, n: int, w: float, audit_real: Path | None = None, audit_out: Path | None = None, dev_env: dict[str, str] | None = None) -> None:
    if out_pt.is_file() and (audit_out is None or audit_out.is_file()):
        return
    cmd = [
        sys.executable, str(HERE / "online_prior.py"), "export-c0",
        "--ckpt", str(ckpt), "--out", str(out_pt),
        "--n", str(n), "--cfg-scale", str(w), "--n-steps", "50",
    ]
    if audit_real is not None and audit_real.is_file():
        cmd += ["--audit-real", str(audit_real)]
    if audit_out is not None:
        cmd += ["--audit-out", str(audit_out)]
    subprocess.run(cmd, check=True, env=dev_env)


def _oracle_prep(ckpt: Path, out_pt: Path, dev_env: dict[str, str]) -> None:
    if out_pt.is_file():
        return
    subprocess.run(
        [sys.executable, str(HERE / "eval_unified.py"), "oracle-prep",
         "--checkpoint", str(ckpt), "--eval-dir", str(EVAL_DIR), "--out", str(out_pt)],
        check=True, env=dev_env,
    )


def _append_fid_job_or_sharded(jobs: list[dict[str, Any]], spec: dict[str, Any], num_shards: int) -> None:
    if num_shards <= 1:
        jobs.append(spec)
        return
    base_id = spec["id"]
    base_deps = list(spec.get("deps", []))
    shard_ids: list[str] = []
    for k in range(num_shards):
        sid = f"{base_id}_s{k}of{num_shards}"
        shard_ids.append(sid)
        sj = dict(spec)
        sj["id"] = sid
        sj["deps"] = base_deps
        sj["shard_idx"] = k
        sj["num_shards"] = num_shards
        sj["work_id"] = base_id  # shards and merge must share one directory
        jobs.append(sj)
    mj = dict(spec)
    mj["id"] = f"{base_id}_merge"
    mj["deps"] = shard_ids
    mj["merge_shards"] = num_shards
    mj["work_id"] = base_id
    jobs.append(mj)


def build_jobs(run_key: str) -> list[dict[str, Any]]:
    name, arch = RUN_MAP[run_key]
    rdir = WORK / name
    ev_dir = OUT / name
    ev_dir.mkdir(parents=True, exist_ok=True)
    bs = 250 if arch == "XL" else 500
    n_std = 64 if TEST_MODE else 10_000
    n_50k = 64 if TEST_MODE else 50_000
    eval_shards = max(1, int(os.environ.get("EVAL_SHARDS", "1")))

    jobs: list[dict[str, Any]] = []

    if run_key == "O1XL":
        ck_name = "0000020.pt" if TEST_MODE else "0100000.pt"
        ck = rdir / "checkpoints" / ck_name
        if not ck.is_file():
            return jobs
        pdir = ev_dir / "prior_100k"
        csv_p = ev_dir / "fid_100k.csv"
        c0_w1 = str(pdir / "c0_gen_50k_w1.pt")
        c0_w1p5 = str(pdir / "c0_gen_50k_w1p5.pt")
        if TEST_MODE:
            test_bs = 16
            test_shards = min(eval_shards, 2) if eval_shards > 1 else 2
            jobs.append({"id": "O1XL_100k_exp50k_w1", "kind": "export_c0", "ckpt": str(ck), "out": c0_w1, "n": n_50k, "w": 1.0, "audit_real": "", "audit_out": "", "deps": []})
            jobs.append({"id": "O1XL_100k_exp50k_w1p5", "kind": "export_c0", "ckpt": str(ck), "out": c0_w1p5, "n": n_50k, "w": 1.5, "audit_real": "", "audit_out": "", "deps": []})
            _append_fid_job_or_sharded(
                jobs,
                {"id": "O1XL_100k_e2_a8_50k", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_100k", "configs": "euler:2", "n": n_50k, "alpha": 8.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": test_bs, "compile_eval": True, "deps": ["O1XL_100k_exp50k_w1"]},
                test_shards,
            )
            return jobs

        # O1XL 100K-only: 2 prior exports + 5 sharded FID-50K cells
        jobs.append({"id": "O1XL_100k_exp50k_w1", "kind": "export_c0", "ckpt": str(ck), "out": c0_w1, "n": n_50k, "w": 1.0, "audit_real": "", "audit_out": "", "deps": []})
        jobs.append({"id": "O1XL_100k_exp50k_w1p5", "kind": "export_c0", "ckpt": str(ck), "out": c0_w1p5, "n": n_50k, "w": 1.5, "audit_real": "", "audit_out": "", "deps": []})
        xl_cells = [
            ("O1XL_100k_sde250_a1_50k", "online_w1_100k", "sde:250", 1.0, c0_w1, ["O1XL_100k_exp50k_w1"]),
            ("O1XL_100k_sde250_a8_50k", "online_w1_100k", "sde:250", 8.0, c0_w1, ["O1XL_100k_exp50k_w1"]),
            ("O1XL_100k_pcfg_w1p5_sde250_a8_50k", "priorcfg_w1p5_100k", "sde:250", 8.0, c0_w1p5, ["O1XL_100k_exp50k_w1p5"]),
            ("O1XL_100k_e2_a8_50k", "online_w1_100k", "euler:2", 8.0, c0_w1, ["O1XL_100k_exp50k_w1"]),
            ("O1XL_100k_e3_a8_50k", "online_w1_100k", "euler:3", 8.0, c0_w1, ["O1XL_100k_exp50k_w1"]),
        ]
        for jid, tag, cfgs, alpha, c0_p, deps in xl_cells:
            _append_fid_job_or_sharded(
                jobs,
                {
                    "id": jid, "kind": "fid", "ckpt": str(ck), "tag": tag, "configs": cfgs,
                    "n": n_50k, "alpha": alpha, "guidance": "none", "w": 1.0,
                    "c0": c0_p, "csv": str(csv_p), "bs": bs, "compile_eval": True, "deps": deps,
                },
                eval_shards,
            )
        return jobs

    if run_key in ("COPRIOR_B400K", "REVO_XL400K"):
        tag_pfx = "coprior" if run_key == "COPRIOR_B400K" else "revo"
        if TEST_MODE:
            ck = rdir / "checkpoints" / "0000020.pt"
            if not ck.is_file():
                return jobs
            pdir = ev_dir / "prior_400k"
            csv_p = ev_dir / "fid_400k.csv"
            c0_w1 = str(pdir / "c0_gen_50k_w1.pt")
            c0_w2 = str(pdir / "c0_gen_50k_w2.pt")
            test_shards = min(eval_shards, 2) if eval_shards > 1 else 2
            jobs.append({"id": f"{run_key}_test_exp_w1", "kind": "export_c0", "ckpt": str(ck), "out": c0_w1, "n": n_50k, "w": 1.0, "audit_real": "", "audit_out": "", "deps": []})
            jobs.append({"id": f"{run_key}_test_exp_w2", "kind": "export_c0", "ckpt": str(ck), "out": c0_w2, "n": n_50k, "w": 2.0, "audit_real": "", "audit_out": "", "deps": []})
            _append_fid_job_or_sharded(
                jobs,
                {"id": f"{run_key}_test_e2_a8_50k", "kind": "fid", "ckpt": str(ck), "tag": f"{tag_pfx}_w1_test", "configs": "euler:2", "n": n_50k, "alpha": 8.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": 16, "compile_eval": True, "deps": [f"{run_key}_test_exp_w1"]},
                test_shards,
            )
            return jobs

        # Intermediate milestones: (alpha=1, w=1, SDE-250) FID-50K only
        for step, ck_name, ktag in (
            (50_000, "0050000.pt", "50k"),
            (100_000, "0100000.pt", "100k"),
            (200_000, "0200000.pt", "200k"),
        ):
            ck = rdir / "checkpoints" / ck_name
            if not ck.is_file():
                continue
            pdir = ev_dir / f"prior_{ktag}"
            csv_p = ev_dir / f"fid_{ktag}.csv"
            c0_w1 = str(pdir / "c0_gen_50k_w1.pt")
            exp_id = f"{run_key}_{ktag}_exp50k_w1"
            jobs.append({"id": exp_id, "kind": "export_c0", "ckpt": str(ck), "out": c0_w1, "n": n_50k, "w": 1.0, "audit_real": "", "audit_out": "", "deps": []})
            _append_fid_job_or_sharded(
                jobs,
                {
                    "id": f"{run_key}_{ktag}_sde250_a1_w1_50k", "kind": "fid", "ckpt": str(ck),
                    "tag": f"{tag_pfx}_w1_{ktag}", "configs": "sde:250", "n": n_50k, "alpha": 1.0,
                    "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p),
                    "bs": bs, "compile_eval": True, "deps": [exp_id],
                },
                eval_shards,
            )

        # Final 400K milestone: full Table 1 & Table 2 FID-50K suite (4 exports + 10 cells)
        ck400 = rdir / "checkpoints" / "0400000.pt"
        if ck400.is_file():
            pdir = ev_dir / "prior_400k"
            csv_p = ev_dir / "fid_400k.csv"
            c0_map: dict[str, str] = {}
            dep_map: dict[str, list[str]] = {}
            for w, wt in ((1.0, "w1"), (1.5, "w1p5"), (2.0, "w2"), (3.0, "w3")):
                c0_p = str(pdir / f"c0_gen_50k_{wt}.pt")
                eid = f"{run_key}_400k_exp50k_{wt}"
                c0_map[wt] = c0_p
                dep_map[wt] = [eid]
                jobs.append({"id": eid, "kind": "export_c0", "ckpt": str(ck400), "out": c0_p, "n": n_50k, "w": w, "audit_real": "", "audit_out": "", "deps": []})
            cells_400k = [
                # Table 1A: Without guidance (SDE-250, w=1)
                (f"{run_key}_400k_sde250_a1_w1_50k", f"{tag_pfx}_w1_400k", "sde:250", 1.0, "w1"),
                (f"{run_key}_400k_sde250_a4_w1_50k", f"{tag_pfx}_w1_400k", "sde:250", 4.0, "w1"),
                # Table 1B: With Prior-CFG (SDE-250, 1x SiT NFE)
                (f"{run_key}_400k_sde250_a1_pcfg_w1p5_50k", f"{tag_pfx}_pcfg_w1p5_400k", "sde:250", 1.0, "w1p5"),
                (f"{run_key}_400k_sde250_a1_pcfg_w2_50k", f"{tag_pfx}_pcfg_w2_400k", "sde:250", 1.0, "w2"),
                (f"{run_key}_400k_sde250_a1_pcfg_w3_50k", f"{tag_pfx}_pcfg_w3_400k", "sde:250", 1.0, "w3"),
                # Table 2: Few-step (Euler-5/3/2, alpha=8)
                (f"{run_key}_400k_e5_a8_w1_50k", f"{tag_pfx}_w1_400k", "euler:5", 8.0, "w1"),
                (f"{run_key}_400k_e5_a8_pcfg_w2_50k", f"{tag_pfx}_pcfg_w2_400k", "euler:5", 8.0, "w2"),
                (f"{run_key}_400k_e5_a8_pcfg_w3_50k", f"{tag_pfx}_pcfg_w3_400k", "euler:5", 8.0, "w3"),
                (f"{run_key}_400k_e3_a8_pcfg_w2_50k", f"{tag_pfx}_pcfg_w2_400k", "euler:3", 8.0, "w2"),
                (f"{run_key}_400k_e2_a8_pcfg_w2_50k", f"{tag_pfx}_pcfg_w2_400k", "euler:2", 8.0, "w2"),
            ]
            for jid, tag, cfgs, alpha, wt in cells_400k:
                _append_fid_job_or_sharded(
                    jobs,
                    {
                        "id": jid, "kind": "fid", "ckpt": str(ck400), "tag": tag, "configs": cfgs,
                        "n": n_50k, "alpha": alpha, "guidance": "none", "w": 1.0,
                        "c0": c0_map[wt], "csv": str(csv_p), "bs": bs, "compile_eval": True, "deps": dep_map[wt],
                    },
                    eval_shards,
                )
        return jobs

    if run_key == "REVO_B200K":
        if TEST_MODE:
            ck = rdir / "checkpoints" / "0000020.pt"
            if not ck.is_file():
                return jobs
            pdir = ev_dir / "prior_200k"
            csv_p = ev_dir / "fid_200k.csv"
            c0_w1 = str(pdir / "c0_gen_50k_w1.pt")
            c0_w2 = str(pdir / "c0_gen_50k_w2.pt")
            test_shards = min(eval_shards, 2) if eval_shards > 1 else 2
            jobs.append({"id": "REVO_B200K_test_exp_w1", "kind": "export_c0", "ckpt": str(ck), "out": c0_w1, "n": n_50k, "w": 1.0, "audit_real": "", "audit_out": "", "deps": []})
            jobs.append({"id": "REVO_B200K_test_exp_w2", "kind": "export_c0", "ckpt": str(ck), "out": c0_w2, "n": n_50k, "w": 2.0, "audit_real": "", "audit_out": "", "deps": []})
            _append_fid_job_or_sharded(
                jobs,
                {"id": "REVO_B200K_test_e2_a8_50k", "kind": "fid", "ckpt": str(ck), "tag": "revo_w1_test", "configs": "euler:2", "n": n_50k, "alpha": 8.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": 16, "compile_eval": True, "deps": ["REVO_B200K_test_exp_w1"]},
                test_shards,
            )
            return jobs

        for step, ck_name, ktag in ((50_000, "0050000.pt", "50k"), (100_000, "0100000.pt", "100k")):
            ck = rdir / "checkpoints" / ck_name
            if not ck.is_file():
                continue
            pdir = ev_dir / f"prior_{ktag}"
            csv_p = ev_dir / f"fid_{ktag}.csv"
            c0_w1 = str(pdir / "c0_gen_50k_w1.pt")
            exp_id = f"REVO_B200K_{ktag}_exp50k_w1"
            jobs.append({"id": exp_id, "kind": "export_c0", "ckpt": str(ck), "out": c0_w1, "n": n_50k, "w": 1.0, "audit_real": "", "audit_out": "", "deps": []})
            _append_fid_job_or_sharded(
                jobs,
                {
                    "id": f"REVO_B200K_{ktag}_sde250_a1_w1_50k", "kind": "fid", "ckpt": str(ck),
                    "tag": f"revo_w1_{ktag}", "configs": "sde:250", "n": n_50k, "alpha": 1.0,
                    "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p),
                    "bs": bs, "compile_eval": True, "deps": [exp_id],
                },
                eval_shards,
            )

        ck200 = rdir / "checkpoints" / "0200000.pt"
        if ck200.is_file():
            pdir = ev_dir / "prior_200k"
            csv_p = ev_dir / "fid_200k.csv"
            c0_map: dict[str, str] = {}
            dep_map: dict[str, list[str]] = {}
            for w, wt in ((1.0, "w1"), (1.5, "w1p5"), (2.0, "w2")):
                c0_p = str(pdir / f"c0_gen_50k_{wt}.pt")
                eid = f"REVO_B200K_200k_exp50k_{wt}"
                c0_map[wt] = c0_p
                dep_map[wt] = [eid]
                jobs.append({"id": eid, "kind": "export_c0", "ckpt": str(ck200), "out": c0_p, "n": n_50k, "w": w, "audit_real": "", "audit_out": "", "deps": []})
            cells_200k = [
                ("REVO_B200K_200k_sde250_a1_w1_50k", "revo_w1_200k", "sde:250", 1.0, "w1"),
                ("REVO_B200K_200k_sde250_a4_w1_50k", "revo_w1_200k", "sde:250", 4.0, "w1"),
                ("REVO_B200K_200k_sde250_a1_pcfg_w1p5_50k", "revo_pcfg_w1p5_200k", "sde:250", 1.0, "w1p5"),
                ("REVO_B200K_200k_e5_a8_w1_50k", "revo_w1_200k", "euler:5", 8.0, "w1"),
                ("REVO_B200K_200k_e5_a8_pcfg_w2_50k", "revo_pcfg_w2_200k", "euler:5", 8.0, "w2"),
            ]
            for jid, tag, cfgs, alpha, wt in cells_200k:
                _append_fid_job_or_sharded(
                    jobs,
                    {
                        "id": jid, "kind": "fid", "ckpt": str(ck200), "tag": tag, "configs": cfgs,
                        "n": n_50k, "alpha": alpha, "guidance": "none", "w": 1.0,
                        "c0": c0_map[wt], "csv": str(csv_p), "bs": bs, "compile_eval": True, "deps": dep_map[wt],
                    },
                    eval_shards,
                )
        return jobs

    ckpts = [(20, "0000020.pt", "fid_100k.csv")] if TEST_MODE else [
        (50_000, "0050000.pt", "fid_50k.csv"),
        (100_000, "0100000.pt", "fid_100k.csv"),
    ]

    for step, ck_name, csv_name in ckpts:
        ck = rdir / "checkpoints" / ck_name
        if not ck.is_file():
            continue
        ktag = "100k" if (step == 100_000 or TEST_MODE) else "50k"
        pdir = ev_dir / f"prior_{ktag}"
        orc_pt = ev_dir / f"oracle_c0_real_{ktag}.pt"
        csv_p = ev_dir / csv_name

        if TEST_MODE:
            jobs.append({"id": f"{run_key}_{ktag}_anatomy", "kind": "anatomy", "ckpt": str(ck), "label": f"{name}_{ktag}", "out": str(ev_dir / f"anatomy_{ktag}.json")})
            jobs.append({"id": f"{run_key}_{ktag}_oracle_prep", "kind": "oracle_prep", "ckpt": str(ck), "out": str(orc_pt)})
            for w in (1.0, 2.0):
                wt = str(int(w))
                jobs.append({
                    "id": f"{run_key}_{ktag}_exp_w{wt}",
                    "kind": "export_c0",
                    "ckpt": str(ck),
                    "out": str(pdir / f"c0_gen_10k_w{wt}.pt"),
                    "n": n_std,
                    "w": w,
                    "audit_real": str(orc_pt) if w == 1.0 else "",
                    "audit_out": str(ev_dir / f"prior_dist_audit_{ktag}.json") if w == 1.0 else "",
                    "deps": [f"{run_key}_{ktag}_oracle_prep"] if w == 1.0 else [],
                })
            orc_dep = [f"{run_key}_{ktag}_oracle_prep"]
            jobs.append({"id": f"{run_key}_{ktag}_orc_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": f"oracle_{ktag}", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(orc_pt), "csv": str(csv_p), "bs": bs, "deps": orc_dep})
            jobs.append({"id": f"{run_key}_{ktag}_p1_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": f"online_w1_{ktag}", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(pdir / "c0_gen_10k_w1.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_{ktag}_exp_w1"]})
            jobs.append({"id": f"{run_key}_{ktag}_p2_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": f"priorcfg_w2_{ktag}", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(pdir / "c0_gen_10k_w2.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_{ktag}_exp_w2"]})
            continue

        orc_dep = [f"{run_key}_{ktag}_oracle_prep"]
        c0_w1 = str(pdir / "c0_gen_10k_w1.pt")
        d_w1 = [f"{run_key}_{ktag}_exp_w1"]

        if ktag == "50k":
            # 50K: 6 essential jobs (all FID-10K)
            jobs.append({"id": f"{run_key}_50k_oracle_prep", "kind": "oracle_prep", "ckpt": str(ck), "out": str(orc_pt)})
            jobs.append({
                "id": f"{run_key}_50k_exp_w1",
                "kind": "export_c0",
                "ckpt": str(ck),
                "out": c0_w1,
                "n": n_std,
                "w": 1.0,
                "audit_real": str(orc_pt),
                "audit_out": str(ev_dir / "prior_dist_audit_50k.json"),
                "deps": orc_dep,
            })
            jobs.append({"id": f"{run_key}_50k_orc_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": "oracle_50k", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(orc_pt), "csv": str(csv_p), "bs": bs, "deps": orc_dep})
            jobs.append({"id": f"{run_key}_50k_p1_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_50k", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
            jobs.append({"id": f"{run_key}_50k_p1_e5_a8", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_50k", "configs": "euler:5", "n": n_std, "alpha": 8.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
            jobs.append({"id": f"{run_key}_50k_p1_sde250_a1", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_50k", "configs": "sde:250", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
            continue

        # 100K: 20 essential jobs
        # 1. Prep (7 jobs)
        jobs.append({"id": f"{run_key}_100k_anatomy", "kind": "anatomy", "ckpt": str(ck), "label": f"{name}_100k", "out": str(ev_dir / "anatomy_100k.json")})
        jobs.append({"id": f"{run_key}_100k_oracle_prep", "kind": "oracle_prep", "ckpt": str(ck), "out": str(orc_pt)})
        for w in (1.0, 1.5, 2.0, 3.0):
            wt = str(w).replace(".", "p").rstrip("0").rstrip("p") if w != int(w) else str(int(w))
            jobs.append({
                "id": f"{run_key}_100k_exp_w{wt}",
                "kind": "export_c0",
                "ckpt": str(ck),
                "out": str(pdir / f"c0_gen_10k_w{wt}.pt"),
                "n": n_std,
                "w": w,
                "audit_real": str(orc_pt) if w == 1.0 else "",
                "audit_out": str(ev_dir / "prior_dist_audit_100k.json") if w == 1.0 else "",
                "deps": orc_dep if w == 1.0 else [],
            })
        jobs.append({
            "id": f"{run_key}_100k_exp50k_w1",
            "kind": "export_c0",
            "ckpt": str(ck),
            "out": str(pdir / "c0_gen_50k_w1.pt"),
            "n": n_50k,
            "w": 1.0,
            "audit_real": "",
            "audit_out": "",
            "deps": [],
        })

        # 2. Oracle (2 jobs, FID-10K)
        jobs.append({"id": f"{run_key}_100k_orc_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": "oracle_100k", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(orc_pt), "csv": str(csv_p), "bs": bs, "deps": orc_dep})
        jobs.append({"id": f"{run_key}_100k_orc_sde250_a1", "kind": "fid", "ckpt": str(ck), "tag": "oracle_100k", "configs": "sde:250", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(orc_pt), "csv": str(csv_p), "bs": bs, "deps": orc_dep})

        # 3. Online Prior w=1.0 (5 jobs: 4 FID-10K + 1 FID-50K)
        jobs.append({"id": f"{run_key}_100k_p1_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_100k", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
        jobs.append({"id": f"{run_key}_100k_p1_e5_a8", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_100k", "configs": "euler:5", "n": n_std, "alpha": 8.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
        jobs.append({"id": f"{run_key}_100k_p1_sde250_a1", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_100k", "configs": "sde:250", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
        jobs.append({"id": f"{run_key}_100k_p1_sde250_a4", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_100k", "configs": "sde:250", "n": n_std, "alpha": 4.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
        jobs.append({"id": f"{run_key}_100k_sde250_a1_50k", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_100k", "configs": "sde:250", "n": n_50k, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(pdir / "c0_gen_50k_w1.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_100k_exp50k_w1"]})

        # 4. Prior-CFG (+0 SiT NFEs, 5 jobs, FID-10K)
        for w in (1.5, 2.0, 3.0):
            wt = str(w).replace(".", "p").rstrip("0").rstrip("p") if w != int(w) else str(int(w))
            jobs.append({"id": f"{run_key}_100k_pcfg_w{wt}_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": f"priorcfg_w{wt}_100k", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(pdir / f"c0_gen_10k_w{wt}.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_100k_exp_w{wt}"]})
        for w in (1.5, 2.0):
            wt = str(w).replace(".", "p").rstrip("0").rstrip("p") if w != int(w) else str(int(w))
            jobs.append({"id": f"{run_key}_100k_pcfg_w{wt}_sde250_a1", "kind": "fid", "ckpt": str(ck), "tag": f"priorcfg_w{wt}_100k", "configs": "sde:250", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(pdir / f"c0_gen_10k_w{wt}.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_100k_exp_w{wt}"]})

        # 5. CFG_c (1 job, FID-10K + CLIP Vendi diversity)
        jobs.append({"id": f"{run_key}_100k_cfg_c_w2p0_e5_a8", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_100k", "configs": "euler:5", "n": n_std, "alpha": 8.0, "guidance": "cfg_c", "w": 2.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "clip_div": True, "deps": d_w1})
    return jobs


def _run_job(job: dict[str, Any], gpu: str) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    kind = job["kind"]
    if kind == "anatomy":
        subprocess.run(
            [sys.executable, str(HERE / "eval_unified.py"), "anatomy",
             "--checkpoint", job["ckpt"], "--label", job["label"],
             "--eval-dir", str(EVAL_DIR), "--out", job["out"]],
            check=True, env=env,
        )
    elif kind == "oracle_prep":
        _oracle_prep(Path(job["ckpt"]), Path(job["out"]), env)
    elif kind == "export_c0":
        ar = Path(job["audit_real"]) if job["audit_real"] else None
        ao = Path(job["audit_out"]) if job["audit_out"] else None
        _export_prior(Path(job["ckpt"]), Path(job["out"]), int(job["n"]), float(job["w"]), ar, ao, env)
    elif kind == "fid":
        tmp_csv = OUT / "jobs" / f"{job['id']}.csv"
        tmp_csv.unlink(missing_ok=True)
        cmd = _eval_cmd_base(tmp_csv, OUT / "jobs" / f"work_{job.get('work_id', job['id'])}") + [
            "--checkpoint", job["ckpt"], "--tag", job["tag"], "--configs", job["configs"],
            "--n", str(job["n"]), "--alpha", str(job["alpha"]),
            "--guidance", job["guidance"], "--cfg-scale", str(job["w"]),
            "--c0-override", job["c0"], "--batch", str(job["bs"]),
        ]
        if job.get("clip_div"):
            cmd.append("--clip-div")
        if job.get("compile_eval"):
            cmd.append("--compile-eval")
        if job.get("shard_idx") is not None:
            cmd += ["--shard-idx", str(job["shard_idx"]), "--num-shards", str(job["num_shards"])]
        if job.get("merge_shards"):
            cmd += ["--merge-shards", str(job["merge_shards"])]
        if job.get("pick_best_alpha_from"):
            cmd += ["--pick-best-alpha-from", job["pick_best_alpha_from"], "--skip-if-alpha-is-one"]
        subprocess.run(cmd, check=True, env=env)
        if tmp_csv.is_file():
            _append_csv_locked(Path(job["csv"]), tmp_csv)
    else:
        raise ValueError(f"Unknown job kind: {kind}")


def cmd_worker(a: argparse.Namespace) -> None:
    jobs = build_jobs(a.run)
    jdir = OUT / "jobs"
    jdir.mkdir(parents=True, exist_ok=True)
    n_failed = 0
    while True:
        did_work = False
        pending = 0
        for job in jobs:
            jid = job["id"]
            done_p = jdir / f"{jid}.done"
            fail_p = jdir / f"{jid}.fail"
            lock_p = jdir / f"{jid}.lock"
            if done_p.is_file() or fail_p.is_file():
                continue
            pending += 1
            deps = job.get("deps", [])
            bad = [d for d in deps if (jdir / f"{d}.fail").is_file()]
            if bad:  # otherwise every worker would wait forever for a dependency that never finishes
                fail_p.write_text(f"dependency failed: {bad}\n")
                log(f"[gpu {a.gpu}] FAIL  {jid}: dependency failed: {bad}")
                n_failed += 1
                continue
            if any(not (jdir / f"{d}.done").is_file() for d in deps):
                continue
            try:
                fd = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
            except FileExistsError:
                continue
            if done_p.is_file() or fail_p.is_file():  # finished by another worker between the check and the lock
                lock_p.unlink(missing_ok=True)
                continue
            did_work = True
            t0 = time.time()
            log(f"[gpu {a.gpu}] START {jid}")
            try:
                _run_job(job, a.gpu)
                done_p.write_text(f"ok {time.time() - t0:.1f}s\n")
                log(f"[gpu {a.gpu}] DONE  {jid} ({time.time() - t0:.1f}s)")
            except Exception as e:
                fail_p.write_text(f"{type(e).__name__}: {e}\n")
                log(f"[gpu {a.gpu}] FAIL  {jid}: {e}")
                n_failed += 1  # keep this GPU working on the remaining jobs
            finally:
                lock_p.unlink(missing_ok=True)
        if pending == 0:
            break
        if not did_work:
            time.sleep(5)
    if n_failed:
        raise SystemExit(f"{n_failed} job(s) failed; see {jdir}/*.fail")


def cmd_status(a: argparse.Namespace) -> None:
    jdir = OUT / "jobs"
    for rk, (name, _) in RUN_MAP.items():
        jobs = build_jobs(rk)
        if not jobs:
            print(f"{rk} ({name}): no checkpoints yet")
            continue
        n_done = sum(1 for j in jobs if (jdir / f"{j['id']}.done").is_file())
        n_fail = sum(1 for j in jobs if (jdir / f"{j['id']}.fail").is_file())
        print(f"{rk} ({name}): {n_done}/{len(jobs)} done, {n_fail} failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pw = sub.add_parser("worker")
    pw.add_argument("--gpu", required=True)
    pw.add_argument("--run", required=True, choices=list(RUN_MAP))
    pw.set_defaults(fn=cmd_worker)
    ps = sub.add_parser("status")
    ps.set_defaults(fn=cmd_status)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
