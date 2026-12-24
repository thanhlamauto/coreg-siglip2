#!/usr/bin/env python3
"""Multi-GPU file-locked evaluator for 2026-12-25 1-Stage Decoupled Co-Evolution (NO Stage 2 wait!).

Supports runs:
  O1B  -> online_13m_b  (SiT-B/2, 13.53M Online Detached Prior, Option 1)
  O1XL -> online_13m_xl (SiT-XL/2, 13.53M Online Detached Prior, Option 1)

Evaluates BOTH 50K and 100K checkpoints directly from the single-stage checkpoints:
  - Exports c0_gen_10k_w{1,1p25,1p5,2,3}.pt & c0_gen_50k_w1.pt (via online_prior.py export-c0)
  - Oracle (c0_real_10k.pt): Euler-5 (a=1,8), SDE-250 (a=1) FID-10K
  - Online Prior w=1.0 (unguided): Euler 2/3/4/5 (a=1,8), Euler-5 (a=2,4), UniPC-5 (a=1,8),
      SDE-250 (a=1,2,4,8) FID-10K, plus FID-50K SDE-250 at a=1 & dynamic best alpha (100K)
  - Prior-CFG (+0 SiT NFEs!): Euler-5 (a=1,8) x w in {1.5, 2.0, 3.0} + SDE-250 (a=1) x w in {1.25, 1.5, 2.0}
  - CFG_c vs class-CFG (100K): Euler-5 (a=1,8) x w in {1.5, 2.0} on Online Prior w=1.0
  - Anatomy at 50K & 100K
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


def build_jobs(run_key: str) -> list[dict[str, Any]]:
    name, arch = RUN_MAP[run_key]
    rdir = WORK / name
    ev_dir = OUT / name
    ev_dir.mkdir(parents=True, exist_ok=True)
    bs = 250 if arch == "XL" else 500
    n_std = 64 if TEST_MODE else 10_000
    n_50k = 64 if TEST_MODE else 50_000

    jobs: list[dict[str, Any]] = []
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

        # 0. Anatomy
        jobs.append({"id": f"{run_key}_{ktag}_anatomy", "kind": "anatomy", "ckpt": str(ck), "label": f"{name}_{ktag}", "out": str(ev_dir / f"anatomy_{ktag}.json")})
        # 1. Prep oracle & prior exports (run once with file lock)
        jobs.append({"id": f"{run_key}_{ktag}_oracle_prep", "kind": "oracle_prep", "ckpt": str(ck), "out": str(orc_pt)})
        ws_export = [1.0, 2.0] if TEST_MODE else ([1.0, 1.25, 1.5, 2.0, 3.0] if ktag == "100k" else [1.0, 2.0, 3.0])
        for w in ws_export:
            wt = str(w).replace(".", "p").rstrip("0").rstrip("p") if w != int(w) else str(int(w))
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
        if ktag == "100k" and not TEST_MODE:
            jobs.append({
                "id": f"{run_key}_{ktag}_exp50k_w1",
                "kind": "export_c0",
                "ckpt": str(ck),
                "out": str(pdir / "c0_gen_50k_w1.pt"),
                "n": n_50k,
                "w": 1.0,
                "audit_real": "",
                "audit_out": "",
                "deps": [],
            })

        # 2. Oracle cells
        orc_dep = [f"{run_key}_{ktag}_oracle_prep"]
        for alpha in ([1.0] if TEST_MODE else [1.0, 8.0]):
            jobs.append({"id": f"{run_key}_{ktag}_orc_e5_a{int(alpha)}", "kind": "fid", "ckpt": str(ck), "tag": f"oracle_{ktag}", "configs": "euler:5", "n": n_std, "alpha": alpha, "guidance": "none", "w": 1.0, "c0": str(orc_pt), "csv": str(csv_p), "bs": bs, "deps": orc_dep})
        if not TEST_MODE:
            jobs.append({"id": f"{run_key}_{ktag}_orc_sde250_a1", "kind": "fid", "ckpt": str(ck), "tag": f"oracle_{ktag}", "configs": "sde:250", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(orc_pt), "csv": str(csv_p), "bs": bs, "deps": orc_dep})

        # 3. Online Prior w=1.0 (unguided)
        c0_w1 = str(pdir / "c0_gen_10k_w1.pt")
        d_w1 = [f"{run_key}_{ktag}_exp_w1"]
        if TEST_MODE:
            jobs.append({"id": f"{run_key}_{ktag}_p1_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": f"online_w1_{ktag}", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
            jobs.append({"id": f"{run_key}_{ktag}_p2_e5_a1", "kind": "fid", "ckpt": str(ck), "tag": f"priorcfg_w2_{ktag}", "configs": "euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(pdir / "c0_gen_10k_w2.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_{ktag}_exp_w2"]})
            continue

        # 50K / 100K unguided sweep
        jobs.append({"id": f"{run_key}_{ktag}_p1_e2345_a1", "kind": "fid", "ckpt": str(ck), "tag": f"online_w1_{ktag}", "configs": "euler:2,euler:3,euler:4,euler:5", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
        jobs.append({"id": f"{run_key}_{ktag}_p1_e2345_a8", "kind": "fid", "ckpt": str(ck), "tag": f"online_w1_{ktag}", "configs": "euler:2,euler:3,euler:4,euler:5", "n": n_std, "alpha": 8.0, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
        for alpha in (2.0, 4.0):
            jobs.append({"id": f"{run_key}_{ktag}_p1_e5_a{int(alpha)}", "kind": "fid", "ckpt": str(ck), "tag": f"online_w1_{ktag}", "configs": "euler:5", "n": n_std, "alpha": alpha, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
        for alpha in (1.0, 8.0):
            jobs.append({"id": f"{run_key}_{ktag}_p1_u5_a{int(alpha)}", "kind": "fid", "ckpt": str(ck), "tag": f"online_w1_{ktag}", "configs": "unipc:5", "n": n_std, "alpha": alpha, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})
        for alpha in (1.0, 2.0, 4.0, 8.0):
            jobs.append({"id": f"{run_key}_{ktag}_p1_sde250_a{int(alpha)}", "kind": "fid", "ckpt": str(ck), "tag": f"online_w1_{ktag}", "configs": "sde:250", "n": n_std, "alpha": alpha, "guidance": "none", "w": 1.0, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "deps": d_w1})

        # 4. Prior-CFG (+0 SiT NFEs!)
        if ktag == "50k":
            for w in (2.0, 3.0):
                wt = str(int(w))
                for alpha in (1.0, 8.0):
                    jobs.append({"id": f"{run_key}_50k_pcfg_w{wt}_e5_a{int(alpha)}", "kind": "fid", "ckpt": str(ck), "tag": f"priorcfg_w{wt}_50k", "configs": "euler:5", "n": n_std, "alpha": alpha, "guidance": "none", "w": 1.0, "c0": str(pdir / f"c0_gen_10k_w{wt}.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_50k_exp_w{wt}"]})
        else:
            for w in (1.5, 2.0, 3.0):
                wt = str(w).replace(".", "p").rstrip("0").rstrip("p") if w != int(w) else str(int(w))
                for alpha in (1.0, 8.0):
                    jobs.append({"id": f"{run_key}_100k_pcfg_w{wt}_e5_a{int(alpha)}", "kind": "fid", "ckpt": str(ck), "tag": f"priorcfg_w{wt}_100k", "configs": "euler:5", "n": n_std, "alpha": alpha, "guidance": "none", "w": 1.0, "c0": str(pdir / f"c0_gen_10k_w{wt}.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_100k_exp_w{wt}"]})
            for w in (1.25, 1.5, 2.0):
                wt = str(w).replace(".", "p").rstrip("0").rstrip("p") if w != int(w) else str(int(w))
                jobs.append({"id": f"{run_key}_100k_pcfg_w{wt}_sde250_a1", "kind": "fid", "ckpt": str(ck), "tag": f"priorcfg_w{wt}_100k", "configs": "sde:250", "n": n_std, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(pdir / f"c0_gen_10k_w{wt}.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_100k_exp_w{wt}"]})
            # 5. CFG_c vs class-CFG (100K, Euler-5)
            for gd in ("cfg_c", "cfg_y"):
                for w in (1.5, 2.0):
                    for alpha in (1.0, 8.0):
                        jobs.append({"id": f"{run_key}_100k_{gd}_w{str(w).replace('.','p')}_e5_a{int(alpha)}", "kind": "fid", "ckpt": str(ck), "tag": f"online_w1_100k", "configs": "euler:5", "n": n_std, "alpha": alpha, "guidance": gd, "w": w, "c0": c0_w1, "csv": str(csv_p), "bs": bs, "clip_div": True, "deps": d_w1})
            # 6. FID-50K SDE-250 at alpha=1 and dynamic best alpha
            jobs.append({"id": f"{run_key}_100k_sde250_a1_50k", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_100k", "configs": "sde:250", "n": n_50k, "alpha": 1.0, "guidance": "none", "w": 1.0, "c0": str(pdir / "c0_gen_50k_w1.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_100k_exp50k_w1"]})
            jobs.append({"id": f"{run_key}_100k_sde250_besta_50k", "kind": "fid", "ckpt": str(ck), "tag": "online_w1_100k", "configs": "sde:250", "n": n_50k, "alpha": 1.0, "pick_best_alpha_from": str(csv_p), "guidance": "none", "w": 1.0, "c0": str(pdir / "c0_gen_50k_w1.pt"), "csv": str(csv_p), "bs": bs, "deps": [f"{run_key}_100k_exp50k_w1", f"{run_key}_100k_p1_sde250_a1", f"{run_key}_100k_p1_sde250_a2", f"{run_key}_100k_p1_sde250_a4", f"{run_key}_100k_p1_sde250_a8"]})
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
        cmd = _eval_cmd_base(tmp_csv, OUT / "jobs" / f"work_{job['id']}") + [
            "--checkpoint", job["ckpt"], "--tag", job["tag"], "--configs", job["configs"],
            "--n", str(job["n"]), "--alpha", str(job["alpha"]),
            "--guidance", job["guidance"], "--cfg-scale", str(job["w"]),
            "--c0-override", job["c0"], "--batch", str(job["bs"]),
        ]
        if job.get("clip_div"):
            cmd.append("--clip-div")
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
            if any(not (jdir / f"{d}.done").is_file() for d in deps):
                continue
            try:
                fd = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
            except FileExistsError:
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
                raise
            finally:
                lock_p.unlink(missing_ok=True)
        if pending == 0:
            break
        if not did_work:
            time.sleep(5)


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
