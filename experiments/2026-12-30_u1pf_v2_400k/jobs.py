#!/usr/bin/env python3
"""Multi-GPU file-locked FID scorer for one milestone (EVAL_STEP). SiT always gets a clean CLS (alpha = inf). The c0 files come from prior_eval.py."""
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

KEY = "U1PF"
NAME = "u1pf_v2_b_400k"
RUN_MAP = {KEY: (NAME, "B")}
INF = float("inf")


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


# (c0 file, solver, n) ; c0 file: real | w1 | w1p5 | w1p75 (Euler-50 prior) | ...h20 (Heun-20 prior) ; "+cfg" adds class-CFG 1.5 at t <= 0.85
E10, E5, SDE = "euler:10", "euler:5", "sde:250"
CELLS = {
    50_000: [(c, E10, 10_000) for c in ("real", "w1", "w1p75")],
    100_000: [(c, E10, 10_000) for c in ("real", "w1", "w1p5", "w1p75", "w1p75h20")] + [(c, E5, 10_000) for c in ("w1p5", "w1p75")] + [(c, SDE, 10_000) for c in ("w1p75", "w1", "w1p5", "real")],
    200_000: [(c, E10, 10_000) for c in ("real", "w1", "w1p5", "w1p75")] + [(c, E5, 10_000) for c in ("w1p5", "w1p75")] + [(c, SDE, 10_000) for c in ("w1p75", "w1", "w1p5")],
    400_000: [("real", E10, 10_000)] + [(c, E10, 50_000) for c in ("w1p5", "w1p75", "w1", "w1p5h20", "w1p75h20")] + [(c, E5, 50_000) for c in ("w1p5", "w1p75", "w1")]
    + [("w1p75", SDE, 50_000), ("w1p5+cfg", SDE, 50_000), ("w1p5", SDE, 50_000), ("w1", SDE, 50_000), ("real", SDE, 10_000)],
}
if TEST_MODE:
    CELLS = {60: [("real", "euler:2", 64), ("w1p75h20", "euler:2", 64), ("w1p5+cfg", "sde:4", 64)]}


def build_jobs(run_key: str) -> list[dict[str, Any]]:
    step = int(os.environ["EVAL_STEP"])
    name, _ = RUN_MAP[run_key]
    ck = WORK / name / "checkpoints" / f"{step:07d}.pt"
    ev = OUT / name
    c0d = ev / f"c0_{step}"
    tag0 = f"{step // 1000}k" if step >= 1000 else str(step)
    jobs: list[dict[str, Any]] = []
    for c, cfg, n in CELLS[step]:
        src, cfg_y = c.replace("+cfg", ""), c.endswith("+cfg")
        assert (c0d / f"{src}.pt").is_file(), c0d / f"{src}.pt"
        tag = f"{tag0}|{src}" + ("|cfg1.5_t0.85" if cfg_y else "")
        _append_fid_job_or_sharded(jobs, {
            "id": f"{tag0}_{c.replace('+', '_')}_{cfg.replace(':', '')}_n{n}", "kind": "fid", "ckpt": str(ck), "tag": tag, "configs": cfg, "n": n, "alpha": INF,
            "guidance": "cfg_y" if cfg_y else "none", "w": 1.5 if cfg_y else 1.0, "cfg_tmax": 0.85 if cfg_y else 1.0, "c0": str(c0d / f"{src}.pt"),
            "csv": str(ev / "fid.csv"), "bs": 16 if TEST_MODE else 500, "compile_eval": not TEST_MODE, "deps": [],
        }, max(1, int(os.environ.get("EVAL_SHARDS", "1"))))
    return jobs


def _run_job(job: dict[str, Any], gpu: str, inproc_fid: bool = False) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    kind = job["kind"]
    if kind == "fid":
        tmp_csv = OUT / "jobs" / f"{job['id']}.csv"
        tmp_csv.unlink(missing_ok=True)
        cmd = _eval_cmd_base(tmp_csv, OUT / "jobs" / f"work_{job.get('work_id', job['id'])}") + [
            "--checkpoint", job["ckpt"], "--tag", job["tag"], "--configs", job["configs"],
            "--n", str(job["n"]), "--alpha", str(job["alpha"]),
            "--guidance", job["guidance"], "--cfg-scale", str(job["w"]),
            "--c0-override", job["c0"], "--batch", str(job["bs"]), "--cfg-tmax", str(job["cfg_tmax"]),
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
        if inproc_fid and not job.get("merge_shards"):
            import eval_unified
            eval_unified.main(cmd[2:])
        else:
            subprocess.run(cmd, check=True, env=env)
        if tmp_csv.is_file():
            _append_csv_locked(Path(job["csv"]), tmp_csv)
    else:
        raise ValueError(f"Unknown job kind: {kind}")


def cmd_worker(a: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    inproc_fid = os.environ.get("EVAL_INPROC", "1") == "1"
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
                _run_job(job, a.gpu, inproc_fid=inproc_fid)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pw = sub.add_parser("worker")
    pw.add_argument("--gpu", required=True)
    pw.add_argument("--run", required=True, choices=list(RUN_MAP))
    pw.set_defaults(fn=cmd_worker)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
