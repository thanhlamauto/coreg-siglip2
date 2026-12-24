#!/usr/bin/env python3
"""Parallel O_EXCL Evaluation Queue for the 2026-12-23 No-L_sem + SC 100K Campaign.

Usage:
  jobs_20261223.py list
  jobs_20261223.py worker --gpu 0 [--run R1B]
  jobs_20261223.py status
  jobs_20261223.py retry
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ROOT", HERE / "workdir"))
WORK = Path(os.environ.get("WORK", ROOT / "work_20261223"))
OUT = Path(os.environ.get("OUT", ROOT / "out_20261223"))
PY = os.environ.get("PYBIN", sys.executable)
EVAL_DIR = Path(os.environ.get("EVAL_DIR", ROOT / "eval_assets"))
REF_DIR = Path(os.environ.get("REF_DIR", ROOT / "refs"))
JOBS = OUT / "jobs"
TEST = os.environ.get("COREG_TEST") == "1"

RUN_DIRS = {
    "R1B": "run1_nolsem_sc_b",
    "R1XL": "run1_nolsem_sc_xl",
    "R2B": "run2_coreg_full_sc_b",
    "R3B": "run3_norepa_dino_b",
}


def _s1_ckpt(run: str) -> Path:
    step = 20 if TEST else 100_000
    return WORK / RUN_DIRS[run] / "stage1" / "checkpoints" / f"{step:07d}.pt"


def _variant_specs(run: str) -> list[dict]:
    """All evaluated variants for a run (label, ckpt, head_ema, c0_override, is_primary_50k)."""
    rdir = WORK / RUN_DIRS[run]
    if run == "R2B":
        step = 20 if TEST else 100_000
        return [dict(v="100k", ckpt=rdir / "stage1" / "checkpoints" / f"{step:07d}.pt", head_ema="none", c0="", p50=True)]
    if TEST:
        return [
            dict(v="s2a", ckpt=rdir / "stage2a" / "checkpoints" / "0000040.pt", head_ema="ema_0999", c0="", p50=True),
            dict(v="s2b_105k", ckpt=rdir / "stage2b" / "checkpoints" / "0000040.pt", head_ema="ema_0999", c0="", p50=False),
            dict(v="s2c", ckpt=rdir / "stage1" / "checkpoints" / "0000020.pt", head_ema="none", c0=str(rdir / "stage2c" / "c0_gen_10k.pt"), p50=False),
        ]
    return [
        dict(v="s2a", ckpt=rdir / "stage2a" / "checkpoints" / "0105000.pt", head_ema="ema_0999", c0="", p50=False),
        dict(v="s2b_105k", ckpt=rdir / "stage2b" / "checkpoints" / "0105000.pt", head_ema="ema_0999", c0="", p50=True),
        dict(v="s2b_110k", ckpt=rdir / "stage2b" / "checkpoints" / "0110000.pt", head_ema="ema_0999", c0="", p50=True),
        dict(v="s2b_115k", ckpt=rdir / "stage2b" / "checkpoints" / "0115000.pt", head_ema="ema_0999", c0="", p50=True),
        dict(v="s2b_hi110k", ckpt=rdir / "stage2b_hi" / "checkpoints" / "0110000.pt", head_ema="ema_0999", c0="", p50=True),
        dict(v="s2c", ckpt=rdir / "stage1" / "checkpoints" / "0100000.pt", head_ema="none", c0=str(rdir / "stage2c" / "c0_gen_10k.pt"), p50=True, c0_50k=str(rdir / "stage2c" / "c0_gen_50k.pt")),
    ]


def build() -> list[dict]:
    e = os.environ
    adm_args = [
        "--repa-dir", e.get("REPA_DIR", ""),
        "--gd-dir", e.get("GD_DIR", ""),
        "--adm-dir", e.get("ADM_DIR", ""),
        "--adm-cache", e.get("ADM_CACHE_DIR", str(OUT / "adm_cache")),
        "--adm-python", e.get("ADM_PYTHON", ""),
    ]
    n10, n50 = ("200", "200") if TEST else ("10000", "50000")
    alphas = (1, 8) if TEST else (1, 2, 4, 8)
    cfgs_w = (2.0,) if TEST else (1.5, 2.0, 3.0)
    J: list[dict] = []

    def add(jid: str, run: str, prio: int, est: int, cmd: list, needs: list[Path]):
        J.append(dict(id=jid, run=run, prio=prio, est=est, cmd=[str(x) for x in cmd], needs=[str(p) for p in needs]))

    # Frozen DINOv2 anatomy baseline (owner=R1B)
    add(
        "GLOBAL_anatomy_frozen", "R1B", 5, 3,
        [PY, HERE / "eval_unified.py", "anatomy", "--checkpoint", "frozen", "--label", "frozen_dinov2",
         "--eval-dir", EVAL_DIR, "--out", OUT / "anatomy" / "frozen_dinov2.json"],
        [EVAL_DIR / "in1k_bal_5k.pt"],
    )
    ref_full = REF_DIR / "dino_coreg_b_0100000.pt"
    if ref_full.is_file():
        add(
            "GLOBAL_anatomy_coreg_full_100k", "R1B", 6, 3,
            [PY, HERE / "eval_unified.py", "anatomy", "--checkpoint", ref_full, "--label", "coreg_full_100k_ref",
             "--no-sc", "--eval-dir", EVAL_DIR, "--out", OUT / "anatomy" / "coreg_full_100k_ref.json"],
            [ref_full, EVAL_DIR / "in1k_bal_5k.pt"],
        )

    for run in RUN_DIRS:
        k = 2.6 if run == "R1XL" else 1.0
        s1_ck = _s1_ckpt(run)
        csv_p = OUT / "fid" / f"{run}.csv"
        work_eval = OUT / "tmp_eval" / run

        # 1. Anatomy + Eigenbands (top 1-16, mid 17-64, extra 65-128, tail 129-768)
        add(
            f"{run}_anatomy", run, 8, 4,
            [PY, HERE / "eval_unified.py", "anatomy", "--checkpoint", s1_ck, "--label", run,
             "--eval-dir", EVAL_DIR, "--out", OUT / "anatomy" / f"{run}.json"],
            [s1_ck, EVAL_DIR / "in1k_bal_5k.pt"],
        )

        # 2. gt_corrupted Oracle on Stage 1 100K (R1B, R1XL, R3B)
        if run != "R2B":
            orc_pt = OUT / "oracle" / f"{run}_c0_real_10k.pt"
            add(
                f"{run}_oracle_prep", run, 9, 3,
                [PY, HERE / "eval_unified.py", "oracle-prep", "--checkpoint", s1_ck, "--eval-dir", EVAL_DIR, "--out", orc_pt],
                [s1_ck],
            )
            for a_v in (1, 8):
                add(
                    f"{run}_oracle_a{a_v}", run, 18, round(10 * k),
                    [PY, HERE / "eval_unified.py", "fid", "--checkpoint", s1_ck, "--tag", f"{run}_oracle",
                     "--configs", "euler:5,euler:250", "--n", n10, "--alpha", a_v, "--c0-override", orc_pt,
                     "--csv", csv_p, "--out", work_eval, *adm_args],
                    [s1_ck, orc_pt],
                )

        # 3. Variant evaluations: alpha-sweep, CFG_c vs class-CFG, FID-50K SDE-250
        for sp in _variant_specs(run):
            v, ck, he, c0 = sp["v"], sp["ckpt"], sp["head_ema"], sp["c0"]
            tag = f"{run}_{v}"
            needs = [ck] + ([Path(c0)] if c0 else [])
            base_args = [
                PY, HERE / "eval_unified.py", "fid", "--checkpoint", ck, "--tag", tag,
                "--head-ema", he, *(["--c0-override", c0] if c0 else []),
                "--csv", csv_p, "--out", work_eval, *adm_args,
            ]
            # 3a. Alpha sweep on Euler 2/3/4/5 + UniPC-2 5 + SDE-250 (FID-10K)
            for a_v in alphas:
                add(
                    f"{tag}_few_a{a_v}", run, 12 if a_v in (1, 8) else 15, round(5 * k),
                    [*base_args, "--configs", "euler:2,euler:3,euler:4,euler:5,unipc:5", "--n", n10, "--alpha", a_v],
                    needs,
                )
                add(
                    f"{tag}_sde250_a{a_v}", run, 20 if a_v == 1 else 22, round(12 * k),
                    [*base_args, "--configs", "sde:250", "--n", n10, "--alpha", a_v],
                    needs,
                )

            # 3b. CFG_c vs class-CFG (w in {1.5, 2.0, 3.0}) with CLIP Vendi
            cfg_alphas = (1, 8)
            for guid in ("cfg_c", "cfg_y"):
                for w_v in cfgs_w:
                    for a_v in cfg_alphas:
                        add(
                            f"{tag}_{guid}_w{w_v:g}_few_a{a_v}", run, 26, round(8 * k),
                            [*base_args, "--configs", "euler:5,unipc:5", "--n", n10, "--alpha", a_v,
                             "--guidance", guid, "--cfg-scale", w_v, "--clip-div"],
                            needs,
                        )
                    add(
                        f"{tag}_{guid}_w{w_v:g}_sde250_a1", run, 34, round(24 * k),
                        [*base_args, "--configs", "sde:250", "--n", n10, "--alpha", 1,
                         "--guidance", guid, "--cfg-scale", w_v, "--clip-div"],
                        needs,
                    )

            # 3c. Official FID-50K SDE-250 at alpha=1 and dynamic best alpha
            if sp["p50"]:
                c0_50 = sp.get("c0_50k", c0)
                needs50 = [ck] + ([Path(c0_50)] if c0_50 else [])
                args50 = [
                    PY, HERE / "eval_unified.py", "fid", "--checkpoint", ck, "--tag", tag,
                    "--head-ema", he, *(["--c0-override", c0_50] if c0_50 else []),
                    "--csv", csv_p, "--out", work_eval, *adm_args,
                ]
                add(f"{tag}_fid50k_sde250_a1", run, 30, round(55 * k), [*args50, "--configs", "sde:250", "--n", n50, "--alpha", 1], needs50)
                sde_needs = needs50 + [JOBS / f"{tag}_sde250_a{a_v}.done" for a_v in alphas]
                add(
                    f"{tag}_fid50k_sde250_besta", run, 32, round(55 * k),
                    [*args50, "--configs", "sde:250", "--n", n50, "--pick-best-alpha-from", csv_p,
                     "--pick-solver", "sde", "--pick-nfe", 250, "--skip-if-alpha-is-one"],
                    sde_needs,
                )

    # 4. Cross-Ridge R^2 across Run 1 <-> Run 3 <-> CoREG-Full 100K (+ Run 2 + Frozen)
    enc_pairs = [
        f"R1B={_s1_ckpt('R1B')}",
        f"R3B={_s1_ckpt('R3B')}",
        "Frozen=frozen",
    ]
    needs_cr = [_s1_ckpt("R1B"), _s1_ckpt("R3B"), EVAL_DIR / "in1k_bal_5k.pt"]
    if ref_full.is_file():
        enc_pairs.append(f"CoREG_Full_100K:nosc={ref_full}")
        needs_cr.append(ref_full)
    if _s1_ckpt("R2B").is_file():
        enc_pairs.append(f"R2B={_s1_ckpt('R2B')}")
        needs_cr.append(_s1_ckpt("R2B"))
    add(
        "GLOBAL_cross_ridge_r1_r3_full", "R1B", 16, 6,
        [PY, HERE / "eval_unified.py", "cross-ridge", "--encoders", *enc_pairs,
         "--eval-dir", EVAL_DIR, "--out", OUT / "anatomy" / "cross_ridge_r1_r3_full.json"],
        needs_cr,
    )
    return J


def _f(j: dict, kind: str) -> Path:
    return JOBS / f"{j['id']}.{kind}"


def _alive(p: Path, seconds: int = 900) -> bool:
    try:
        return time.time() - p.stat().st_mtime < seconds
    except OSError:
        return False


def state(j: dict) -> str:
    if _f(j, "done").is_file():
        return "done"
    if _f(j, "failed").is_file():
        return "failed"
    if _alive(_f(j, "claim")):
        return "running"
    if all(Path(p).is_file() for p in j["needs"]):
        return "ready"
    return "waiting"


def _run_alive(run: str) -> bool:
    rname = RUN_DIRS[run]
    ended = OUT / "train_state" / f"{rname}.ended"
    alive = OUT / "train_state" / f"{rname}.alive"
    return (not ended.is_file()) and _alive(alive, 1800)


def _claim(j: dict) -> bool:
    c = _f(j, "claim")
    if _alive(c):
        return False
    c.unlink(missing_ok=True)
    try:
        fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {time.time():.0f}\n".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def _report() -> None:
    lock = OUT / ".report.lock"
    OUT.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        r = subprocess.run([PY, str(HERE / "report_20261223.py")], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        if r.returncode:
            (OUT / "report_error.log").write_text(r.stdout + r.stderr)


def worker(gpu: str, run: str | None) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    JOBS.mkdir(parents=True, exist_ok=True)
    held: list[Path] = []
    child: list[subprocess.Popen] = []

    def stop(*_):
        for c in child:
            os.killpg(c.pid, signal.SIGTERM)
        for p in held:
            p.unlink(missing_ok=True)
        sys.exit(143)

    for sg in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sg, stop)

    while True:
        J = [j for j in build() if run in (None, j["run"])]
        st = {j["id"]: state(j) for j in J}
        ready = sorted((j for j in J if st[j["id"]] == "ready"), key=lambda j: (j["prio"], j["est"]))
        any_coming = any(
            st[j["id"]] in ("running", "ready") or (st[j["id"]] == "waiting" and (not TEST) and _run_alive(j["run"]))
            for j in J
        )
        if not ready and not any_coming:
            break
        job = next((j for j in ready if _claim(j)), None)
        if job is None:
            time.sleep(2 if TEST else 20)
            continue
        logp = JOBS / f"{job['id']}.log"
        tries = int(_f(job, "tries").read_text()) if _f(job, "tries").is_file() else 0
        print(f"[worker {gpu}] {time.strftime('%F %T')} start {job['id']} (try {tries + 1})", flush=True)
        t0 = time.time()
        with open(logp, "a") as lf:
            lf.write(f"\n$ {shlex.join(job['cmd'])}\n")
            lf.flush()
            p = subprocess.Popen(job["cmd"], cwd=HERE, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            child[:], held[:] = [p], [_f(job, "claim")]
            while True:
                try:
                    rc = p.wait(60)
                    break
                except subprocess.TimeoutExpired:
                    _f(job, "claim").touch()
            child.clear()
            held.clear()
        info = json.dumps({"rc": rc, "seconds": round(time.time() - t0), "gpu": gpu})
        if rc == 0:
            _f(job, "done").write_text(info)
        else:
            _f(job, "tries").write_text(str(tries + 1))
            if tries + 1 >= 2:
                _f(job, "failed").write_text(info)
        _f(job, "claim").unlink(missing_ok=True)
        print(f"[worker {gpu}] {time.strftime('%F %T')} {'done' if rc == 0 else 'FAILED'} {job['id']} {time.time() - t0:.0f}s", flush=True)
        _report()
    _report()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("worker", "list", "status", "retry"))
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--run", default=None, choices=tuple(RUN_DIRS))
    a = ap.parse_args()
    JOBS.mkdir(parents=True, exist_ok=True)
    if a.cmd == "worker":
        worker(a.gpu, a.run)
    elif a.cmd == "retry":
        for p in (*JOBS.glob("*.failed"), *JOBS.glob("*.tries")):
            p.unlink()
            print("cleared", p.name)
    elif a.cmd == "status":
        J = build()
        for r, rname in RUN_DIRS.items():
            st = [state(j) for j in J if j["run"] == r]
            p = WORK / rname / "stage1" / "train_log.csv"
            rows = list(csv.DictReader(open(p))) if p.is_file() else []
            last = rows[-1] if rows else {}
            msg = f"step {last.get('step', '0')} {last.get('steps_per_sec', '0')} it/s" if last else "not started"
            print(f"{r:5s} {rname:22s} {msg:24s} | " + ", ".join(f"{x}={st.count(x)}" for x in ("done", "running", "ready", "waiting", "failed") if x in st))
    else:
        J = build()
        for j in sorted(J, key=lambda x: (x["prio"], x["run"], x["id"])):
            print(f"{state(j):8s} p={j['prio']:2d} {j['est']:3d}m  {j['id']}")
        print(f"Total: {len(J)} jobs")


if __name__ == "__main__":
    main()
