#!/usr/bin/env python3
"""Measurement queue. run.sh starts one `p33_jobs.py worker --gpu K --run R` per measuring GPU; several jobs or nodes may share $OUT.

A job needs one or more checkpoint files. It becomes ready as soon as they exist, so everything is measured while training goes on. Jobs are
claimed through O_EXCL files in $OUT/jobs, so any number of workers can run. A failed job is tried twice; its log tail goes into REPORT.md.
The report is rewritten after every job.

  p33_jobs.py list                 all jobs and their state
  p33_jobs.py worker --gpu K --run S1   take that experiment's ready jobs; waits for checkpoints only while its training is alive
  p33_jobs.py status               training progress and job counts
  p33_jobs.py retry                forget failures (after a fix), then start workers again
"""
from __future__ import annotations

import argparse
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
ROOT = Path(os.environ.get("ROOT", "/workspace/p33"))
OUT = Path(os.environ.get("OUT", ROOT / "out"))
PY = os.environ.get("PYBIN", sys.executable)
JOBS = OUT / "jobs"
REF_DIR = Path(os.environ.get("REF_DIR", ROOT / "refs"))
EVAL_DIR = Path(os.environ.get("EVAL_DIR", ROOT / "eval_assets"))
TEST = os.environ.get("P33_TEST") == "1"  # tiny sample counts, for the preflight only

RUNS = {  # name -> (run directory name, steps that are measured)
    "S1": ("siglip2_b_200k", (25_000, 50_000, 100_000, 200_000)),
    "S2": ("siglip2_b_dinorepa_200k", (25_000, 50_000, 100_000, 200_000)),
    "L": ("dino_l_400k", (100_000, 200_000, 300_000, 400_000)),
    "REF": ("", (25_000, 50_000, 100_000, 200_000)),  # finished DINOv2 CoREG-Full SiT-B/2: matched-step baseline for S1 and S2
}
REF_REPR_ONLY = (300_000, 400_000)  # DINOv2 encoders co-trained with SiT-B, compared with the encoder co-trained with SiT-L
if TEST:
    RUNS = {k: (v[0], (25_000,) if k == "REF" else (20,)) for k, v in RUNS.items()}  # smoke checkpoints are at step 20
    REF_REPR_ONLY = ()


def ckpt(run: str, step: int) -> Path:
    if TEST and run == "REF":
        step = 25_000
    return REF_DIR / f"dino_coreg_b_{step:07d}.pt" if run == "REF" else ROOT / "work" / "runs" / RUNS[run][0] / "checkpoints" / f"{step:07d}.pt"


def build() -> list[dict]:
    e = os.environ
    tools = ["--repa-dir", e.get("REPA_DIR", ""), "--gd-dir", e.get("GD_DIR", ""), "--adm-dir", e.get("ADM_DIR", ""), "--adm-python", e.get("ADM_PYTHON", "")]
    n10, n50 = ("200", "200") if TEST else ("10000", "50000")
    J: list[dict] = []

    def add(name, run, step, prio, est, cmd, needs=None):
        J.append(dict(id=f"{run}_{step:07d}_{name}", run=run, step=step, prio=prio, est=est, cmd=[str(c) for c in cmd], needs=[str(p) for p in (needs or [ckpt(run, step)])]))

    for run, (_, steps) in RUNS.items():
        k = 3.5 if run == "L" else 1.0  # relative cost of one SiT forward
        for s in steps:
            ck, last, d = ckpt(run, s), s == steps[-1], OUT / "fid" / run

            def fid(name, prio, configs, *extra, n=n10):
                f = sum(int(c.split(":")[1]) for c in configs.split(","))
                est = (f * k * 0.055 * (2 if "--cfg" in extra else 1) + 2.2 * len(configs.split(","))) * int(n) / 10_000
                if TEST:  # one job of every kind, few steps; the SDE sampler has no short version
                    if name not in ("few", "few_a2", "cfg2.3_few", "sde250", "sde250_a2"):
                        return
                    configs = ",".join([c for c in configs.split(",") if int(c.split(":")[1]) <= 3 or c.startswith("sde")][:3])
                add(name, run, s, prio, round(est), [PY, HERE / "p31_evaluate.py", "--checkpoint", ck, "--step", s, "--n", n, "--configs", configs, "--csv", d / f"{s:07d}_{name}.csv",
                    "--out", ROOT / "samples" / f"{run}_{s:07d}_{name}", "--reg-dir", e.get("REG_DIR", ""), *tools, "--clip-div", *(["--batch", 50] if TEST else []), *extra], )

            fid("few", 10, "euler:2,euler:3,euler:4,euler:5,euler:15,unipc:2,unipc:3,unipc:4,unipc:5", "--save-sem", OUT / "sem" / run)
            fid("euler250", 20, "euler:250", "--save-sem", OUT / "sem" / run)
            fid("sde250", 30, "sde:250")
            add("repr", run, s, 12, 6, [PY, HERE / "p33_repr.py", "one", "--checkpoint", ck, "--label", run, "--step", s, "--eval-dir", EVAL_DIR, "--out", OUT / "repr" / f"{run}_{s:07d}.json"])
            add("gradaudit", run, s, 14, 4, [PY, HERE / "p31_grad_audit.py", "--checkpoint", ck, "--step", s, "--eval-dir", EVAL_DIR, "--repa-dir", e.get("REPA_DIR", ""),
                "--bs", 64, *(["--batches", 2] if TEST else []), "--out", OUT / "grad" / f"{run}_{s:07d}.jsonl"])
            add("mechanism", run, s, 16, round(8 * k), [PY, HERE / "p31_mechanism.py", "--checkpoint", ck, "--step", s, "--eval-dir", EVAL_DIR, "--repa-dir", e.get("REPA_DIR", ""),
                "--out", OUT / "mechanism" / f"{run}_{s:07d}.json", *(["--n-util", 64, "--n-gen", 100, "--n-traj", 50, "--bs", 50] if TEST else ["--n-util", 512, "--n-gen", 1000, "--n-traj", 500])])
            add("diagnose", run, s, 18, round(8 * k), [PY, HERE / "diagnose.py", "--checkpoint", ck, "--step", s, "--run", run, "--repa-dir", e.get("REPA_DIR", ""), "--asset", EVAL_DIR / "imagenette500_swap_u8.pt",
                "--out", OUT / "diag" / run, "--repo", "none", "--entity", "none", "--project", "none", "--group", "none", "--no-publish", *(["--smoke"] if TEST else [])])
            add("semcov", run, s, 40, round(2 * k), [PY, HERE / "p31_semcov.py", "--checkpoint", ck, "--label", run, "--arm", "full", "--eval-dir", EVAL_DIR, "--repa-dir", e.get("REPA_DIR", ""),
                "--sem", OUT / "sem" / run, "--out", OUT / "semcov" / f"{run}_{s:07d}.json", *(["--nfes", 3, 5, "--n", 4000] if TEST else [])])
            if run != "REF":
                few = "euler:2,euler:3,euler:4,euler:5,unipc:3,unipc:5"
                late = {"S1": (100_000, 200_000), "S2": (100_000, 200_000), "L": (200_000, 300_000, 400_000)}[run]
                full = last  # the complete alpha / CFG / SDE matrix of the SiT-B/2 400K study
                for a in (2, 4, 8) if not full else (2, 4, 8, 1.5, 3, 6):
                    if run != "L" or s in late or a == 2:
                        fid(f"few_a{a:g}", 32, few + (",euler:15" if full else ""), "--alpha", a)
                if s in late or TEST:
                    fid("euler250_a2", 34, "euler:250", "--alpha", 2)
                    fid("cfg2.3_few", 36, "euler:3,euler:5,euler:15,unipc:3,unipc:5", "--cfg", 2.3, "--g-high", 0.85)
                if full:
                    for a in (4, 8, 1.5, 3, 6) if run == "L" else (4, 8):
                        fid(f"euler250_a{a:g}", 50, "euler:250", "--alpha", a)
                    fid("cfg2.3_euler250", 38, "euler:250", "--cfg", 2.3, "--g-high", 0.85)
                    fid("cfg2.3_sde250", 39, "sde:250", "--cfg", 2.3, "--g-high", 0.85)
                    for a in (2, 4, 8) if run == "L" else (2,):
                        fid(f"sde250_a{a:g}", 55, "sde:250", "--alpha", a)
                    for a in (1, 2, 4, 8) if run == "L" else ():
                        fid(f"match_a{a}", 57, "euler:6,euler:10", "--alpha", a)
                    add("latency", run, s, 58, 5, [PY, HERE / "p33_latency.py", "--run", f"{run}_{s:07d}", "--checkpoint", ck, "--repa-dir", e.get("REPA_DIR", ""), "--reg-dir", e.get("REG_DIR", ""),
                        "--out", OUT / "latency" / f"{run}_{s:07d}.json", *(["--quick"] if TEST else [])])
                    for nfe in ((3,) if TEST else (3, 5)) if run == "L" else ():
                        add(f"bon_nfe{nfe}", run, s, 60, round(45 + 12 * nfe * k / 3), [PY, HERE / "p31_bon.py", "--nfe", nfe, "--checkpoint", ck, "--step", s, "--tag", f"{run}_{s:07d}_nfe{nfe}", "--out", OUT / "bon", "--repa-dir",
                            e.get("REPA_DIR", ""), "--gd-dir", e.get("GD_DIR", ""), "--adm-dir", e.get("ADM_DIR", ""), "--adm-python", e.get("ADM_PYTHON", ""), "--adm-cache", e.get("ADM_CACHE_DIR") or OUT / "adm_cache", *(["--prompts", 200, "--nmax", 4] if TEST else [])])
                if (s == 100_000 and run != "L") or full or (run == "L" and s == 100_000):
                    fid("fid50k_sde250", 45, "sde:250", n=n50)
                    fid("fid50k_few", 46, "euler:3,euler:5", n=n50)
    for s in REF_REPR_ONLY:
        add("repr", "REF", s, 12, 6, [PY, HERE / "p33_repr.py", "one", "--checkpoint", ckpt("REF", s), "--label", "REF", "--step", s, "--eval-dir", EVAL_DIR, "--out", OUT / "repr" / f"REF_{s:07d}.json"])
    for owner, pairs in (("S1", (("SigLIP2-S1", "S1"), ("DINOv2", "REF"))), ("S2", (("SigLIP2-S2", "S2"), ("DINOv2", "REF"))), ("REF", (("SigLIP2-S1", "S1"), ("SigLIP2-S2", "S2"), ("DINOv2", "REF")))):
        for s in RUNS["S1"][1]:
            c = {n: ckpt(r, s) for n, r in pairs}
            add("cross", owner, s, 13, 4, [PY, HERE / "p33_repr.py", "cross", "--encoders", *[f"{n}={p}" for n, p in c.items()], "--step", s, "--eval-dir", EVAL_DIR, "--out", OUT / "cross" / f"{owner}_{s:07d}.json"], list(c.values()))
    for s in RUNS["L"][1]:
        c = {"DINOv2-SiTL": ckpt("L", s), "DINOv2-SiTB": ckpt("REF", s)}
        add("cross", "L", s, 13, 3, [PY, HERE / "p33_repr.py", "cross", "--encoders", *[f"{n}={p}" for n, p in c.items()], "--step", s, "--eval-dir", EVAL_DIR, "--out", OUT / "cross" / f"L_{s:07d}.json"], list(c.values()))
    ids = [j["id"] for j in J]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    return J


# ------------------------------------------------------------------ state
def f_(j, kind) -> Path:
    return JOBS / f"{j['id']}.{kind}"


def alive(p: Path, seconds: int = 900) -> bool:
    """Claims and trainings touch their file every minute; a file older than 15 minutes belongs to a job that was killed."""
    try:
        return time.time() - p.stat().st_mtime < seconds
    except OSError:
        return False


def state(j) -> str:
    if f_(j, "done").is_file():
        return "done"
    if f_(j, "failed").is_file():
        return "failed"
    if f_(j, "claim").is_file() and alive(f_(j, "claim")):
        return "running"
    if all(Path(p).is_file() for p in j["needs"]):
        return "ready"
    return "impossible" if any(not Path(p).is_file() and training_over(Path(p)) for p in j["needs"]) else "waiting"


def training_over(p: Path) -> bool:
    """True if the missing checkpoint will never appear: its training ended, or it is a reference file that was not fetched."""
    return p.parent == REF_DIR or (OUT / "train_state" / f"{p.parent.parent.name}.ended").is_file()


def coming(j) -> bool:
    """Worth waiting for: every missing checkpoint belongs to a training that is running now."""
    return all(Path(p).is_file() or alive(OUT / "train_state" / f"{Path(p).parent.parent.name}.alive") for p in j["needs"])


def claim(j) -> bool:
    c = f_(j, "claim")
    with open(JOBS / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if state(j) != "ready":
            return False
        c.write_text(json.dumps({"pid": os.getpid(), "host": os.uname().nodename, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "start": time.time()}))
    return True


def report() -> None:
    with open(JOBS / ".report.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        r = subprocess.run([PY, str(HERE / "p33_report.py")], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        if r.returncode:
            (OUT / "report_error.log").write_text(r.stdout + r.stderr)
            print("[worker] report failed, see out/report_error.log", flush=True)


def worker(gpu: str, run: str | None) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    JOBS.mkdir(parents=True, exist_ok=True)
    child: list[subprocess.Popen] = []
    held: list[Path] = []

    def stop(*_):
        for c in child:
            os.killpg(c.pid, signal.SIGTERM)
        for c in held:  # give the job back at once instead of after the heartbeat timeout
            c.unlink(missing_ok=True)
        sys.exit(143)
    for sg in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sg, stop)
    idle = 0
    while True:
        J = [j for j in build() if run in (None, j["run"])]
        st = {j["id"]: state(j) for j in J}
        ready = sorted((j for j in J if st[j["id"]] == "ready"), key=lambda j: (j["prio"], -j["step"], -j["est"]))
        if not any(v in ("running", "ready") or (v == "waiting" and not TEST and coming(j)) for j, v in zip(J, st.values())):
            break
        job = next((j for j in ready if claim(j)), None)
        if job is None:
            idle += 1
            time.sleep(2 if TEST else 20)
            continue
        idle, logp = 0, JOBS / f"{job['id']}.log"
        tries = int(f_(job, "tries").read_text()) if f_(job, "tries").is_file() else 0
        for d in ("grad", "repr", "mechanism", "semcov", "cross", "bon", "sem", "fid", "diag", "latency"):
            (OUT / d).mkdir(parents=True, exist_ok=True)
        print(f"[worker {gpu}] {time.strftime('%F %T')} start {job['id']} (try {tries + 1})", flush=True)
        t0 = time.time()
        with open(logp, "a") as lf:
            lf.write(f"\n$ {shlex.join(job['cmd'])}\n")
            lf.flush()
            p = subprocess.Popen(job["cmd"], cwd=HERE, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            child[:], held[:] = [p], [f_(job, "claim")]
            while True:
                try:
                    rc = p.wait(60)
                    break
                except subprocess.TimeoutExpired:
                    f_(job, "claim").touch()
            child.clear()
            held.clear()
        info = json.dumps({"rc": rc, "seconds": round(time.time() - t0), "gpu": gpu, "end": time.time()})
        if rc == 0:
            f_(job, "done").write_text(info)
        else:
            f_(job, "tries").write_text(str(tries + 1))
            if tries + 1 >= 2:
                f_(job, "failed").write_text(info)
        f_(job, "claim").unlink(missing_ok=True)
        print(f"[worker {gpu}] {time.strftime('%F %T')} {'done' if rc == 0 else 'FAILED'} {job['id']} {time.time() - t0:.0f}s", flush=True)
        report()
    print(f"[worker {gpu}] nothing left", flush=True)
    report()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("worker", "list", "status", "retry"))
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--run", default=None, choices=tuple(RUNS))
    a = ap.parse_args()
    JOBS.mkdir(parents=True, exist_ok=True)
    if a.cmd == "worker":
        worker(a.gpu, a.run)
    elif a.cmd == "retry":
        for p in (*JOBS.glob("*.failed"), *JOBS.glob("*.tries")):
            p.unlink()
            print("cleared", p.name)
    elif a.cmd == "status":
        import csv
        J = build()
        for k, (name, steps) in RUNS.items():
            st = [state(j) for j in J if j["run"] == k]
            p, msg = ROOT / "work" / "runs" / name / "train_log.csv", "checkpoints fetched, nothing to train"
            if name:
                t = list(csv.DictReader(open(p))) if p.is_file() else []
                e, h = OUT / "train_state" / f"{name}.ended", OUT / "train_state" / f"{name}.alive"
                sps = float(t[-1]["steps_per_sec"]) if t else 0
                msg = (f"step {t[-1]['step']}/{steps[-1]}  {sps:.2f} it/s  " + (f"{(steps[-1] - int(t[-1]['step'])) / sps / 3600:.1f} h left  " if sps else "") if t else "no steps yet  ") \
                    + (e.read_text().strip() if e.is_file() else "running" if alive(h) else "not running")
            print(f"{k:4s}{name or 'dino_b_ref':26s}{msg}\n      measurements: " + ", ".join(f"{x} {st.count(x)}" for x in ("done", "running", "ready", "waiting", "failed", "impossible") if x in st))
    else:
        J = build()
        for j in sorted(J, key=lambda j: (j["run"], j["step"], j["prio"])):
            print(f"{state(j):10s} {j['est']:4d} min  {j['id']}")
        print(f"{len(J)} jobs, about {sum(j['est'] for j in J) / 60:.0f} GPU-hours")
