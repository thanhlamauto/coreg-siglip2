#!/usr/bin/env python3
"""Upload milestone checkpoints, logs and FID tables to Hugging Face from OUTSIDE the DDP loop.

    ROOT=/data HF_TOKEN_FILE=~/.hf_token setsid -f $ROOT/venv/bin/python hf_sidecar.py coprior_30m_b_400k \\
        --repo USER/REPO --prefix runs/coprior_30m_b_400k > sidecar.log 2>&1 < /dev/null

Never uploads latest.pt. `touch $OUT/SIDECAR_FINISH` makes it do one last pass, check sizes on the Hub and exit (rc 0 = all match).
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import HfApi  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--repo", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--every", type=int, default=60)
a = ap.parse_args()
ROOT = Path(os.environ["ROOT"])
W = Path(os.environ.get("WORK", ROOT / "work_20261225")) / a.run
OUT = Path(os.environ.get("OUT", ROOT / "out_20261225"))
api = HfApi(token=Path(os.environ["HF_TOKEN_FILE"]).expanduser().read_text().strip())
state_p = OUT / "hf_sidecar_state.json"
state = json.loads(state_p.read_text()) if state_p.is_file() else {}


def targets() -> dict[str, Path]:
    t = {f"checkpoints/{p.name}": p for p in (W / "checkpoints").glob("0*.pt")}
    t |= {f"train/{n}": W / n for n in ("train_log.csv", "cooldown_log.csv", "diag.jsonl", "config.json") if (W / n).is_file()}
    t |= {f"eval/{p.name}": p for p in (OUT / a.run).glob("*.*") if p.suffix in (".csv", ".json")}
    t |= {f"eval/logs/{p.name}": p for p in (OUT / "logs").glob("*.log")}
    if (OUT / "REPORT.md").is_file():
        t["eval/REPORT.md"] = OUT / "REPORT.md"
    return t


def sig(p: Path) -> str:
    s = p.stat()
    return f"{s.st_size}:{s.st_mtime_ns}"


small_t = 0.0
while True:
    final = (OUT / "SIDECAR_FINISH").exists()
    small = final or time.time() - small_t > 900  # logs change all the time: every 15 min is enough
    ok = True
    for dst, p in targets().items():
        if state.get(dst) == sig(p) or not (small or dst.startswith("checkpoints/") or "/fid_" in dst):
            continue
        try:
            s = sig(p)
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{a.prefix}/{dst}", repo_id=a.repo)
            state[dst] = s
            state_p.write_text(json.dumps(state))
            print(time.strftime("%H:%M:%S"), "HF", dst, flush=True)
        except Exception as e:
            ok = False
            print(time.strftime("%H:%M:%S"), "RETRY LATER", dst, type(e).__name__, str(e)[:200], flush=True)
    if small:
        small_t = time.time()
    if final and ok:
        t = targets()
        info = {x.path: x.size for x in api.get_paths_info(a.repo, [f"{a.prefix}/{d}" for d in t])}
        bad = [d for d, p in t.items() if info.get(f"{a.prefix}/{d}") != p.stat().st_size]
        print("SIDECAR_DONE", len(t), "files", "MISMATCH " + str(bad) if bad else "all sizes match", flush=True)
        raise SystemExit(1 if bad else 0)
    time.sleep(a.every)
