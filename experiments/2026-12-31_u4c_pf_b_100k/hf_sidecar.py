#!/usr/bin/env python3
"""Upload milestone checkpoints, logs and FID tables to Hugging Face from OUTSIDE the DDP loop.

    ROOT=/data HF_TOKEN_FILE=~/.hf_token setsid -f $ROOT/venv/bin/python hf_sidecar.py u4c_pf_b_100k \\
        --repo USER/REPO --prefix runs/u4c_pf_b_100k > sidecar.log 2>&1 < /dev/null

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
ap.add_argument("--create", choices=("public", "private"), help="create the model repo first if it does not exist")
a = ap.parse_args()
ROOT = Path(os.environ["ROOT"])
W = Path(os.environ.get("WORK", ROOT / "work_20261225")) / a.run
OUT = Path(os.environ.get("OUT", ROOT / "out_20261225"))
_tf = os.environ.get("HF_TOKEN_FILE")
api = HfApi(token=Path(_tf).expanduser().read_text().strip() if _tf else None)  # None: HF_TOKEN or the saved login
if a.create:
    api.create_repo(a.repo, private=a.create == "private", exist_ok=True)
api.repo_info(a.repo)  # fail now, not after 50K steps, when the repo or the token is wrong
state_p = OUT / f"hf_sidecar_state_{a.run}.json"
state = json.loads(state_p.read_text()) if state_p.is_file() else {}


def targets() -> dict[str, Path]:
    t = {f"checkpoints/{p.name}": p for p in (W / "checkpoints").glob("0*.pt") if "precooldown" not in p.name}
    t |= {f"train/{n}": W / n for n in ("train_log.csv", "cooldown_log.csv", "diag.jsonl", "config.json", "dino_freeze_checksum.json") if (W / n).is_file()}
    if (W.parent / "pca_2x2_192.pt").is_file(): t["train/pca_2x2_192.pt"] = W.parent / "pca_2x2_192.pt"
    t |= {f"eval/{p.name}": p for p in (OUT / a.run).glob("*.*") if p.suffix in (".csv", ".json", ".jsonl")}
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
