#!/usr/bin/env python3
"""Upload milestone checkpoints, code, logs and FID tables to $HF_REPO/$HF_PREFIX from OUTSIDE the DDP processes (never latest.pt).
`touch $OUT/SIDECAR_FINISH`: one last pass, compare all sizes with the Hub, exit 0 only if everything matches."""
import json, os, time
from pathlib import Path

for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"): os.environ[k] = "0"
from huggingface_hub import HfApi  # noqa: E402

class a: repo, prefix, every = os.environ["HF_REPO"], os.environ["HF_PREFIX"], 60
W, OUT, CODE = Path(os.environ["WORK"]), Path(os.environ["OUT"]), Path(__file__).resolve().parent
api = HfApi(token=os.environ.get("HF_TOKEN") or None); print("uploading to", a.repo, "private" if api.repo_info(a.repo).private else "PUBLIC", a.prefix, flush=True)
state_p = OUT / "hf_state.json"; state = json.loads(state_p.read_text()) if state_p.is_file() else {}


def targets():
    t = {f"checkpoints/{p.name}": p for p in (W / "checkpoints").glob("0*.pt")}
    t |= {f"train/{n}": W / n for n in ("train_log.csv", "diag.jsonl", "config.json", "dino_freeze_checksum.json", "lam_check.json", "wandb_url.txt") if (W / n).is_file()}
    t |= {f"samples/{p.name}": p for p in (W / "samples").glob("*.png")}
    t |= {f"code/{p.name}": p for p in CODE.iterdir() if p.is_file() and (p.suffix in (".py", ".sh", ".md"))}
    t |= {f"eval/{p.relative_to(OUT)}": p for p in OUT.rglob("*") if p.is_file() and p.suffix in (".csv", ".json", ".md", ".txt", ".png", ".log") and p != state_p}
    return t


sig = lambda p: f"{p.stat().st_size}:{p.stat().st_mtime_ns}"
last = seen = 0.0; end = None
while True:
    final = (OUT / "SIDECAR_FINISH").exists(); dg = max((p.stat().st_mtime for p in [*(W / "samples").glob("*.png"), W / "diag.jsonl", OUT / "fid.csv"] if p.is_file()), default=0); small = final or dg != seen or time.time() - last > 1800   # after every preview (2,500 steps), diagnostic and FID row
    ok = True
    new = {d: p for d, p in targets().items() if state.get(d) != sig(p)}
    for d, p in [x for x in new.items() if x[0].startswith("checkpoints/")]:
        try: s = sig(p); api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{a.prefix}/{d}", repo_id=a.repo); state[d] = s; print(time.strftime("%T"), "HF", d, flush=True)
        except Exception as e: ok = False; print(time.strftime("%T"), "RETRY LATER", d, type(e).__name__, str(e)[:200], flush=True)
    rest = {d: p for d, p in new.items() if not d.startswith("checkpoints/")}
    if small and rest:   # all small files in one commit
        try:
            from huggingface_hub import CommitOperationAdd
            s = {d: sig(p) for d, p in rest.items()}; api.create_commit(a.repo, [CommitOperationAdd(f"{a.prefix}/{d}", p.read_bytes()) for d, p in rest.items()], commit_message=f"{a.prefix}: logs and tables"); state.update(s); seen = dg; print(time.strftime("%T"), "HF", len(rest), "small files", flush=True)
        except Exception as e: ok = False; print(time.strftime("%T"), "RETRY LATER small files", type(e).__name__, str(e)[:200], flush=True)
        last = time.time()
    state_p.write_text(json.dumps(state))
    if final and ok:
        t = targets(); q = [f"{a.prefix}/{d}" for d in t]; info = {x.path: x.size for i in range(0, len(q), 100) for x in api.get_paths_info(a.repo, q[i:i + 100])}
        bad = [d for d, p in t.items() if info.get(f"{a.prefix}/{d}") != p.stat().st_size and not d.endswith("sidecar.log")]
        print("SIDECAR_DONE", len(t), "files", f"MISMATCH {bad}" if bad else "all sizes match", flush=True); raise SystemExit(1 if bad else 0)
    if final:
        end = end or time.time() + 1800
        if time.time() > end: print("SIDECAR_GAVE_UP after 30 min of retries", flush=True); raise SystemExit(1)
    time.sleep(10 if final else a.every)
