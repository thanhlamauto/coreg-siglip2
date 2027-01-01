"""Numbers of the smoke test and the time estimate for the full run.   check_smoke.py SMOKE_DIR TRAIN_DIR GPU_MEMORY_MB"""
import csv
import glob
import json
import math
import sys

K, T, GB = sys.argv[1], sys.argv[2], float(sys.argv[3])
N_IMAGES = 4_188_581 + 4_808_616  # journeydb + short-caption


def its(mode, lo, hi):
    r = [x for x in csv.DictReader(open(f"{T}/{mode}/train_log.csv")) if lo < int(x["step"]) <= hi]
    assert r, (mode, lo, hi)
    assert all(math.isfinite(float(x["loss_img"])) for x in r)
    return sum(float(x["img_per_sec"]) for x in r) / len(r) / 256, max(float(x["data_wait"]) for x in r), max(float(x["vram_gb"]) for x in r)


dino, w1, v1 = its("revo", 50, 80)
pf, w2, v2 = its("revo", 100, 140)
enc = sum(json.load(open(f))["img_s"] for f in glob.glob(f"{K}/bench_*.json"))
ge = json.load(open(f"{K}/eval/geneval_ge.json"))
assert ge["n_images"] == 16, ge
for c in ("e10", "oracle"):
    assert math.isfinite(json.load(open(f"{K}/eval/fid_{c}.json"))["fid"]), c
d = [json.loads(x) for x in open(f"{T}/revo/diag.jsonl")][-1]
warn = []
if max(w1, w2) * max(dino, pf) > 0.2:
    warn.append("data loading takes over 20% of the time: raise NUM_WORKERS or move ROOT to a faster disk")
print(json.dumps(dict(
    it_per_s=dict(revo_dino_training=round(dino, 2), revo_prior_forcing=round(pf, 2)), data_wait_s=max(w1, w2), vram_gb=max(v1, v2), gpu_gb=round(GB / 1000, 1),
    hours=dict(latent_cache=round(N_IMAGES / enc / 3600, 1), revo_400k=round((50e3 / dino + 350e3 / pf) / 3600, 1)),
    warnings=warn,
    note="hours are training only: add the 331 GB download and the evaluations", diag={k: d[k] for k in ("dino_erank", "val_img_clean_ema", "val_img_null_ema", "grad_ratio") if k in d}), indent=1))
