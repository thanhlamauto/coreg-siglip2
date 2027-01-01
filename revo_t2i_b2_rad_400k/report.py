"""REPORT.md from every finished evaluation, next to Table 4 of RAD (arXiv:2611.38485).   report.py OUT_DIR   |   report.py OUT_DIR status"""
import csv
import json
import sys
import time
from pathlib import Path

OUT = Path(sys.argv[1])
TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


def load(p):
    return json.loads(Path(p).read_text())


def status():
    for m in ("revo", "repa"):
        p = OUT / m / "train/train_log.csv"
        if not p.is_file():
            continue
        r = list(csv.DictReader(open(p)))[-20:]
        if not r:
            continue
        ips = sum(float(x["img_per_sec"]) for x in r) / len(r)
        st = int(r[-1]["step"])
        print(f"{m}: step {st} / 400000, {ips / 256:.2f} it/s, {(400000 - st) * 256 / ips / 3600:.1f} h of training left, loss {r[-1]['loss_img']}, last line {(time.time() - p.stat().st_mtime) / 60:.0f} min ago")


def report():
    L = ["# REVO-T2I-B/2 on BLIP3o-256 (journeydb + short-caption)", "",
         "Table 4 of RAD (B/2, 400K steps, batch 256, Euler-50, no guidance): **REPA 10.77 FID-50K / 0.138 GenEval, RAD 8.42 / 0.166**.",
         "RAD has not published its 50K reference images. Ours are another random 50K of the same training set, so treat small FID differences from Table 4 with care. GenEval does not depend on them.",
         "`w_prior` > 1 is guidance on the CLS prior: only `w_prior` = 1 belongs next to Table 4.", ""]
    for m in ("revo", "repa"):
        for d in sorted((OUT / m / "eval").glob("*"), key=lambda p: int(p.name) if p.name.isdigit() else -1):
            f, g = sorted(d.glob("fid_*.json")), sorted(d.glob("geneval_*.json"))
            if not d.name.isdigit() or not (f or g):
                continue
            L += [f"## {m.upper()}, step {d.name}", ""]
            if f:
                L += ["| cell | images | FID | sFID | IS | precision | recall |", "|---|---|---|---|---|---|---|"]
                for p in f:
                    r = load(p)
                    L.append(f"| {p.stem[4:]} | {r['n']} | {r['fid']:.2f} | {r['sfid']:.2f} | {r['inception_score']:.1f} | {r['precision']:.3f} | {r['recall']:.3f} |")
                L.append("")
            if g:
                L += ["| cell | GenEval overall | " + " | ".join(TAGS) + " |", "|---|---|" + "---|" * len(TAGS)]
                for p in g:
                    r = load(p)
                    L.append(f"| {p.stem[8:]} | {r['overall']:.4f} | " + " | ".join(f"{r['by_tag'][t]:.3f}" for t in TAGS) + " |")
                L.append("")
        p = OUT / m / "train/diag.jsonl"
        if p.is_file():
            rows = {r["step"]: r for r in map(json.loads, open(p))}
            keep = [s for s in (1000, 5000, 25000, 50000, 60000, 100000, 200000, 300000, 400000) if s in rows]
            cols = ("val_img_clean_ema", "val_img_null_ema", "val_prior_ema", "cos_to_orig_dino", "dino_erank", "dino_mEf", "prior_gen_erank", "grad_ratio", "grad_cos")
            cols = [c for c in cols if any(c in rows[s] for s in keep)]
            if keep:
                L += [f"### {m.upper()} training signals", "", "| step | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
                L += [f"| {s} | " + " | ".join(f"{rows[s][c]:.4g}" if c in rows[s] else "" for c in cols) + " |" for s in keep] + [""]
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


status() if sys.argv[2:] == ["status"] else report()
