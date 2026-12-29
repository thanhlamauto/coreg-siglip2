"""Print and write REPORT.md from fid.csv, val_t.jsonl and latency.jsonl."""
import csv, json, os
from pathlib import Path
O = Path(os.environ["OUT"]) / "u1pf_v2_b_400k"; L = ["# U1-PF v2, SiT-B/2 (alpha = inf)", "", "| step, CLS | solver | n | FID | sFID | IS | Precision | Recall |", "|---|---|---:|---:|---:|---:|---:|---:|"]
if (O / "fid.csv").is_file():
    for r in csv.DictReader(open(O / "fid.csv")):
        if r.get("status", "ok") == "ok": L.append(f"| {r['tag'].replace('|', ', ')} | {r['solver']}-{r['nfe']} | {r['n']} | " + " | ".join(f"{float(r[k]):.{q}f}" for k, q in (("fid", 2), ("sfid", 2), ("is", 1), ("precision", 3), ("recall", 3))) + " |")
for n, t in (("val_t.jsonl", "Image velocity loss by t, real clean CLS and pure-noise CLS"), ("latency.jsonl", "Latency, one idle GPU, no VAE")):
    if (O / n).is_file(): L += ["", f"## {t}", "```", (O / n).read_text().strip(), "```"]
(Path(os.environ["OUT"]) / "REPORT.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
