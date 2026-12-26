#!/usr/bin/env python3
"""Aggregate 2026-12-25 1-Stage Online Detached Prior results into $OUT/REPORT.md."""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "/tmp/work_20261225"))
OUT = Path(os.environ.get("OUT", "/tmp/out_20261225"))
RUNS = [
    ("online_13m_b", "SiT-B/2 (13.53M Online Prior)"),
    ("online_13m_xl", "SiT-XL/2 (13.53M Online Prior)"),
    ("coprior_30m_b_400k", "CoPrior-B/2 (30.86M Online Prior + 10K Cooldown, 400K)"),
    ("revo_30m_b_200k", "REVO-B/2 (30.86M Prior, Freeze DINO@50K, p_drop_c=0.10, 200K)"),
    ("revo_30m_xl_400k", "REVO-XL/2 (30.86M Prior, Freeze DINO@50K, p_drop_c=0.10, 400K)"),
]


def _fmt_csv(csv_p: Path, title: str) -> list[str]:
    if not csv_p.is_file():
        return [f"### {title}", "", "_No results yet._", ""]
    rows = [r for r in csv.DictReader(open(csv_p)) if r.get("status") == "ok"]
    if not rows:
        return [f"### {title}", "", "_No completed rows yet._", ""]
    rows.sort(key=lambda r: (r["tag"], r["solver"], int(r["n"]), int(r["nfe"]), float(r["alpha"]), r["guidance"], float(r["cfg_scale"])))
    lines = [
        f"### {title}", "",
        "| Tag | N | Solver | NFE | α | Guidance | w | ActNFE | FID | sFID | IS | P | R | Vendi |",
        "|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['tag']}` | {r['n']} | `{r['solver']}` | {r['nfe']} | {float(r['alpha']):g} | `{r['guidance']}` | {float(r['cfg_scale']):g} | "
            f"{r['actual_nfe']} | **{float(r['fid']):.2f}** | {float(r['sfid']):.2f} | {float(r['is']):.2f} | "
            f"{float(r['precision']):.4f} | {float(r['recall']):.4f} | {r.get('div_clip_vendi') or '-'} |"
        )
    lines.append("")
    return lines


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 2026-12-25 — 1-Stage Decoupled Co-Evolution (`Option 1 + 13.53M Online Detached Prior`)",
        "",
        f"Generated: `{time.strftime('%F %T UTC', time.gmtime())}`",
        "",
        "> Baselines: `CoREG-Full 100K SDE-250 FID-50K = 27.71` (`RMS=2.71, eR=17`), `REG 100K = 36.10`, "
        "`P17v2 2-stage 100K (13.5M post-hoc) = 36.94 (FID-50K)` / `Euler-5 a=1 = 53.0 (FID-10K)` / `Oracle SDE-250 = 21.5, Euler-5 = 32.6`.",
        "",
    ]
    for name, label in RUNS:
        ev = OUT / name
        diag_p = WORK / name / "diag.jsonl"
        if not ev.is_dir() and not diag_p.is_file():
            continue
        lines += [f"## {label} (`{name}`)", ""]
        if diag_p.is_file():
            lines += ["### Live Training Diagnostics (`diag.jsonl`)", "",
                      "| Step | `val_img` | `val_null` | `orcU` | `prior_val` | `pGen RMS` | `pGen eR` | `DINO mEf` | `eR_PR` | `cosF` | `wcF` |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for ln in diag_p.read_text().splitlines():
                d = json.loads(ln)
                lines.append(
                    f"| {d['step']}{'+cd' + str(d['prior_cooldown_done']) if d.get('prior_cooldown_done') else ''} | {d['val_vloss_img']['mean']:.4f} | {d['val_vloss_img_null']['mean']:.4f} | "
                    f"{d['oracle_utility_img']['mean']:+.4f} | {d.get('val_loss_prior', '-')} | "
                    f"{d.get('prior_gen_rms', '-')} | {d.get('prior_gen_erank_pr', '-')} | "
                    f"{d['mEf']:.4f} | {d['mu_effective_rank']:.1f} | {d['cos_to_frozen_mean']:.3f} | {d['in500_wc_var_frac']:.3f} |"
                )
            lines.append("")
        for ktag in ("50k", "100k", "200k", "400k"):
            aud_p = ev / f"prior_dist_audit_{ktag}.json"
            if aud_p.is_file():
                a = json.loads(aud_p.read_text())
                lines += [f"### Prior Dist Audit ({ktag.upper()})", "", f"```json\n{json.dumps(a, indent=2)}\n```", ""]
            lines += _fmt_csv(ev / f"fid_{ktag}.csv", f"FID Results ({ktag.upper()})")
    out_p = OUT / "REPORT.md"
    out_p.write_text("\n".join(lines))
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
