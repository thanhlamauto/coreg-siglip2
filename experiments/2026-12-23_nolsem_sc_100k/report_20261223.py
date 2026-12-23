#!/usr/bin/env python3
"""Generate $OUT/REPORT.md summarizing the 2026-12-23 No-L_sem + SC 100K campaign."""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

OUT = Path(os.environ.get("OUT", Path(__file__).resolve().parent / "workdir" / "out_20261223"))
WORK = Path(os.environ.get("WORK", Path(__file__).resolve().parent / "workdir" / "work_20261223"))
RUNS = {
    "R1B": ("run1_nolsem_sc_b", "Run 1 — SiT-B/2 No-L_sem + SC (50K→100K from P17v2)"),
    "R1XL": ("run1_nolsem_sc_xl", "Run 1-XL — SiT-XL/2 No-L_sem + SC (0→100K)"),
    "R2B": ("run2_coreg_full_sc_b", "Run 2 — SiT-B/2 CoREG-Full + SC (0→100K)"),
    "R3B": ("run3_norepa_dino_b", "Run 3 — SiT-B/2 No-L_sem + SC + No-REPA-to-DINO (0→100K)"),
}


def _js(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def _jl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.is_file() else []


def _csv(p: Path) -> list[dict]:
    return list(csv.DictReader(open(p))) if p.is_file() else []


def _tbl(headers: list[str], rows: list[list]) -> str:
    if not rows:
        return "_Chưa có dữ liệu._\n"
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    lines: list[str] = [
        "# Báo cáo thí nghiệm 2026-12-23 — No-L_sem + SC 100K Suite",
        "",
        f"Cập nhật lúc: `{time.strftime('%F %T UTC', time.gmtime())}`",
        "",
        "> Mốc tham chiếu lịch sử (SDE-250 FID-50K @ 100K, SiT-B/2): **REG = 36.10**, **CoREG-Full = 27.71**.",
        "",
        "## 1. Trạng thái training & mEf (phát hiện sớm mean-collapse)",
        "",
    ]
    st_rows = []
    for key, (rname, desc) in RUNS.items():
        s1_log = _csv(WORK / rname / "stage1" / "train_log.csv")
        last = s1_log[-1] if s1_log else {}
        diags = _jl(WORK / rname / "stage1" / "diag.jsonl")
        mefs = [f"{d['step']//1000}K:{d['mEf']:.3f}" + ("!" if d.get("collapse_alert") else "") for d in diags if d["step"] in (5000, 6000, 7000, 8000, 10000, 15000, 50000, 100000)]
        st_rows.append([key, last.get("step", "-"), last.get("steps_per_sec", "-"), last.get("peak_vram_gb", "-"), ", ".join(mefs) or "-"])
    lines.append(_tbl(["Run", "Step", "it/s", "VRAM (GB)", "mEf milestones (! = >0.50)"], st_rows))

    # Stage 2 val_vloss_sem_norm curves
    lines += ["", "## 2. Hội tụ Stage 2 (`val_vloss_sem_norm` mỗi 1K bước)", ""]
    s2_rows = []
    for key in ("R1B", "R1XL", "R3B"):
        rname = RUNS[key][0]
        for stg in ("stage2a", "stage2b", "stage2b_hi"):
            ds = _jl(WORK / rname / stg / "diag.jsonl")
            if ds:
                pts = ", ".join(f"{d['step']//1000}K:{d['val_vloss_sem_norm']['mean']:.3f}" for d in ds[-6:])
                s2_rows.append([f"{key} / {stg}", pts])
    lines.append(_tbl(["Branch", "val_vloss_sem_norm"], s2_rows))

    # FID-50K headline table
    lines += ["", "## 3. Headline SDE-250 FID-50K (α = 1 & best α)", ""]
    all_fid: list[dict] = []
    for key in RUNS:
        all_fid.extend(_csv(OUT / "fid" / f"{key}.csv"))
    f50_rows = [
        [r["tag"], r["n"], f"{float(r['alpha']):g}", f"{float(r['fid']):.2f}", f"{float(r['sfid']):.2f}", f"{float(r['is']):.2f}", f"{float(r['precision']):.3f}", f"{float(r['recall']):.3f}"]
        for r in all_fid if int(r["n"]) >= 50_000 and r.get("status") == "ok"
    ]
    lines.append(_tbl(["Tag", "N", "α", "FID", "sFID", "IS", "P", "R"], f50_rows))

    # Few-step & SDE-250 alpha sweep (FID-10K)
    lines += ["", "## 4. Alpha sweep FID-10K (α ∈ {1, 2, 4, 8}, unguided)", ""]
    sw_rows = []
    tags = sorted({r["tag"] for r in all_fid if r["guidance"] == "none"})
    idx = {(r["tag"], r["solver"], int(r["nfe"]), round(float(r["alpha"]), 2)): r for r in all_fid if r["guidance"] == "none" and int(r["n"]) < 50_000 and r.get("status") == "ok"}
    for t in tags:
        for a in (1, 2, 4, 8):
            def c(sv, n):
                x = idx.get((t, sv, n, float(a)))
                return f"{float(x['fid']):.2f}/{float(x['recall']):.3f}" if x else "-"
            row_vals = [c("euler", 2), c("euler", 3), c("euler", 4), c("euler", 5), c("unipc", 5), c("sde", 250)]
            if any(v != "-" for v in row_vals):
                sw_rows.append([t, a, *row_vals])
    lines.append(_tbl(["Tag", "α", "Euler-2", "Euler-3", "Euler-4", "Euler-5", "UniPC-5", "SDE-250"], sw_rows))

    # CFG_c vs class-CFG
    lines += ["", "## 5. CFG_c vs class-CFG (FID / sFID / P / R / CLIP Vendi)", ""]
    cfg_rows = [
        [r["tag"], r["solver"], r["nfe"], f"{float(r['alpha']):g}", r["guidance"], f"{float(r['cfg_scale']):g}",
         f"{float(r['fid']):.2f}", f"{float(r['sfid']):.2f}", f"{float(r['precision']):.3f}", f"{float(r['recall']):.3f}", r.get("div_clip_vendi", "-")]
        for r in all_fid if r["guidance"] != "none" and r.get("status") == "ok"
    ]
    lines.append(_tbl(["Tag", "Solver", "NFE", "α", "Mode", "w", "FID", "sFID", "P", "R", "CLIP Vendi"], cfg_rows))

    # Anatomy & Eigenbands
    lines += ["", "## 6. Phổ Σ_W / Σ_B, mEf & Eigenband probes", ""]
    an_rows = []
    for p in sorted((OUT / "anatomy").glob("*.json")):
        if p.name.startswith("cross_ridge"):
            continue
        d = _js(p)
        st = d["stats"]
        pr = d["probes"]
        eb = d["eigenbands"]
        an_rows.append([
            d["label"], f"{st['mEf']:.4f}", f"{st['sigma_W']['lambda1']:.1f}",
            f"{st['sigma_W']['eR_PR']:.1f}/{st['sigma_W']['eR_ent']:.1f}", f"{100*st['wc_frac']:.1f}%",
            f"{100*pr['cls_lin']:.1f}%", f"{pr['color_wc_r2']:.3f}/{pr['layout_wc_r2']:.3f}/{pr['texture_wc_r2']:.3f}/{pr['vae4x4_wc_r2']:.3f}",
            f"{eb['top_1_16']['color_wc_r2']:.3f}→{100*eb['tail_129_768']['cls_lin']:.1f}%",
        ])
    lines.append(_tbl(["Encoder", "mEf", "λ₁(Σ_W)", "eR_PR/ent", "WC%", "Cls%", "Col/Lay/Tex/VAE4 (wc)", "Top1-16 col → Tail129-768 cls%"], an_rows))

    # Cross-Ridge R^2
    cr = _js(OUT / "anatomy" / "cross_ridge_r1_r3_full.json")
    lines += ["", "## 7. Directional Cross-Ridge R² (Run 1 ↔ Run 3 ↔ CoREG-Full 100K)", ""]
    if cr:
        cr_rows = [
            [k, f"{v['r2_raw']:.4f}", f"{v['r2_wc']:.4f}",
             f"{cr['band_transfer'][k]['top_1_16']:.3f}", f"{cr['band_transfer'][k]['mid_17_64']:.3f}",
             f"{cr['band_transfer'][k]['extra_65_128']:.3f}", f"{cr['band_transfer'][k]['tail_129_768']:.3f}"]
            for k, v in cr["directional"].items()
        ]
        lines.append(_tbl(["Direction", "R²_raw", "R²_wc", "top1-16", "mid17-64", "extra65-128", "tail129-768"], cr_rows))
    else:
        lines.append("_Chưa có dữ liệu cross-ridge._\n")

    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "REPORT.md"
    dst.write_text("\n".join(lines))
    print(f"Wrote {dst}")


if __name__ == "__main__":
    main()
