#!/usr/bin/env python3
"""Write out/REPORT.md (numbers, the file to send) and out/REPORT_IMAGES.md (pictures as base64, optional) from whatever has been measured.

Only the standard library is needed, so the report can be rebuilt on any machine that has the `out` folder. A missing measurement is printed
as "-" and listed in section 9; nothing is filled in or estimated."""
from __future__ import annotations

import base64
import csv
import io
import json
import math
import os
import time
from pathlib import Path

import p33_jobs as J

OUT, ROOT = J.OUT, J.ROOT
NAMES = {"S1": "S1 · siglip2_b (REPA=SigLIP2)", "S2": "S2 · siglip2_b_dinorepa (REPA=DINOv2)", "REF": "REF · dino_b_ref (CoREG SiT-B/2 đã có)", "L": "L · dino_l (SiT-L/2)"}
B_RUNS = ("S1", "S2", "REF")
L: list[str] = []


def w(*x) -> None:
    L.extend(x)


def f(x, nd=3) -> str:
    if x is None or x == "" or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{float(x):.{nd}f}" if not isinstance(x, str) else x


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def table(head, rows) -> None:
    rows = [r for r in rows if any(str(c) not in ("-", "") for c in r[1:])]
    if not rows:
        w("_Chưa có số liệu._", "")
        return
    w("| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), "")


def js(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def jl(p: Path) -> list[dict]:
    out = []
    if p.is_file():
        for ln in p.read_text().splitlines():
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return out


def rd(run: str) -> Path:
    return ROOT / "work" / "runs" / J.RUNS[run][0]


def k(s: int) -> str:
    return f"{s // 1000}K" if s >= 1000 else str(s)


def fid_rows() -> dict:
    """(run, step, n, solver, alpha, steps, cfg) -> row"""
    out = {}
    for run in J.RUNS:
        for p in sorted((OUT / "fid" / run).glob("*.csv")):
            for r in csv.DictReader(open(p)):
                if r.get("status") != "ok" or not r.get("fid"):
                    continue
                sv, _, a = r["solver"].partition("_a")
                out[(run, int(r["step"]), int(r["n"]), sv, float(a or 1), int(r["nominal_nfe"]), float(r["cfg"]))] = r
    return out


def cell(r) -> str:
    return "-" if r is None else f"{float(r['fid']):.2f} / {float(r['recall']):.3f}"


def sample(rows: list, n: int) -> list:
    if len(rows) <= n:
        return rows
    ix = sorted({round(i * (len(rows) - 1) / (n - 1)) for i in range(n)})
    return [rows[i] for i in ix]


# ------------------------------------------------------------------ sections
def status(R) -> list[str]:
    warn = []
    w("## 0. Trạng thái", "")
    jobs = J.build()
    st = {j["id"]: J.state(j) for j in jobs}
    cnt = {s: sum(v == s for v in st.values()) for s in ("done", "running", "ready", "waiting", "failed", "impossible")}
    commit = (OUT / "code_commit").read_text().strip()[:12] if (OUT / "code_commit").is_file() else "-"
    enc = js(OUT / "encoder_check.json") or {}
    w(f"- Tạo lúc {time.strftime('%F %T UTC', time.gmtime())}, code `{commit}`.",
      "- Phép đo: " + ", ".join(f"{a} {b}" for a, b in cnt.items() if b) + f" (tổng {len(jobs)}).",
      f"- Hằng số nhân token SigLIP2: cấu hình `{g(enc, 'match_scale')}`, đo lại trên máy này {f(g(enc, 'match_scale_measured'))}. "
      f"RMS token gốc: DINOv2 {f(g(enc, 'dinov2', 'rms'))}, SigLIP2 {f(g(enc, 'siglip2', 'rms'))}.", "")
    rows = []
    for run in ("S1", "S2", "L"):
        t = list(csv.DictReader(open(rd(run) / "train_log.csv"))) if (rd(run) / "train_log.csv").is_file() else []
        e = OUT / "train_state" / f"{J.RUNS[run][0]}.ended"
        rs = OUT / "train_state" / f"{J.RUNS[run][0]}.restarts"
        last = t[-1] if t else {}
        cfg = js(rd(run) / "config.json") or {}
        rows.append([NAMES[run], last.get("step", "-"), last.get("steps_per_sec", "-"), last.get("peak_vram_gb", "-"), f(g(cfg, "sem_scale_value"), 4), e.read_text().strip() if e.is_file() else ("đang chạy" if t else "chưa chạy"),
                     len(rs.read_text().splitlines()) if rs.is_file() else 0])
        if e.is_file() and "finished" not in e.read_text():
            warn.append(f"{run}: {e.read_text().strip()}")
        if (rd(run) / "nonfinite_failure.json").is_file():
            warn.append(f"{run}: gặp gradient NaN/Inf, xem mục 9")
    table(["Run", "Bước", "it/s", "VRAM GB", "sem_scale", "Trạng thái", "Số lần khởi động lại"], rows)
    return warn


def summary(R) -> None:
    w("## 1. Bảng tóm tắt", "", "FID-10K, không CFG, α=1 trừ khi ghi khác. FID-10K không so được với FID-50K. Ô FID ghi `FID / Recall`.", "")
    rows = []
    for run in ("S1", "S2", "REF", "L"):
        for s in J.RUNS[run][1]:
            q = lambda sv, n, a=1.0, c=1.0, N=10_000: cell(R.get((run, s, N, sv, a, n, c)))  # noqa: E731,B023
            t = g(js(OUT / "repr" / f"{run}_{s:07d}.json"), "layers", "token") or {}
            rows.append([run, k(s), q("euler", 3), q("euler", 5), q("unipc", 5), q("euler", 250), q("sde", 250), q("euler", 250, 2.0), f(g(t, "cka_to_frozen")), f(g(t, "adaptive", "pr_rank"), 1), f(g(t, "adaptive", "within_frac_in500")),
                         f(g(t, "adaptive", "probe", "color")), f(g(t, "adaptive", "probe", "class_acc"), 1)])
    table(["Run", "Bước", "Euler 3", "Euler 5", "UniPC 5", "Euler 250", "SDE 250", "Euler 250 α=2", "CKA với gốc", "Hạng hiệu dụng", "Tỉ lệ within-class", "Probe màu R²", "Probe lớp %"], rows)


def training(warn) -> None:
    w("## 2. Sức khỏe lúc train", "")
    for run in ("S1", "S2", "L"):
        p = rd(run) / "train_log.csv"
        if not p.is_file():
            continue
        T = list(csv.DictReader(open(p)))
        w(f"### {NAMES[run]}", "")
        table(["Bước", "L_img", "L_sem", "L_REPA", "‖g‖ SiT", "‖g‖ encoder", "RMS token", "cos với gốc", "it/s"],
              [[r["step"], f(r["loss_img"], 4), f(r["loss_sem"], 4), f(r["loss_repa"], 4), f(r["grad_norm_sit"]), f(r["grad_norm_dino"]), f(r["raw_rms"]), f(r["cos_frozen"]), f(r["steps_per_sec"], 2)] for r in sample(T, 22)])
        D = jl(rd(run) / "diag.jsonl")
        w("Loss trên tập val (EMA). `oracle utility` = mức giảm loss ảnh khi có token thật so với token rỗng.", "")
        table(["Bước", "val L_img", "val L_img token rỗng", "oracle utility", "val L_sem", "val L_sem / phương sai"],
              [[r["step"], f(g(r, "val_vloss_img", "mean"), 4), f(g(r, "val_vloss_img_null", "mean"), 4), f(g(r, "oracle_utility_img", "mean"), 4), f(g(r, "val_vloss_sem", "mean"), 4), f(g(r, "val_vloss_sem_norm", "mean"), 4)] for r in sample(D, 18)])
        Z = jl(rd(run) / "repr_trace.jsonl")
        w("Diễn biến token trong lúc train (2048 ảnh val; within-class trên 10 lớp Imagenette):", "")
        early = [r for r in Z if r["step"] <= 10_000]
        table(["Bước", "RMS", "Phương sai", "Hạng hiệu dụng", "Hạng entropy", "cos với gốc", "CKA với gốc", "within-class var", "within-class tỉ lệ", "entropy attention"],
              [[r["step"], f(r["rms"]), f(r["centered_var"], 4), f(r["pr_rank"], 1), f(r["entropy_rank"], 1), f(r["cos_frozen"]), f(r["cka_frozen"]), f(r["in500_within_var"], 4), f(r["in500_within_frac"]), f(r.get("attn_entropy_norm"))]
               for r in sample(early, 14) + sample([r for r in Z if r["step"] > 10_000], 18)])
        if Z and min(r["pr_rank"] for r in Z) < 3:
            b = min(Z, key=lambda r: r["pr_rank"])
            warn.append(f"{run}: hạng hiệu dụng của token xuống {b['pr_rank']:.1f} ở bước {b['step']} (dấu hiệu sụp)")
        if Z and Z[-1]["rms"] > 3 * Z[0]["rms"]:
            warn.append(f"{run}: RMS token tăng từ {Z[0]['rms']:.2f} lên {Z[-1]['rms']:.2f}")


def fids(R) -> None:
    w("## 3. FID", "", "Mỗi ô là `FID / Recall`, 10.000 ảnh, cùng seed và cùng nhãn cho mọi run.", "")
    w("### 3.1 Solver và NFE (α=1, không CFG)", "")
    cols = [("euler", n) for n in (2, 3, 4, 5, 15, 250)] + [("unipc", n) for n in (2, 3, 4, 5)] + [("sde", 250)]
    table(["Run", "Bước"] + [f"{a} {n}" for a, n in cols], [[run, k(s)] + [cell(R.get((run, s, 10_000, a, 1.0, n, 1.0))) for a, n in cols] for run in J.RUNS for s in J.RUNS[run][1]])
    w("### 3.2 Quét α (lịch semantic đi trước, s = t/(t+α(1−t)))", "")
    cols = [("euler", n) for n in (2, 3, 4, 5, 6, 10, 15, 250)] + [("unipc", 3), ("unipc", 5), ("sde", 250)]
    table(["Run", "Bước", "α"] + [f"{a} {n}" for a, n in cols], [[run, k(s), f"{a:g}"] + [cell(R.get((run, s, 10_000, sv, a, n, 1.0))) for sv, n in cols]
          for run in ("S1", "S2", "L") for s in J.RUNS[run][1] for a in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0) if any((run, s, 10_000, sv, a, n, 1.0) in R for sv, n in cols)])
    w("### 3.3 CFG 2.3, guidance khi t ≤ 0.85 (thiết lập công bố của REG), α=1", "", "Số lần gọi denoiser mỗi ảnh: 5 / 9 / 27 cho 3 / 5 / 15 bước, khoảng 462 cho 250 bước.", "")
    cols = [("euler", 3), ("euler", 5), ("euler", 15), ("unipc", 3), ("unipc", 5), ("euler", 250), ("sde", 250)]
    table(["Run", "Bước"] + [f"{a} {n}" for a, n in cols], [[run, k(s)] + [cell(R.get((run, s, 10_000, a, 1.0, n, 2.3))) for a, n in cols] for run in ("S1", "S2", "L") for s in J.RUNS[run][1]])
    w("### 3.4 FID-50K (không CFG, α=1)", "")
    cols = [("sde", 250), ("euler", 3), ("euler", 5)]
    table(["Run", "Bước"] + [f"{a} {n}" for a, n in cols], [[run, k(s)] + [cell(R.get((run, s, 50_000, a, 1.0, n, 1.0))) for a, n in cols] for run in J.RUNS for s in J.RUNS[run][1]])
    w("### 3.5 F*(r,N): FID thấp nhất với Recall ≥ r và không quá N lần gọi denoiser", "", "Chỉ solver ODE, FID-10K, CFG tính hai lần gọi. Trong ngoặc là cấu hình đạt được.", "")
    rows = []
    for run in ("S1", "S2", "REF", "L"):
        s = J.RUNS[run][1][-1]
        for N in (3, 5, 15, 250):
            c = []
            for r in (0.45, 0.50, 0.55, 0.60):
                ok = [(float(v["fid"]), q) for q, v in R.items() if q[0] == run and q[1] == s and q[2] == 10_000 and q[3] != "sde" and float(v["recall"]) >= r and round(float(v["net_evals_per_sample"])) <= N]
                b = min(ok) if ok else None
                c.append("-" if b is None else f"{b[0]:.2f} ({b[1][3]}{b[1][5]}" + (f" α{b[1][4]:g}" if b[1][4] != 1 else "") + (f" w{b[1][6]:g}" if b[1][6] != 1 else "") + ")")
            rows.append([run, k(s), N] + c)
    table(["Run", "Bước", "N", "r ≥ .45", "r ≥ .50", "r ≥ .55", "r ≥ .60"], rows)
    w("REF chỉ được đo ở α=1 và không CFG, nên hàng REF không phải là mức tốt nhất của DINOv2.", "")


def representation() -> None:
    w("## 4. Biểu diễn SigLIP2 thay đổi thế nào", "", "Mỗi ô ghi `gốc → sau khi train`. Hàng REF và L là DINOv2 đo bằng đúng quy trình đó để so sánh.", "")
    D = {}
    for run in J.RUNS:
        for s in J.RUNS[run][1] + (J.REF_REPR_ONLY if run == "REF" else ()):
            d = js(OUT / "repr" / f"{run}_{s:07d}.json")
            if d:
                D[run, s] = d
    ar = lambda a, b, nd=3: f"{f(a, nd)} → {f(b, nd)}"  # noqa: E731
    w("### 4.1 Token toàn cục", "")
    rows = []
    for (run, s), d in D.items():
        t = d["layers"]["token"]
        a, b = t["frozen"], t["adaptive"]
        rows.append([run, k(s), f(t["cka_to_frozen"]), f(t["cos_to_frozen"]), f(t["knn10_overlap_with_frozen"]), ar(a["rms"], b["rms"]), ar(a["pr_rank"], b["pr_rank"], 1), ar(a["entropy_rank"], b["entropy_rank"], 1), ar(a["mean_energy_frac"], b["mean_energy_frac"]), ar(a["within_frac_in500"], b["within_frac_in500"])])
    table(["Run", "Bước", "CKA với gốc", "cos với gốc", "trùng 10-NN với gốc", "RMS", "Hạng hiệu dụng", "Hạng entropy", "Năng lượng ở vector trung bình", "Tỉ lệ within-class"], rows)
    w("### 4.2 Token chứa thông tin gì (ridge probe, nested CV trên 500 ảnh Imagenette)", "", "R² ngoài mẫu; `trong lớp` là sau khi trừ trung bình lớp, nên đo thông tin riêng của từng ảnh.", "")
    rows = []
    for (run, s), d in D.items():
        a, b = d["layers"]["token"]["frozen"]["probe"], d["layers"]["token"]["adaptive"]["probe"]
        rows.append([run, k(s)] + [ar(a.get(x), b.get(x)) for x in ("color", "color_within", "texture", "texture_within", "layout", "layout_within")] + [ar(a["class_acc"], b["class_acc"], 1)])
    table(["Run", "Bước", "Màu", "Màu trong lớp", "Kết cấu", "Kết cấu trong lớp", "Bố cục", "Bố cục trong lớp", "Lớp %"], rows)
    w("### 4.3 Theo từng lớp của encoder (mốc cuối của mỗi run)", "", "`blockXX` là trung bình các patch sau block đó; chỉ block 8-11, norm và đầu pooling được train.", "")
    rows = []
    for run in ("S1", "S2", "REF", "L"):
        z = [(s, d) for (r, s), d in D.items() if r == run and s in J.RUNS[run][1]]
        if z:
            s, d = max(z, key=lambda q: q[0])
            for ly, t in d["layers"].items():
                a, b = t["frozen"], t["adaptive"]
                rows.append([run, k(s), ly, f(t["cka_to_frozen"]), ar(a["pr_rank"], b["pr_rank"], 1), ar(a["within_frac_in500"], b["within_frac_in500"])] + [ar(a["probe"].get(x), b["probe"].get(x)) for x in ("color_within", "texture_within", "layout_within")] + [ar(a["probe"]["class_acc"], b["probe"]["class_acc"], 1)])
    table(["Run", "Bước", "Lớp", "CKA với gốc", "Hạng hiệu dụng", "Tỉ lệ within-class", "Màu trong lớp", "Kết cấu trong lớp", "Bố cục trong lớp", "Lớp %"], rows)
    w("### 4.4 Attention của bước pooling", "", "SigLIP2: query của đầu MAP. DINOv2: query CLS ở block 11, chuẩn hóa lại trên các patch. Foreground là thành phần chính thứ nhất của patch DINOv2 gốc, chỉ là ước lượng.", "")
    rows = []
    for (run, s), d in D.items():
        a, b = d["attention"]["frozen"], d["attention"]["adaptive"]
        rows.append([run, k(s), ar(a["entropy_norm"], b["entropy_norm"]), ar(a["effective_patches"], b["effective_patches"], 1), ar(a["top10_patch_mass"], b["top10_patch_mass"]), ar(a["foreground_lift"], b["foreground_lift"], 2), ar(a["center_mass"], b["center_mass"]), ar(a["corr_with_contrast"], b["corr_with_contrast"]), ar(a["head_disagreement_js"], b["head_disagreement_js"]), f(b["js_to_frozen_bits"]), f(b["cos_to_frozen"])])
    table(["Run", "Bước", "Entropy (1 = đều)", "Số patch hiệu dụng", "Khối lượng top-10", "Foreground so với diện tích", "Khối lượng ở tâm", "Tương quan với độ tương phản", "Khác nhau giữa các head", "JS với gốc (bit)", "cos với gốc"], rows)
    for run in ("S1", "S2"):
        z = [(s, d) for (r, s), d in D.items() if r == run]
        if z:
            s, d = max(z, key=lambda q: q[0])
            w(f"Bản đồ attention trung bình 8×8 của {run} tại {k(s)} (% khối lượng; trái: gốc, phải: sau khi train):", "", "```")
            w(*("  ".join(f"{v:5.2f}" for v in a) + "   |   " + "  ".join(f"{v:5.2f}" for v in b) for a, b in zip(d["attention"]["frozen"]["map8x8_pct"], d["attention"]["adaptive"]["map8x8_pct"])), "```", "")
    w("### 4.5 Thay đổi nằm ở patch hay ở đầu MAP", "", "Ghép lại token từ hai nửa rồi so với token đã train. Hàng nào gần token đã train hơn thì nửa đó mang phần lớn thay đổi.", "")
    rows = []
    for (run, s), d in D.items():
        for n, vi in (("frozen_both", "patch gốc + MAP gốc"), ("adaptive_blocks_frozen_pool", "patch đã train + MAP gốc"), ("frozen_blocks_adaptive_pool", "patch gốc + MAP đã train")):
            t = g(d, "swap", n)
            if t:
                rows.append([run, k(s), vi, f(t["cka_to_evolved"]), f(t["cos_to_evolved"]), f(t["knn10_overlap_with_evolved"]), f(t["cka_to_frozen"]), f(t["rms"]), f(t["pr_rank"], 1)])
    table(["Run", "Bước", "Ghép", "CKA với token đã train", "cos với token đã train", "trùng 10-NN", "CKA với token gốc", "RMS", "Hạng hiệu dụng"], rows)
    w("### 4.6 Trọng số dịch chuyển bao nhiêu (‖Δθ‖/‖θ‖)", "")
    ks, rows = [], []
    for run in J.RUNS:
        for s in J.RUNS[run][1]:
            p = g(diag(run, s), "param_drift_rel")
            if p:
                ks += [x for x in p if x not in ks]
                rows.append((run, s, p))
    table(["Run", "Bước"] + ks, [[r, k(s)] + [f(p.get(x), 4) for x in ks] for r, s, p in rows])
    w("`attn_pool.latent` của SigLIP2 gốc có chuẩn rất nhỏ, nên tỉ lệ lớn ở cột này không có nghĩa là query lệch nhiều; xem mục 4.4 để biết attention thay đổi thật bao nhiêu.", "")


def diag(run, s):
    return js(OUT / "diag" / run / f"diag_{s:07d}.json") or js(OUT / "diag" / run / f"diag_smoke_{s:07d}.json")


def cross() -> None:
    w("## 5. So sánh với DINOv2", "", "Debiased linear CKA trên cùng 2048 ảnh val (0 = không liên quan, 1 = giống nhau). Mốc so sánh là cặp hai encoder gốc: hai encoder chỉ được coi là hội tụ khi cặp đã train vượt cặp gốc.", "")
    for tag, run in (("S1", "S1"), ("S2", "S2"), ("REF", "REF"), ("L", "L")):
        for s in J.RUNS[run][1]:
            d = js(OUT / "cross" / f"{tag}_{s:07d}.json")
            if not d or (tag in ("S1", "S2") and (OUT / "cross" / f"REF_{s:07d}.json").is_file()):  # the three-way table contains both
                continue
            w(f"### {'SigLIP2 và DINOv2 cùng SiT-B/2' if tag != 'L' else 'DINOv2 train cùng SiT-L và cùng SiT-B'}, {k(s)}", "")
            for key, vi in (("token_cka", "CKA của token toàn cục"), ("patch_cka", "CKA của patch cùng vị trí"), ("token_knn10", "Trùng 10-NN của token"), ("attention_cos", "cos giữa hai bản đồ attention")):
                w(f"{vi}:", "")
                table([""] + d["names"], [[n] + [f(v) for v in row] for n, row in zip(d["names"], d[key])])


def gradients() -> None:
    w("## 6. Phân rã gradient vào encoder", "", "Chuẩn đã nhân trọng số (β=0.03, λ_REPA=0.5). `triệt tiêu` = ‖g_in+g_tgt‖/(‖g_in‖+‖g_tgt‖): gần 0 là hai nhánh semantic tự cân bằng. dVar/de > 0 nghĩa là bước gradient đó làm tăng phương sai token.", "")
    rows, per = [], []
    for run in J.RUNS:
        for s in J.RUNS[run][1]:
            z = jl(OUT / "grad" / f"{run}_{s:07d}.jsonl")
            if not z:
                continue
            e, p = z[-1]["endpoint"], z[-1]["parameter"]
            rows.append([run, k(s)] + [f"{v:.2e}" if v is not None else "-" for v in (p.get("norm/img"), p.get("norm/sem_in"), p.get("norm/sem_tgt"), p.get("norm/repa"))] + [f(p.get("cos/sem_in-sem_tgt")), f(p.get("sem_cancellation_ratio")), f(e.get("cos/sem_in-sem_tgt")), f(e.get("sem_cancellation_ratio")), f(p.get("cos/img-sem_sum")), f(p.get("cos/img-repa"))]
                        + [f"{g(e, r, 'dVar_de'):+.1e}" if g(e, r, "dVar_de") is not None else "-" for r in ("img", "sem_in", "sem_tgt", "repa", "total")])
            if s == J.RUNS[run][1][-1]:
                per += [[run, k(s), b] + [f"{v[r]:.2e}" for r in ("img", "sem_in", "sem_tgt", "sem_sum", "repa")] for b, v in z[-1]["per_block"].items()]
    table(["Run", "Bước", "‖img‖", "‖sem_in‖", "‖sem_tgt‖", "‖REPA‖", "cos(in,tgt) tham số", "triệt tiêu, tham số", "cos(in,tgt) token", "triệt tiêu, token", "cos(img,sem)", "cos(img,REPA)", "dVar img", "dVar sem_in", "dVar sem_tgt", "dVar REPA", "dVar tổng"], rows)
    w("Theo từng phần của encoder ở mốc cuối:", "")
    table(["Run", "Bước", "Phần", "img", "sem_in", "sem_tgt", "sem_in+sem_tgt", "REPA"], per)
    for run in ("S1", "S2", "L"):
        A = jl(rd(run) / "gradient_audit.jsonl")
        if A:
            w(f"Trong lúc train, {run} (một micro-batch mỗi 5K bước; gradient theo tham số, sem chưa nhân β):", "")
            table(["Bước", "‖img‖", "‖sem_in‖", "‖sem_tgt‖", "‖REPA‖ (×λ)", "cos(in,tgt)", "triệt tiêu", "cos(img,sem)"], [[r["step"]] + [f(r.get(f"parameter_grad_norm/{x}"), 4) for x in ("img", "sem_input", "sem_target", "repa_weighted")] + [f(r.get("parameter_grad_cos/sem_input_vs_sem_target")), f(r.get("parameter_sem_cancellation_ratio")), f(r.get("parameter_grad_cos_img/sem_full"))] for r in sample(A, 14)])


def mechanism() -> None:
    w("## 7. Semantic tự sinh ở những bước đầu", "", "`đúng ảnh` = tỉ lệ ước lượng token tại bước đó gần token cuối của chính ảnh đó nhất trong nhóm (retrieval top-1). Bước 1 chỉ thấy nhiễu và nhãn lớp, bước 2 là chỗ cần nhìn.", "")
    A, Bt, C = [], [], []
    for run in J.RUNS:
        for s in J.RUNS[run][1]:
            m = js(OUT / "mechanism" / f"{run}_{s:07d}.json")
            d = g(m, f"step{s}") or (next(iter(m.values())) if m else None)
            if not d:
                continue
            for N in (2, 3, 5):
                n = g(d, "numerical", f"euler{N}")
                if n:
                    st = list(n["per_step"].values())
                    c = lambda key: " · ".join(f(x.get(key), 2) for x in st)  # noqa: E731,B023
                    A.append([run, k(s), N, c("chat0_instance_top1_vs_ref_endpoint"), c("chat0_centered_cos_vs_ref_endpoint"), c("sem_sensitivity"), f(n["final_latent_err_rel"]), f(n["final_sem_err_rel"])])
                u = g(d, "utility", f"nfe{N}")
                if u:
                    Bt.append([run, k(s), N] + [f(u.get(f"mean_gain_{x}_vs_null"), 4) for x in ("oracle", "shuffled", "native")])
            for x in ("euler3", "euler5", "unipc5", "euler250"):
                r = g(d, "realizability", x)
                if r:
                    C.append([run, k(s), x, f(r["centered_cos_vs_reencode"]), f(r["endpoint_err_rel_vs_reencode"]), f(r["class_retrieval_top1"]), f(r["gen_stats"]["rms"]), f(r["gen_stats"]["pr_rank"], 1), f(r["reencode_stats"]["pr_rank"], 1)])
    table(["Run", "Bước", "NFE", "đúng ảnh, từng bước", "cos với token cuối, từng bước", "độ nhạy của ảnh theo token, từng bước", "sai số latent cuối", "sai số token cuối"], A)
    w("Token giúp dự đoán ảnh bao nhiêu (mức giảm loss ảnh so với token rỗng; `tự sinh` là token mà model tự tạo):", "")
    table(["Run", "Bước", "NFE", "token thật", "token ảnh khác cùng lớp", "token tự sinh"], Bt)
    w("Token sinh ra có khớp với ảnh sinh ra không (mã hóa lại ảnh bằng encoder đã train):", "")
    table(["Run", "Bước", "Sampler", "cos", "sai số tương đối", "đúng lớp top-1", "RMS sinh", "Hạng sinh", "Hạng mã hóa lại"], C)
    rows = []
    for run in J.RUNS:
        for s in J.RUNS[run][1]:
            for n, q in (g(diag(run, s), "denoisers", "ema", "joint_consistency") or {}).items():
                rows.append([run, k(s), n, f(q["matched_cos"]), f(q["same_class_cos"]), f(q["inst_gap"]), f(q["retrieval_top1"]), f(q["mean_rank"], 1), f(q["image_class_accuracy_10way"])])
    w("Khớp token và ảnh trên 10 lớp Imagenette (128 cặp, Euler):", "")
    table(["Run", "Bước", "NFE", "cos cùng cặp", "cos cùng lớp", "chênh lệch theo ảnh", "retrieval top-1", "hạng trung bình", "đúng lớp (probe độc lập)"], rows)


def extras() -> None:
    w("## 8. Hiệp phương sai token sinh, best-of-N, độ trễ", "", "### 8.1 Token sinh so với token thật (tỉ số, 1 = khớp)", "")
    rows = []
    for run in J.RUNS:
        for s in J.RUNS[run][1]:
            d = js(OUT / "semcov" / f"{run}_{s:07d}.json") or {}
            for n in (3, 5, 250):
                r = g(d, f"euler{n}", "ratio_to_real")
                if r:
                    rows.append([run, k(s), n] + [f(r[x]) for x in ("rms", "total_var", "within_var", "between_var", "pr_rank", "within_pr_rank")] + [f(g(d, f"euler{n}", "cov_total_vs_real", "corr")), f(g(d, f"euler{n}", "frechet_over_real_var"))])
    table(["Run", "Bước", "Euler", "RMS", "Phương sai", "Within-class", "Between-class", "Hạng hiệu dụng", "Hạng within-class", "Tương quan hiệp phương sai", "Fréchet / phương sai"], rows)
    w("### 8.2 Best-of-N (chọn bằng ConvNeXt, chấm bằng DeiT-3; 3000 ảnh nên FID chỉ so trong bảng này)", "")
    rows = []
    for p in sorted((OUT / "bon").glob("*/result.json")):
        for r in (js(p) or {}).get("rows", []):
            rows.append([r["tag"], r["nfe"], r["N"], r["denoiser_evals_per_image"], f(r["heldout_top1"]), f(r["heldout_logp"]), f(r.get("fid"), 2), f(r.get("recall")), f(r.get("div_intraclass_pairdist"), 2)])
    table(["Run", "NFE", "N", "Lần gọi denoiser/ảnh", "DeiT top-1", "DeiT log p", "FID-3K", "Recall", "Khoảng cách trong lớp"], rows)
    w("### 8.3 Độ trễ", "")
    rows = []
    for p in sorted((OUT / "latency").glob("*.json")):
        d = js(p) or {}
        rows += [[d["run"], r["config"], r["batch"], f(r["sampler_ms"], 1), f(r["decode_ms"], 1), f(r["images_per_s"], 1)] for r in d.get("rows", [])]
    table(["Run", "Cấu hình", "Batch", "Sampler ms/batch", "Giải mã VAE ms/batch", "Ảnh/s"], rows)


def problems(warn) -> None:
    w("## 9. Lỗi và phần còn thiếu", "")
    jobs = J.build()
    st = [(j, J.state(j)) for j in jobs]
    begun = {j["run"] for j, s in st if s in ("done", "failed", "running")} | {x for x in ("S1", "S2", "L") if (rd(x) / "train_log.csv").is_file()}
    idle = [NAMES[x] for x in J.RUNS if x not in begun]
    if idle:
        w("Chưa chạy trong thư mục này: " + ", ".join(idle) + ".", "")
    miss = [j["id"] for j, s in st if s in ("waiting", "ready", "running") and j["run"] in begun]
    imp = [j["id"] for j, s in st if s == "impossible" and j["run"] in begun]
    if miss:
        w(f"Chưa xong {len(miss)}: " + ", ".join(f"`{x}`" for x in miss[:60]) + (" …" if len(miss) > 60 else ""), "")
    if imp:
        w("Không đo được vì thiếu checkpoint: " + ", ".join(f"`{x}`" for x in imp), "")
    tails = [(j["id"], J.f_(j, "log")) for j, s in st if s == "failed"]
    for run in ("S1", "S2", "L"):
        e = OUT / "train_state" / f"{J.RUNS[run][0]}.ended"
        rs = OUT / "train_state" / f"{J.RUNS[run][0]}.restarts"
        if rs.is_file() or (e.is_file() and "finished" not in e.read_text()):
            tails.append((f"train {run}", OUT / "logs" / f"{J.RUNS[run][0].rsplit(chr(95), 1)[0]}.train.log"))
        nf = rd(run) / "nonfinite_failure.json"
        if nf.is_file():
            w(f"`{run}` nonfinite_failure.json:", "", "```json", nf.read_text()[:3000], "```", "")
    for n, p in tails:
        w(f"`{n}`, cuối log:", "", "```", *[x[:300] for x in (p.read_text(errors="replace").splitlines()[-25:] if p.is_file() else ["(không có log)"])], "```", "")
    if not (miss or imp or tails or idle):
        w("Không có.", "")


def appendix(R) -> None:
    w("## 10. Số liệu thô", "", "Toàn bộ FID dạng CSV:", "", "```csv")
    ks = ("sfid", "is", "precision", "recall", "net_evals_per_sample", "gen_sem_rms", "gen_sem_pr_rank", "gen_sem_entropy_rank", "div_clip_pairdist", "div_clip_vendi", "sampling_s")
    buf = io.StringIO()
    c = csv.writer(buf, lineterminator="\n")
    c.writerow(["run", "step", "n", "solver", "alpha", "steps", "cfg", "fid", *ks])
    for q, r in sorted(R.items()):
        c.writerow([*q, f"{float(r['fid']):.4f}", *[f"{float(r[x]):.5g}" if r.get(x) else "" for x in ks]])
    w(buf.getvalue().rstrip(), "```", "", "Một dòng JSON cho mỗi phép đo biểu diễn (token toàn cục):", "", "```json")
    rnd = lambda x: {a: rnd(b) for a, b in x.items()} if isinstance(x, dict) else (float(f"{x:.5g}") if isinstance(x, float) else x)  # noqa: E731
    for p in sorted((OUT / "repr").glob("*.json")):
        d = js(p)
        if d:
            w(json.dumps(rnd({"run": d["label"], "step": d["step"], "token": d["layers"]["token"]}), separators=(",", ":")))
    w("```", "")


def images() -> None:
    """Contact sheets as base64 JPEG, newest step of each run, so that one markdown file carries them."""
    try:
        from PIL import Image
    except ImportError:
        return
    M = ["# P3.3: ảnh", "", "File này chỉ chứa ảnh. Số liệu nằm ở REPORT.md.", ""]

    def put(title, p: Path, width: int, q: int) -> None:
        if not p.is_file():
            return
        im = Image.open(p).convert("RGB")
        im.thumbnail((width, 10_000))
        b = io.BytesIO()
        im.save(b, "JPEG", quality=q, optimize=True)
        M.extend([f"### {title}", "", f"![{title}](data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()})", ""])
    for run in J.RUNS:
        done = [s for s in J.RUNS[run][1] if (OUT / "repr" / f"{run}_{s:07d}.attn.png").is_file()]
        for s in done[-1:]:
            put(f"{run} {k(s)}: attention (ảnh / gốc / đã train)", OUT / "repr" / f"{run}_{s:07d}.attn.png", 1024, 80)
        for p in sorted((ROOT / "samples").glob(f"{run}_*_few/*/grid.png"))[-9:] + sorted((ROOT / "samples").glob(f"{run}_*_euler250/*/grid.png"))[-1:]:
            if any(x in p.parent.name for x in ("euler3_", "euler5_", "unipc5_", "euler250_")):
                put(f"{run}: {p.parent.name}", p, 1024, 72)
    (OUT / "REPORT_IMAGES.md.tmp").write_text("\n".join(M))
    os.replace(OUT / "REPORT_IMAGES.md.tmp", OUT / "REPORT_IMAGES.md")


def main() -> None:
    R, warn = fid_rows(), []
    w("# CoREG với SigLIP2 (SiT-B/2) và DINOv2 (SiT-L/2)", "", "File này được tạo tự động sau mỗi phép đo. Gửi lại nguyên file. Dấu `-` là chưa đo; không có số nào được ước lượng.", "")
    warn += status(R)
    at = len(L)
    errs = []
    for fn, args in ((summary, (R,)), (training, (warn,)), (fids, (R,)), (representation, ()), (cross, ()), (gradients, ()), (mechanism, ()), (extras, ()), (problems, (warn,)), (appendix, (R,))):
        n = len(L)
        try:
            fn(*args)
        except Exception as e:  # one malformed file must not hide the other sections
            del L[n:]
            errs.append(f"mục `{fn.__name__}` không tạo được: {type(e).__name__}: {e}")
            if os.environ.get("P33_TEST") == "1":
                raise
    w("> Hạn chế: một seed cho mỗi run; chưa có nhánh SigLIP2 đóng băng hoàn toàn, nên báo cáo này không tách được lợi ích của việc train encoder khỏi lợi ích của bản thân SigLIP2.", "")
    L[at:at] = (["**Cảnh báo**", ""] + [f"- {x}" for x in warn + errs] + [""]) if warn + errs else ["Không có cảnh báo tự động.", ""]
    tmp = OUT / "REPORT.md.tmp"
    tmp.write_text("\n".join(L))
    os.replace(tmp, OUT / "REPORT.md")
    images()


if __name__ == "__main__":
    main()
