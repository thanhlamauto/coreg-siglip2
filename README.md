# CoREG Experiments (Organized by Date)

This repository contains self-contained, 100%-offline-capable experiment suites organized by date. All campaigns share the same heavy read-only `$ROOT` assets (`in1k_wds`, `hf`, `repos`, `adm`, `eval_assets`, `refs`, `venv`, `venv_adm`, `adm_cache`) while isolating training outputs and reports per date.

| Date | Folder | Summary | Status |
|---|---|---|---|
| **2026-12-23** | [`experiments/2026-12-23_nolsem_sc_100k/`](experiments/2026-12-23_nolsem_sc_100k/) | Ultra-optimized zero-waste 100K suite: **Run 1** (`SiT-B/2` No-`L_sem`+SC `50K→100K` from `P17v2`), **Run 1-XL** (`SiT-XL/2` `0→100K`), **Run 2** (`CoREG-Full+SC` `0→100K`), **Run 3** (`No-L_sem+SC+No-REPA-to-DINO` `0→100K`, 1-bwd), Stage `2A/2B/2B-hi/2C`, unified `α`-sweep + `SDE-250 FID-50K` + `CFG_c` vs `class-CFG` + `Oracle` + Eigenband & Cross-`Ridge R²`. | **Active** |
| **2026-12-20** | [`experiments/2026-12-20_siglip2_sitl/`](experiments/2026-12-20_siglip2_sitl/) | SigLIP2 (`SiT-B/2`, 200K) & DINOv2 (`SiT-L/2`, 400K) CoREG-Full experiments + matched `dino_b_ref`. | Complete / Archived |

## For Agents / Colleagues

Start with [`AGENT.md`](AGENT.md) (which routes directly to the active campaign's full handbook at [`experiments/2026-12-23_nolsem_sc_100k/AGENT.md`](experiments/2026-12-23_nolsem_sc_100k/AGENT.md)).
