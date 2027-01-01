# CoREG Experiments (Organized by Date)

This repository contains self-contained, 100%-offline-capable experiment suites organized by date. All campaigns share the same heavy read-only `$ROOT` assets (`in1k_wds`, `hf`, `repos`, `adm`, `eval_assets`, `refs`, `venv`, `venv_adm`, `adm_cache`) while isolating training outputs and reports per date.

| Date | Folder | Summary | Status |
|---|---|---|---|
| **2027-01-02** | [`revo_t2i_b2_rad_400k/`](revo_t2i_b2_rad_400k/) | **Text-to-image REVO-B/2 and a REPA-B/2 baseline** on BLIP3o (9M images), `0→400K`, for Table 4 of RAD: FID-50K and GenEval. No account or upload needed. | CPU-tested, run `smoke` first |
| **2026-12-31** | [`experiments/2026-12-31_u4c_pf_b_100k/`](experiments/2026-12-31_u4c_pf_b_100k/) | **REVO Pure Unified `U4C-PF`**: `SiT-B/2`, `0→100K`, the CLS replaced by 2×2 DINO tokens compressed to `4 × 192` by a frozen PCA, prior with full 4-token attention. Ablation against `U1-PF v2` at 100K. |
| **2026-12-31** | [`revo_u1pf_v2_xl_400k/`](revo_u1pf_v2_xl_400k/) | **REVO Pure Unified `U1-PF v2` on `SiT-XL/2`**, `0→400K`: +2.37M parameters, joint (label, CLS) dropout for Joint-CFG, λ 0.05 → 0.20, prior-forcing after the DINO freeze, FID-50K table at 400K. | Ready to run |
| **2026-12-30** | [`experiments/2026-12-30_u1pf_v2_400k/`](experiments/2026-12-30_u1pf_v2_400k/) | **REVO Pure Unified `U1-PF v2`**: `SiT-B/2`, `0→400K`, no separate prior network (+1.77M parameters), λ 0.05 → 0.20, prior-forcing after the DINO freeze, FID at 50K / 100K / 200K / 400K. | Ready to run |
| **2026-12-25** | [`experiments/2026-12-25_1stage_online_prior_100k/`](experiments/2026-12-25_1stage_online_prior_100k/) | **1-Stage Decoupled Co-Evolution (`Option 1 + 13.53M Online Detached Prior`)**: single-stage `0→100K` (`SiT-B/2` & optional `SiT-XL/2`), zero `L_sem`/Stage 2 wait, `c0.detach()` (`0.000` grad to DINO/SiT), `K=4`, `lr_prior=3e-4` constant, `EMA_prior=0.999`, **`Prior-CFG` (`+0 SiT NFEs`)**, `Oracle` vs `Online Prior`, `CFG_c` vs `class-CFG`, `SDE-250 FID-50K`. | **Active** |
| **2026-12-23** | [`experiments/2026-12-23_nolsem_sc_100k/`](experiments/2026-12-23_nolsem_sc_100k/) | Ultra-optimized zero-waste 100K 2-stage suite: **Run 1** (`SiT-B/2` No-`L_sem`+SC `0→100K`), **Run 1-XL** (`SiT-XL/2` `0→100K`), **Run 2** (`CoREG-Full+SC` `0→100K`), **Run 3** (`No-L_sem+SC+No-REPA-to-DINO` `0→100K`, 1-bwd), Stage `2A/2B/2B-hi/2C`. | Previous |
| **2026-12-20** | [`experiments/2026-12-20_siglip2_sitl/`](experiments/2026-12-20_siglip2_sitl/) | SigLIP2 (`SiT-B/2`, 200K) & DINOv2 (`SiT-L/2`, 400K) CoREG-Full experiments + matched `dino_b_ref`. | Complete / Archived |

## For Agents / Colleagues

Start with [`AGENT.md`](AGENT.md) (which routes directly to the active campaign's full handbook at [`experiments/2026-12-25_1stage_online_prior_100k/AGENT.md`](experiments/2026-12-25_1stage_online_prior_100k/AGENT.md)).
