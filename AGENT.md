# AGENT.md

Newest campaign (`2027-01-02`, text-to-image REVO-B/2 and REPA-B/2 on BLIP3o, 0→400K): read [`revo_t2i_b2_rad_400k/README.md`](revo_t2i_b2_rad_400k/README.md) and use only that folder.

Before it (`2026-12-31`, REVO Pure Unified `U1-PF v2`, `SiT-XL/2` 0→400K): read [`revo_u1pf_v2_xl_400k/README.md`](revo_u1pf_v2_xl_400k/README.md) and use only that folder.

Ablation of the same day (`U4C-PF`, 2×2 tokens of 4 × 192, `SiT-B/2` 0→100K): read [`experiments/2026-12-31_u4c_pf_b_100k/README.md`](experiments/2026-12-31_u4c_pf_b_100k/README.md) and use only that folder.

Before it (`2026-12-30`, REVO Pure Unified `U1-PF v2`, `SiT-B/2` 0→400K): read [`experiments/2026-12-30_u1pf_v2_400k/README.md`](experiments/2026-12-30_u1pf_v2_400k/README.md) and use only that folder. The rest of this file is about the earlier campaigns.

Active experiment campaign: **[`experiments/2026-12-25_1stage_online_prior_100k/AGENT.md`](experiments/2026-12-25_1stage_online_prior_100k/AGENT.md)**

Before running any training, evaluation, or asset download command, read that file completely. It contains:
- Exact **1-Stage Decoupled Co-Evolution (`Option 1 + 13.53M Online Detached Prior`)** spec (`online_13m_b`, optional `online_13m_xl`)
- Zero-waste computation-path & zero-gradient-leak guarantees (`0.000` grad from `L_prior` to DINO/SiT, no `L_sem`, no Stage 2 wait)
- Exact offline setup, CPU `selftest`, GPU smoke-test, train/eval/resume, and `finetune-audit` commands
- Evaluation matrix (`Oracle` vs `Online Prior`, `Prior-CFG` `+0 SiT NFEs`, `α`-sweep, `SDE-250 FID-50K`, `CFG_c` vs `class-CFG`, `Anatomy`)
- Exact output files to send back

Previous campaigns:
- `2026-12-23` (2-stage No-`L_sem` + SC suite): [`experiments/2026-12-23_nolsem_sc_100k/AGENT.md`](experiments/2026-12-23_nolsem_sc_100k/AGENT.md)
- `2026-12-20` (SigLIP2 / `SiT-L/2`): [`experiments/2026-12-20_siglip2_sitl/README.md`](experiments/2026-12-20_siglip2_sitl/README.md)
