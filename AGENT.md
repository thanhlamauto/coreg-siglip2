# AGENT.md

Active experiment campaign: **[`experiments/2026-12-23_nolsem_sc_100k/AGENT.md`](experiments/2026-12-23_nolsem_sc_100k/AGENT.md)**

Before running any training, evaluation, or asset download command, read that file completely. It contains:
- Exact scientific goals & 4 training runs (`run1_b`, `run1_xl`, `run2_full_sc_b`, `run3_norepa_b`)
- Zero-waste computation-path guarantees (no unused branch behind `lambda=0` / `beta=0`)
- Exact offline setup, Slurm / bare-CUDA commands, smoke-test gate, and collapse watchpoints
- Unified evaluation matrix (`α`-sweep, `SDE-250 FID-50K`, `CFG_c` vs `class-CFG`, `gt_corrupted` Oracle, Eigenbands & Cross-`Ridge R²`)
- Exact output files to send back

Archived campaign (`2026-12-20`): [`experiments/2026-12-20_siglip2_sitl/README.md`](experiments/2026-12-20_siglip2_sitl/README.md).
