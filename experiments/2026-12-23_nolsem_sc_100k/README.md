# 2026-12-23 — No-L_sem + SC 100K Campaign

Ultra-optimized, 100%-offline-capable suite comparing 4 training arms up to `100K` steps under ONE unified evaluation protocol. Full operational & scientific instructions live in **[`AGENT.md`](AGENT.md)**.

## Quick Start

```bash
export ROOT=/path/to/coreg_root   # can reuse the existing 2026-12-20 $ROOT directly!
cd experiments/2026-12-23_nolsem_sc_100k

# 1. Fetch assets on a networked machine (reuses already-downloaded data/models/wheels)
python3 fetch_assets.py "$ROOT"

# 2. One-time offline venv setup (skipped automatically if $ROOT/venv & venv_adm exist)
ROOT="$ROOT" bash run.sh setup

# 3. CPU fast-path audit (<10s, zero downloads)
ROOT="$ROOT" bash run.sh selftest

# 4. Run experiments (auto power-of-2 DDP + auto microbatch + Stage 2 + parallel eval queue)
ROOT="$ROOT" bash run.sh run1_b          # SiT-B/2, 0->100K from scratch + Stage 2A/2B/2B-hi/2C + eval
ROOT="$ROOT" bash run.sh run1_xl         # SiT-XL/2, 0->100K + Stage 2A/2B/2B-hi/2C + eval
ROOT="$ROOT" bash run.sh run2_full_sc_b  # SiT-B/2, CoREG-Full + SC, 0->100K + eval
ROOT="$ROOT" bash run.sh run3_norepa_b   # SiT-B/2, No-L_sem + SC + No-REPA-to-DINO (1 bwd), 0->100K + Stage 2 + eval

# 5. Monitor / regenerate report
ROOT="$ROOT" bash run.sh status
ROOT="$ROOT" bash run.sh report
```
