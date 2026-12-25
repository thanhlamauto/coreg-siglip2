# 2026-12-25 — 1-Stage Decoupled Co-Evolution (`Option 1 + 13.53M Online Detached Prior`)

Single-stage, zero-waste, 100%-offline implementation of **Decoupled Co-Evolution**:
- **Adaptive DINOv2-B/14** (`blocks 8..11 + norm + mu_head` + per-sample `SC`), updated ONLY by `L_img` (+ indirect REPA).
- **`SiT-B/2` / `SiT-XL/2` REG backbone** with `compute_v_cls=False` (`final_linear_cls` & `L_sem` physically skipped, `p_drop_c=0.0`).
- **Online Detached Flow Prior** (`AdaLNResMLPPrior`, exact **`13,526,528` params**, `p_drop_y=0.10`, `K=4` time-samples/step, `lr_prior=3e-4` constant, `EMA_prior=0.999`), trained strictly on `c0.detach()` (0.000 gradient to DINO/SiT).
- Unlocks **`Prior-CFG` (`+0 SiT NFEs`!)** directly from every 1-stage checkpoint (`50K` & `100K`) with **zero Stage 2 wait**.

## Quickstart

See [`AGENT.md`](AGENT.md) for the complete handbook.

```bash
cd experiments/2026-12-25_1stage_online_prior_100k
ROOT=/path/to/data bash run.sh selftest                 # CPU invariants verification
ROOT=/path/to/data bash run.sh online_13m_b test        # 20-step GPU smoke + N=64 eval
ROOT=/path/to/data bash run.sh online_13m_b all         # SiT-B/2 0->100K + 26-job eval
ROOT=/path/to/data bash run.sh online_13m_xl all        # SiT-XL/2 0->100K + 5 sharded FID-50K cells (100K-only)
ROOT=/path/to/data bash run.sh coprior_30m_b_400k all   # CoPrior-B/2 0->400K + 10K cooldown (30.86M Prior) + FID-50K eval
```

> **Note:** Both `train_1stage_online.py` and `../2026-12-23_nolsem_sc_100k/train_fast_sc.py` now set `torch._dynamo.config.optimize_ddp = False` before `torch.compile(DDP(...))` to prevent the 41.5% gradient corruption bug. Optional rank-0 W&B logging is enabled via `ENABLE_WANDB=1 WANDB_PROJECT=...`.

### CoPrior-B/2 400K on 4x RTX 5090
- RTX 50xx is detected automatically (`TORCH_CUDA=cu128`, `ADM_BACKEND=torch`): `requirements-train-cu128.txt` and the PyTorch FID scorer `adm_torch.py`. Run `fetch_assets.py` on the GPU machine, or set `TORCH_CUDA=cu128` for it.
- `all` stops at 50K, 100K and 200K, scores that checkpoint, then resumes. `touch $OUT/STOP` ends the run after the current milestone; delete the file and rerun the same command to continue. `MILESTONE_EVAL=0` evaluates everything at the end.
- With `ENABLE_WANDB=1`, `run.sh` refuses to start when `wandb` or its key is missing.
- `hf_sidecar.py` uploads milestones, logs and FID tables outside the DDP loop; `touch $OUT/SIDECAR_FINISH` makes it verify sizes and exit.
- NVIDIA driver 615 may hang NCCL 2.26 bundled with torch 2.7.1; use `LD_PRELOAD=/lib/x86_64-linux-gnu/libnccl.so.2` with a newer system NCCL.
