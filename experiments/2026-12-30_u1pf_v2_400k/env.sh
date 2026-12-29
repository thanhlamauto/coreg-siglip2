# Paths and environment for the 2026-12-25 1-Stage Decoupled Co-Evolution (13.53M Online Detached Prior) campaign.
# Shares heavy read-only assets ($ROOT/in1k_wds, hf, repos, adm, eval_assets, refs, venv, venv_adm, adm_cache)
# with earlier campaigns while isolating outputs in WORK=$ROOT/work_20261225 and OUT=$ROOT/out_20261225.
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROOT="${ROOT:-$CODE/workdir}"
export WORK="${WORK:-$ROOT/work_20261225}"
export OUT="${OUT:-$ROOT/out_20261225}"
export DATA_DIR="${DATA_DIR:-$ROOT/in1k_wds}"
export EVAL_DIR="${EVAL_DIR:-$ROOT/eval_assets}"
export ADM_DIR="${ADM_DIR:-$ROOT/adm}"
export REF_DIR="${REF_DIR:-$ROOT/refs}"
export ADM_CACHE_DIR="${ADM_CACHE_DIR:-$ROOT/adm_cache}"
export REPA_DIR="${REPA_DIR:-$ROOT/repos/REPA}"
export REG_DIR="${REG_DIR:-$ROOT/repos/REG}"
export GD_DIR="${GD_DIR:-$ROOT/repos/guided-diffusion}"
export PYBIN="${PYBIN:-$ROOT/venv/bin/python}"
export ADM_PYTHON="${ADM_PYTHON:-$ROOT/venv_adm/bin/python}"

# Strictly offline during training & eval by default (zero network access, zero HF/W&B tokens).
# Set ENABLE_WANDB=1 to allow rank-0 W&B logging (HF remains strictly offline inside training).
export HF_HOME="${COREG_HF_HOME:-$ROOT/hf}"
export WANDB_DIR="${WANDB_DIR:-$ROOT/wandb}"
mkdir -p "$WANDB_DIR" 2>/dev/null || true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DIFFUSERS_OFFLINE=1
if [[ "${ENABLE_WANDB:-0}" != "1" ]]; then
  export WANDB_MODE=disabled
  unset WANDB_API_KEY
fi
unset HF_TOKEN DATA_HF_TOKEN

# RTX 50xx (Blackwell) and H100/H200 (Hopper) benefit from the cu128 build of PyTorch.
_gpu_names="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"  # no `| grep -q`: SIGPIPE + pipefail
if [[ "$_gpu_names" =~ RTX\ (PRO\ )?[56]0[0-9]0 || "$_gpu_names" =~ H[12]00 ]]; then
  export TORCH_CUDA="${TORCH_CUDA:-cu128}"
fi
export TORCH_CUDA="${TORCH_CUDA:-cu126}"
# FID scorer: torch (adm_torch.py, any GPU) or tf (original ADM evaluator, needs venv_adm and a pre-50xx GPU).
export ADM_BACKEND="${ADM_BACKEND:-torch}"
# block: 12% faster than model on 4x RTX 5090, same gradients. model: compile the whole DDP module.
export COMPILE_MODE="${COMPILE_MODE:-block}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"  # NVLS fails on hosts without Fabric Manager

# Persistent compiler caches inside $ROOT avoid repeated cold compiles across milestone restarts & sharded eval workers.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$ROOT/inductor_cache}"
export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ROOT/triton_cache}"

# Raise soft FD limit so all 1,024 WDS shard memmaps remain cached (100% hit rate vs 4.7% at cache=48).
ulimit -n 262144 2>/dev/null || true
if [[ -z "${NUM_WORKERS:-}" ]]; then
  _ncpu="$(nproc 2>/dev/null || echo 8)"
  if (( _ncpu >= 32 )); then export NUM_WORKERS=12; else export NUM_WORKERS=4; fi
fi

# Newer NCCL for hosts where the bundled 2.26 hangs: NCCL_SO=/path/to/nvidia/nccl/lib/libnccl.so.2
[[ -n "${NCCL_SO:-}" ]] && export LD_PRELOAD="$NCCL_SO"

export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=2
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-16}"
export TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-4}"
export TF_FORCE_GPU_ALLOW_GROWTH=true

# TensorFlow finds its CUDA libs inside venv_adm; PyTorch must NOT see them.
if [[ -z "${ADM_LD_LIBRARY_PATH:-}" ]]; then
  ADM_LD_LIBRARY_PATH="$(ls -d "$(dirname "$(dirname "$ADM_PYTHON")")"/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | paste -sd: -)"
  export ADM_LD_LIBRARY_PATH
fi
