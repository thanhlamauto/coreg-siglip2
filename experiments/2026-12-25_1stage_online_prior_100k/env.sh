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
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DIFFUSERS_OFFLINE=1
if [[ "${ENABLE_WANDB:-0}" != "1" ]]; then
  export WANDB_MODE=disabled
  unset WANDB_API_KEY
fi
unset HF_TOKEN DATA_HF_TOKEN

# RTX 50xx needs the cu128 build of PyTorch, and its FID must be scored with PyTorch (TensorFlow cannot launch kernels).
_gpu_names="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"  # no `| grep -q`: SIGPIPE + pipefail
if [[ "$_gpu_names" =~ RTX\ (PRO\ )?[56]0[0-9]0 ]]; then
  export TORCH_CUDA="${TORCH_CUDA:-cu128}" ADM_BACKEND="${ADM_BACKEND:-torch}"
fi
export TORCH_CUDA="${TORCH_CUDA:-cu126}" ADM_BACKEND="${ADM_BACKEND:-tf}"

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
