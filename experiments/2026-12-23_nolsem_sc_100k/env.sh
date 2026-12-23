# Paths and environment for the 2026-12-23 No-L_sem + SC 100K campaign.
# Shares heavy read-only assets ($ROOT/in1k_wds, hf, repos, adm, eval_assets, refs, venv, venv_adm, adm_cache)
# with experiments/2026-12-20_siglip2_sitl while isolating outputs in WORK=$ROOT/work_20261223 and OUT=$ROOT/out_20261223.
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROOT="${ROOT:-$CODE/workdir}"
export WORK="${WORK:-$ROOT/work_20261223}"
export OUT="${OUT:-$ROOT/out_20261223}"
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

# Strictly offline during training & eval: zero network access, zero HF/W&B tokens.
export HF_HOME="${COREG_HF_HOME:-$ROOT/hf}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DIFFUSERS_OFFLINE=1
export WANDB_MODE=disabled
unset HF_TOKEN DATA_HF_TOKEN WANDB_API_KEY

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
