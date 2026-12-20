# Paths and environment for every P3.3 command. Source it. Override ROOT (default /workspace/p33) if your big disk is elsewhere.
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROOT="${ROOT:-/workspace/p33}"
export OUT="${OUT:-$ROOT/out}" DATA_DIR="${DATA_DIR:-$ROOT/in1k_wds}" EVAL_DIR="${EVAL_DIR:-$ROOT/eval_assets}" ADM_DIR="${ADM_DIR:-$ROOT/adm}" REF_DIR="${REF_DIR:-$ROOT/refs}"
export REPA_DIR="${REPA_DIR:-$ROOT/repos/REPA}" REG_DIR="${REG_DIR:-$ROOT/repos/REG}" GD_DIR="${GD_DIR:-$ROOT/repos/guided-diffusion}"
export PYBIN="${PYBIN:-$ROOT/venv/bin/python}" ADM_PYTHON="${ADM_PYTHON:-$ROOT/venv_adm/bin/python}"
# Nothing below ever contacts the network: model files come from $ROOT/hf, no token, no W&B.
export HF_HOME="${P33_HF_HOME:-$ROOT/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DIFFUSERS_OFFLINE=1 WANDB_MODE=disabled NO_ALBUMENTATIONS_UPDATE=1
unset HF_TOKEN DATA_HF_TOKEN WANDB_API_KEY
export PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-16}" TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-4}" TF_FORCE_GPU_ALLOW_GROWTH=true
# TensorFlow finds its own CUDA libraries inside the venv; torch must not see them, so only the ADM subprocess gets this path.
if [[ -z "${ADM_LD_LIBRARY_PATH:-}" ]]; then
  ADM_LD_LIBRARY_PATH="$(ls -d "$(dirname "$(dirname "$ADM_PYTHON")")"/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | paste -sd: -)"; export ADM_LD_LIBRARY_PATH
fi
[[ -f "$ROOT/adm_on_cpu" ]] && export ADM_REQUIRE_GPU=0 || export ADM_REQUIRE_GPU="${ADM_REQUIRE_GPU:-1}"
