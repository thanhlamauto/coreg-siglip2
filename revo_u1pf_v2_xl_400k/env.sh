# Paths and environment. Everything can be set from outside. An existing $ROOT of an earlier CoPrior/REVO package is reused as it is.
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; RUN=u1pf_v2_xl_400k
export ROOT="${ROOT:-$CODE/workdir}"; mkdir -p "$ROOT" || exit 1; ROOT="$(cd "$ROOT" && pwd)"
export OUT_DIR="${OUT_DIR:-$ROOT/$RUN}" WORK="${WORK:-${OUT_DIR:-$ROOT/$RUN}/train}" OUT="${OUT:-${OUT_DIR:-$ROOT/$RUN}/results}"; mkdir -p "$OUT_DIR/logs"
export DATA_DIR="${DATA_DIR:-$ROOT/in1k_wds}" EVAL_DIR="${EVAL_DIR:-$ROOT/eval_assets}" ADM_DIR="${ADM_DIR:-$ROOT/adm}" ADM_CACHE_DIR="${ADM_CACHE_DIR:-$ROOT/adm_cache}" REPA_DIR="${REPA_DIR:-$ROOT/repos/REPA}" GD_DIR="${GD_DIR:-$ROOT/repos/guided-diffusion}"
export PYBIN="${PYBIN:-$ROOT/venv/bin/python}" ADM_PYTHON="${ADM_PYTHON:-$ROOT/venv_adm/bin/python}"
export HF_REPO="${HF_REPO:-LamTNguyen/revo-sitb-200k}" HF_PREFIX="${HF_PREFIX:-runs/$RUN}" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1
# W&B: the ICML-REPA project is on CoreWeave Forge. For wandb.ai: export WANDB_BASE_URL=https://api.wandb.ai and your own WANDB_ENTITY, WANDB_PROJECT.
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}" WANDB_ENTITY="${WANDB_ENTITY-icml_repa}" WANDB_PROJECT="${WANDB_PROJECT:-ICML-REPA}" WANDB_DIR="${WANDB_DIR:-$ROOT/wandb}"; mkdir -p "$WANDB_DIR"
# LOCAL_ONLY=1: no W&B and no upload. `smoke` remembers it for the later commands.
[[ -n "${LOCAL_ONLY:-}" || ! -s "$OUT_DIR/local_only" ]] || LOCAL_ONLY="$(cat "$OUT_DIR/local_only")"; export LOCAL_ONLY="${LOCAL_ONLY:-0}"; [[ "$LOCAL_ONLY" == 1 ]] && WANDB_PROJECT=""
export HF_HUB_CACHE="${XL_HUB:-$ROOT/hf/hub}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1   # only fetch_assets.py, creds.py and hf_sidecar.py go online
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" COMPILE_MODE="${COMPILE_MODE:-block}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$ROOT/inductor_cache}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ROOT/triton_cache}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true
[[ -z "${ADM_LD_LIBRARY_PATH:-}" ]] && ADM_LD_LIBRARY_PATH="$(ls -d "$(dirname "$(dirname "$ADM_PYTHON")")"/lib/python3*/site-packages/nvidia/*/lib 2>/dev/null | paste -sd: -)"; export ADM_LD_LIBRARY_PATH
NCCL_ALT="$ROOT/nccl/nvidia/nccl/lib/libnccl.so.2"; [[ -z "${NCCL_SO:-}" && -s "$NCCL_ALT" && -e "$OUT_DIR/use_nccl_alt" ]] && NCCL_SO="$NCCL_ALT"
[[ -n "${NCCL_SO:-}" ]] && export NCCL_SO LD_PRELOAD="$NCCL_SO"
if [[ -z "${NUM_WORKERS:-}" ]]; then _c="$(nproc 2>/dev/null || echo 8)"; NUM_WORKERS=$(( _c >= 64 ? 12 : _c >= 32 ? 8 : 4 )); fi; export NUM_WORKERS
ulimit -n 262144 2>/dev/null || true
