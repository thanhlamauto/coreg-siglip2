# Paths and environment. Everything can be set from outside. No credentials are used: all downloads are public, nothing is uploaded.
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROOT="${ROOT:-$CODE/workdir}"; mkdir -p "$ROOT" || exit 1; ROOT="$(cd "$ROOT" && pwd)"
export DATA_DIR="${DATA_DIR:-$ROOT/blip3o-256}" LATENT_DIR="${LATENT_DIR:-$ROOT/blip3o-latents}" REF_DIR="${REF_DIR:-$ROOT/ref50k}" ASSETS_DIR="${ASSETS_DIR:-$ROOT/assets}"
export OUT_DIR="${OUT_DIR:-$ROOT/runs}"; mkdir -p "$OUT_DIR/logs" "$ASSETS_DIR"
export PYBIN="${PYBIN:-$ROOT/venv/bin/python}" PROMPTS_GE="$ASSETS_DIR/geneval_evaluation_metadata.jsonl" INCEPTION_PT="$ASSETS_DIR/inception-2015-12-05.pt"
export HF_HOME="$ROOT/hf" HF_HUB_CACHE="$ROOT/hf/hub" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # only fetch_blip3o.py goes online
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$ROOT/inductor_cache}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ROOT/triton_cache}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
NCCL_ALT="$ROOT/nccl/nvidia/nccl/lib/libnccl.so.2"; [[ -z "${NCCL_SO:-}" && -s "$NCCL_ALT" && -e "$OUT_DIR/use_nccl_alt" ]] && NCCL_SO="$NCCL_ALT"
[[ -n "${NCCL_SO:-}" ]] && export NCCL_SO LD_PRELOAD="$NCCL_SO"
ulimit -n 262144 2>/dev/null || true
