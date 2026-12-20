#!/usr/bin/env bash
# P3.3 setup on the H100 machine. Needs no internet: everything comes from the folder written by fetch_assets.py.
#   ROOT=/big/disk/p33 bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"; source ./env.sh
PY311="${PY311:-python3.11}"
command -v "$PY311" >/dev/null || { echo "Python 3.11 not found. Install it or set PY311=/path/to/python3.11"; exit 1; }
[[ -f "$ROOT/MANIFEST.tsv" ]] || { echo "$ROOT/MANIFEST.tsv missing: run fetch_assets.py on a machine with internet, then copy the whole folder here"; exit 1; }
echo "== files"
"$PY311" - "$ROOT" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1]); bad = []; n = 0; tot = 0
for ln in (root / "MANIFEST.tsv").read_text().splitlines():
    size, name = ln.split("\t"); p = root / name; n += 1; tot += int(size)
    if not p.is_file() or p.stat().st_size != int(size): bad.append(name)
if bad: sys.exit(f"{len(bad)} files are missing or truncated, e.g. {bad[:5]}: copy the folder again")
print(f"{n} files, {tot / 1e9:.1f} GB, sizes OK")
PY
echo "== python environments"
if [[ ! -f "$ROOT/venv/.ok" && "$PYBIN" == "$ROOT/venv/bin/python" ]]; then
  rm -rf "$ROOT/venv"; "$PY311" -m venv "$ROOT/venv"
  "$PYBIN" -m pip install -q --no-index --find-links "$ROOT/wheels/train" -r <(grep -v '^--' requirements-train.txt); touch "$ROOT/venv/.ok"
fi
if [[ ! -f "$ROOT/venv_adm/.ok" && "$ADM_PYTHON" == "$ROOT/venv_adm/bin/python" ]]; then
  rm -rf "$ROOT/venv_adm"; "$PY311" -m venv "$ROOT/venv_adm"
  "$ADM_PYTHON" -m pip install -q --no-index --find-links "$ROOT/wheels/adm" -r ../requirements-adm.txt; touch "$ROOT/venv_adm/.ok"
fi
unset ADM_LD_LIBRARY_PATH; source ./env.sh
"$PYBIN" - <<'PY'
import torch
assert torch.cuda.is_available(), "torch sees no GPU: check the driver (CUDA 12.x build of torch)"
print("torch", torch.__version__, "|", torch.cuda.device_count(), "x", torch.cuda.get_device_name(0))
PY
echo "== does the FID evaluator (TensorFlow) work on the GPU?"
rm -f "$ROOT/adm_on_cpu"
if CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" LD_LIBRARY_PATH="$ADM_LD_LIBRARY_PATH" timeout 300 "$ADM_PYTHON" -c "
import tensorflow as tf
assert tf.config.list_physical_devices('GPU')
with tf.device('/GPU:0'): print('conv OK', tf.nn.conv2d(tf.random.normal([2,16,16,3]), tf.random.normal([3,3,3,4]), 1, 'SAME').shape)" 2>/dev/null; then
  echo "evaluator runs on the GPU"
else
  touch "$ROOT/adm_on_cpu"; echo "evaluator runs on the CPU (same numbers, 3-5 min instead of about 1 min per 10K images)"
fi
source ./env.sh
echo "== decoded evaluation images"
CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" "$PYBIN" prepare_caches.py "$EVAL_DIR"
"$PYBIN" -m pip freeze > "$ROOT/train_requirements.lock" 2>/dev/null || true
echo "SETUP DONE. Next: bash launch_p33.sh preflight"
