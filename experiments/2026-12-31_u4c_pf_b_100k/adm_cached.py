"""Run the unmodified ADM evaluator, keeping the reference batch's Inception activations on disk.

The evaluator recomputes them on every call (half of a 10K evaluation), although the reference never changes. They only
enter precision/recall; FID and sFID use the statistics stored in the reference file. CPU and GPU keep separate caches.

    python adm_cached.py <evaluator.py> <ref.npz> <samples.npz> <cache_dir>      (cwd holds classify_image_graph_def.pb)
"""
import fcntl
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

if not hasattr(np, "bool"):
    np.bool = bool  # alias the evaluator uses; removed in NumPy 1.24

evaluator_py, ref, samples, cache_dir = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("adm_evaluator", evaluator_py)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

device = "gpu" if ev.tf.config.list_physical_devices("GPU") else "cpu"
print("ADM device:", device, flush=True)
if os.environ.get("ADM_REQUIRE_GPU") == "1":
    assert device == "gpu", "TensorFlow sees no GPU"
cache = Path(cache_dir) / f"{Path(ref).stem}-{Path(ref).stat().st_size}-{device}.npz"
compute = ev.Evaluator.read_activations


def read_activations(self, npz_path):
    if npz_path != ref:
        return compute(self, npz_path)
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        lock_p = cache.with_suffix(".lock")
        with open(lock_p, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                if not cache.is_file():
                    acts = compute(self, npz_path)
                    tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
                    np.savez(tmp, pool=acts[0], spatial=acts[1])
                    os.replace(tmp, cache)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    z = np.load(cache)
    return z["pool"], z["spatial"]


ev.Evaluator.read_activations = read_activations
sys.argv = [evaluator_py, ref, samples]
ev.main()
