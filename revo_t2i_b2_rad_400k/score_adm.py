"""FID, sFID, IS, precision, recall with the PyTorch port of the ADM evaluator (adm_torch.py), on .npy images.

  score_adm.py stats IMAGES.npy OUT.npz          reference statistics
  score_adm.py score IMAGES.npy REF.npz OUT.json
The Inception file comes from $INCEPTION_PT.
"""
import json
import os
import sys

import numpy as np

import adm_torch as A


def stats(imgs, out):
    p, s, _ = A.features(A.load_model(os.environ["INCEPTION_PT"]), imgs)
    tmp = out + ".tmp.npz"
    np.savez(tmp, mu=p.mean(0), sigma=np.cov(p, rowvar=False), mu_s=s.mean(0), sigma_s=np.cov(s, rowvar=False), pool=p.astype(np.float32))
    os.replace(tmp, out)
    print(f"ADM_REF_OK n={len(p)}", flush=True)


def score(imgs, ref, out):
    R = np.load(ref)
    p, s, q = A.features(A.load_model(os.environ["INCEPTION_PT"]), imgs)
    rp = R["pool"]
    res = dict(n=len(p), fid=A.fid(p.mean(0), np.cov(p, rowvar=False), R["mu"], R["sigma"]), sfid=A.fid(s.mean(0), np.cov(s, rowvar=False), R["mu_s"], R["sigma_s"]),
               inception_score=A.inception_score(q), precision=A.frac_in(p, rp, A.radii(rp)), recall=A.frac_in(rp, p, A.radii(p)))
    open(out + ".tmp", "w").write(json.dumps(res, indent=1))
    os.replace(out + ".tmp", out)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    x = np.load(sys.argv[2], mmap_mode="r")
    stats(x, sys.argv[3]) if sys.argv[1] == "stats" else score(x, sys.argv[3], sys.argv[4])
