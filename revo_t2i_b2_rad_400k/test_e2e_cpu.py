#!/usr/bin/env python3
"""The real train_t2i.main() on CPU: 2 gloo ranks, tiny SiT, synthetic encoders, real tar shards, real DDP and torch.compile.

  python test_e2e_cpu.py            # REVO
  python test_e2e_cpu.py repa       # the baseline
Covers: warmup -> DINO on -> freeze -> Prior-Forcing, accum=2 under no_sync, compile check, resume, eval generation.
"""
import json
import os
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("T2I_COMPILE_CPU", "1")
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent


class Text:
    def __init__(self, dev, max_length=64, dtype=None):
        self.n = max_length

    def __call__(self, caps):
        h = torch.stack([torch.randn(self.n, 1024, generator=torch.Generator().manual_seed(sum(c.encode()))) for c in caps])
        m = torch.arange(self.n)[None] < torch.tensor([min(len(c.split()), self.n) for c in caps])[:, None]
        return h * m[..., None], m


class Vae:
    def __init__(self, dev, dtype=None):
        torch.manual_seed(5)
        self.vae = SimpleNamespace(encoder=nn.Conv2d(3, 4, 8, 8).requires_grad_(False))

    def encode(self, u8, sample=True):
        with torch.no_grad():
            return self._mean(u8) * 0.18215

    def _mean(self, u8):
        return self.vae.encoder(u8.float() / 127.5 - 1)

    def moments(self, u8):
        with torch.no_grad():
            m = self._mean(u8)
        return torch.cat([m, torch.full_like(m, 0.1)], 1)

    def decode(self, z):
        return np.zeros((len(z), 256, 256, 3), dtype=np.uint8)


def stack(dev, num_unfrozen=4):
    import copy

    from dino import DINOFrozenTail, FastAdaptiveDINOTail

    torch.manual_seed(6)

    class Early(nn.Module):
        def __init__(s):
            super().__init__()
            s.p = nn.Conv2d(3, 768, 14, 14)

        def forward(s, x):
            h = s.p(x).flatten(2).transpose(1, 2)
            return torch.cat([h.mean(1, keepdim=True), h], 1)

    class Blk(nn.Module):
        def __init__(s):
            super().__init__()
            s.n, s.f = nn.LayerNorm(768), nn.Linear(768, 768)

        def forward(s, x):
            return x + 0.1 * torch.tanh(s.f(s.n(x) + x.mean(1, keepdim=True)))

    bl = [Blk(), Blk()]
    mk = lambda c: c([copy.deepcopy(b) for b in bl], nn.LayerNorm(768))
    return Early().eval().requires_grad_(False), mk(DINOFrozenTail).eval().requires_grad_(False), mk(FastAdaptiveDINOTail).eval(), torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)


def patch(mod):
    from t2i_model import RevoSiTT2I

    mod.Qwen3TextEncoder, mod.SDVAEEncoder, mod.build_dino_stack = Text, Vae, stack
    mod.RevoSiTT2I = partial(RevoSiTT2I, hidden_size=64, depth=3, num_heads=4, encoder_depth=1, projector_dim=64)
    _old = mod.RevoSiTT2I
    mod.RevoSiTT2I = lambda **k: _old(**{**k, "encoder_depth": 1})


def child():
    torch.set_num_threads(2)
    import t2i_model
    import train_t2i as T

    patch(T)
    # record what each rank really uses: first noise draw, and the gradients after DDP
    rec, orig = [], t2i_model.UnifiedWrapper.forward

    def fwd(self, z, t, *a, **k):
        rec.append([round(float(t[0]), 6), round(float(z.flatten()[0]), 6)])
        return orig(self, z, t, *a, **k)

    t2i_model.UnifiedWrapper.forward = fwd
    T.main()
    import torch._dynamo as D

    rec.append(["graphs", D.utils.counters["stats"]["unique_graphs"], sum(D.utils.counters["graph_break"].values())])
    out = Path(sys.argv[sys.argv.index("--run-dir") + 1]) / f"rec_{os.environ.get('RANK', 0)}_{sys.argv[sys.argv.index('--stop-step') + 1]}.json"
    out.write_text(json.dumps(rec))


def main(mode="revo"):
    from test_unit import _fake_shards
    from build_ref50k import _sample_to_disk

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _fake_shards(td / "d", {"journeydb": [80, 80], "short-caption": [60, 60]})
        val, vu8, ref, _ = _sample_to_disk(td / "d", ["journeydb", "short-caption"], 16, 32, 0, td / "r.npy", procs=2)
        torch.save({"images_u8": torch.from_numpy(vu8).permute(0, 3, 1, 2).contiguous(), "captions": [v[0] for v in val]}, td / "val.pt")
        run = td / "run"

        def go(stop, *extra, n=2):
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}", str(HERE / "test_e2e_cpu.py"), "child",
                   "--mode", mode, "--run-dir", str(run), "--data-dir", str(td / "d"), "--val-pt", str(td / "val.pt"), "--stop-step", str(stop), "--global-bs", "16", "--micro-bs", "4",
                   "--num-workers", "0", "--shuffle-buffer", "20", "--warmup-dino", "3", "--dino-lr-warmup", "2", "--dino-freeze-step", "8", "--cls-ramp", "2", "--pf-ramp", "2",
                   "--prior-ramp", "2", "--lam-frozen-ramp", "2", "--diag-every", "1000", "--diag-steps", "5", "--log-every", "1", "--ckpt-every", "5", "--n-val", "32",
                   "--save-steps", "5", "--milestone-every", "0", "--lr-dino", "1e-3", *extra]
            r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"})
            assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-4000:]
            return r.stdout

        if mode == "repa":
            import cache_latents as C
            import eval_t2i as E

            C.SDVAEEncoder = Vae
            C.main(["--data-dir", str(td / "d"), "--out-dir", str(td / "lat"), "--bs", "16", "--num-workers", "0"])
            go(5, "--latent-dir", str(td / "lat"))
            assert "step=5 " in go(8, "--latent-dir", str(td / "lat"), "--compile-check")
            ck = torch.load(run / "checkpoints/0000008.pt", weights_only=False)
            assert ck["steps"] == 8 and ck["mode"] == "repa" and "gate" not in ck
            patch(E)
            (td / "p.jsonl").write_text("".join(json.dumps({"caption": r[0]}) + "\n" for r in ref))
            for k in range(2):
                E.cmd_gen_fid(SimpleNamespace(ckpt=run / "checkpoints/0000008.pt", prompts=td / "p.jsonl", out_dir=td / "fid", n=16, bs=8, steps=3, heun=False, prior_steps=3, w_img=1.0, seed=0, cell="e", cls_src="prior", w_prior=1.0, shard=f"{k}/2", ref_imgs=None))
            E.cmd_merge_fid(SimpleNamespace(out_dir=td / "fid", cell="e", n=16))
            print("E2E_CPU_OK: REPA baseline, resume, compile check, evaluation")
            return
        go(5)
        ck5 = torch.load(run / "checkpoints/0000005.pt", weights_only=False)
        assert ck5["steps"] == 5 and ck5["opt_d"] is not None and not any("_orig_mod" in k or k.startswith("module.") for k in ck5["net"])
        assert os.path.samefile(run / "checkpoints/0000005.pt", run / "checkpoints/latest.pt")
        # the first run encoded on the fly; the resumed one reads the cache
        import cache_latents as C

        C.SDVAEEncoder = Vae
        for k in range(2):
            C.main(["--data-dir", str(td / "d"), "--out-dir", str(td / "lat"), "--shard", f"{k}/2", "--bs", "16", "--num-workers", "2"])
        out = go(13, "--compile-check", "--latent-dir", str(td / "lat"))
        print("  ", next(ln for ln in out.splitlines() if "[latents] cached" in ln))
        assert "[resume]" in out and "step=5 " in out and "world=2" in out and "accum=2" in out
        chk = next(ln for ln in out.splitlines() if "[compile-check]" in ln)
        print("  ", chk.split("] ", 1)[1])
        ck = torch.load(run / "checkpoints/0000013.pt", weights_only=False)
        assert ck["steps"] == 13 and torch.load(run / "checkpoints/0000005.pt", weights_only=False)["steps"] == 5, "latest.pt overwrote the milestone"
        r0, r1 = (json.loads((run / f"rec_{r}_13.json").read_text()) for r in (0, 1))
        g0, g1 = r0.pop(), r1.pop()
        print("   compiled graphs / graph breaks per rank:", g0[1:], g1[1:])
        assert min(g0[1], g1[1]) >= 5, "the blocks were not compiled"  # 3 SiT blocks, early, tails
        assert all(a != b for a, b in zip(r0, r1)), "ranks share noise"
        first = json.loads((run / "rec_0_5.json").read_text())[:-1]
        assert not {tuple(x) for x in first} & {tuple(x) for x in r0}, "resume repeats the same noise"
        import csv

        rows = {int(x["step"]): x for x in csv.DictReader(open(run / "train_log.csv"))}
        assert sorted(rows) == list(range(1, 14))
        assert float(rows[2]["gn_dino"]) == 0 and float(rows[5]["gn_dino"]) > 0 and float(rows[10]["gn_dino"]) == 0
        assert float(rows[12]["pf_prob"]) == 0.5 and float(rows[12]["gamma"]) == 0
        d = [json.loads(x) for x in open(run / "diag.jsonl")]
        assert [x["step"] for x in d] == [5, 13] and all(k in d[1] for k in ("val_img_clean_ema", "val_img_null_ema", "val_prior_ema", "grad_ratio", "grad_cos", "dino_erank", "dino_mEf", "cos_to_orig_dino"))
        v5, v13 = ck5["vreg"], ck["vreg"]
        assert any(not torch.equal(v5[k], v13[k]) for k in v5), "DINO tail never trained"
        # evaluation reads the same checkpoint
        import eval_t2i as E

        patch(E)
        (td / "p.jsonl").write_text("".join(json.dumps({"caption": r[0]}) + "\n" for r in ref))
        base = dict(ckpt=run / "checkpoints/0000013.pt", prompts=td / "p.jsonl", out_dir=td / "fid", n=16, bs=8, steps=3, heun=False, prior_steps=3, w_img=1.0, seed=0)
        for cell, src, w in (("o", "real", 1.0), ("p", "prior", 1.75)):
            for k in range(2):
                E.cmd_gen_fid(SimpleNamespace(**base, cell=cell, cls_src=src, w_prior=w, shard=f"{k}/2", ref_imgs=td / "r.npy"))
            E.cmd_merge_fid(SimpleNamespace(out_dir=td / "fid", cell=cell, n=16))
            assert np.load(td / f"fid/{cell}.npy").shape == (16, 256, 256, 3)
        (td / "g.jsonl").write_text("".join(json.dumps({"prompt": f"a photo of {i}", "tag": "colors"}) + "\n" for i in range(553)))
        E.cmd_gen_geneval(SimpleNamespace(ckpt=base["ckpt"], geneval_prompts=td / "g.jsonl", out_dir=td / "ge", n_per_prompt=4, max_prompts=4, steps=2, heun=False, prior_steps=2, w_prior=1.0, w_img=1.0, shard="0/1", seed=0))
        assert len(list((td / "ge").rglob("*.png"))) == 16
    print("E2E_CPU_OK: 2 ranks, accum 2, all phases, compile check, resume, latent cache, evaluation")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        sys.argv.pop(1)
        child()
    else:
        main(*sys.argv[1:])
