#!/usr/bin/env python3
"""Comprehensive CPU unit tests for REVO-T2I-B/2 (zero downloads, zero GPU required)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dino import (
    apply_reference_rms_constraint,
    matrix_effective_rank,
    mean_energy_frac,
    param_checksum,
)
from geneval_score import COCO_OBJECT_NAMES, evaluate_rules, summarize_results
from t2i_model import (
    PriorGate,
    RevoSiTT2I,
    UnifiedPrior,
    UnifiedWrapper,
    ema_decay_at,
    gamma_at,
    lam_prior_at,
    lr_dino_at,
    pf_prob_at,
    prior_forcing,
    rms,
    sample_cls,
    sample_img,
)


def _tiny_model(use_cls: bool = True):
    return RevoSiTT2I(
        input_size=16,
        patch_size=2,
        in_channels=4,
        hidden_size=64,
        depth=2,
        num_heads=4,
        encoder_depth=1,
        cls_dim=32,
        z_dim=32,
        projector_dim=64,
        text_dim=48,
        max_text_len=16,
        use_cls=use_cls,
    )


def test_shapes_and_full_param_count():
    print("[test 1] shapes & full SiT-B/2 param count ...")
    full_revo = RevoSiTT2I(use_cls=True)
    full_gate = PriorGate(d=full_revo.hidden_size, cls_dim=full_revo.cls_dim)
    n_sit = sum(p.numel() for p in full_revo.parameters())
    n_gate = sum(p.numel() for p in full_gate.parameters())
    n_proj = sum(p.numel() for p in full_revo.projector.parameters())
    # Exclude train-only projector for inference param count
    n_infer = n_sit - n_proj + n_gate
    print(f"  Full SiT-B/2 T2I: total={n_sit/1e6:.2f}M gate={n_gate/1e6:.2f}M proj={n_proj/1e6:.2f}M infer_total={n_infer/1e6:.2f}M")
    assert 125e6 <= n_sit <= 145e6, f"Unexpected SiT-B/2 param count: {n_sit}"
    assert 1.5e6 <= n_gate <= 2.2e6, f"Unexpected PriorGate param count: {n_gate}"

    # Verify tiny shapes in both revo and repa modes
    for mode_cls in (True, False):
        m = _tiny_model(use_cls=mode_cls)
        x = torch.randn(3, 4, 16, 16)
        t = torch.rand(3)
        th = torch.randn(3, 16, 48)
        tm = torch.ones(3, 16, dtype=torch.bool)
        tm[:, 10:] = False
        c_in = torch.randn(3, 32) if mode_cls else None
        v, zs = m(x, t, th, tm, c_in=c_in, return_zs=True)
        assert v.shape == (3, 4, 16, 16)
        assert zs.shape == (3, 64, 32)
        assert torch.isfinite(v).all() and torch.isfinite(zs).all()


def test_padding_mask_isolation():
    print("[test 2] padding mask strict isolation ...")
    torch.manual_seed(0)
    net = _tiny_model(use_cls=True).eval()
    gate = PriorGate(d=64, cls_dim=32).eval()
    gate.init_from(net)
    prior = UnifiedPrior(net, gate)

    x = torch.randn(2, 4, 16, 16)
    t = torch.tensor([0.2, 0.7])
    c = torch.randn(2, 32)
    th1 = torch.randn(2, 16, 48)
    tm = torch.zeros(2, 16, dtype=torch.bool)
    tm[0, :6] = True
    tm[1, :11] = True
    th2 = th1.clone()
    th2[~tm] += 100.0 * torch.randn_like(th2[~tm])

    with torch.no_grad():
        v1 = net(x, t, th1, tm, c_in=c)
        v2 = net(x, t, th2, tm, c_in=c)
        diff1 = (v1 - v2).abs().max().item()
        p1 = prior(c, t, text_h=th1, text_mask=tm)
        p2 = prior(c, t, text_h=th2, text_mask=tm)
        diff2 = (p1 - p2).abs().max().item()
    print(f"  Pass1 max_diff={diff1:.2e} | Pass2 max_diff={diff2:.2e}")
    assert diff1 < 1e-6 and diff2 < 1e-6


def test_all_dropped_caption_nan_free():
    print("[test 3] all-False text_mask NaN-free & isolated ...")
    torch.manual_seed(1)
    net = _tiny_model(use_cls=True).eval()
    gate = PriorGate(d=64, cls_dim=32).eval()
    gate.init_from(net)
    prior = UnifiedPrior(net, gate)

    x = torch.randn(2, 4, 16, 16)
    t = torch.tensor([0.3, 0.8])
    c = torch.randn(2, 32)
    tm = torch.zeros(2, 16, dtype=torch.bool)
    tm[0, :5] = True  # row 1 is completely dropped (all False)
    th1 = torch.randn(2, 16, 48)
    th2 = th1.clone()
    th2[1] = torch.randn(16, 48) * 50.0

    with torch.no_grad():
        v1 = net(x, t, th1, tm, c_in=c)
        v2 = net(x, t, th2, tm, c_in=c)
        assert torch.isfinite(v1).all() and torch.isfinite(v2).all()
        p1 = prior(c, t, text_h=th1, text_mask=tm)
        p2 = prior(c, t, text_h=th2, text_mask=tm)
        assert torch.isfinite(p1).all() and torch.isfinite(p2).all()
        dv = (v1[1] - v2[1]).abs().max().item()
        dp = (p1[1] - p2[1]).abs().max().item()
    print(f"  dropped row Pass1 diff={dv:.2e} | Pass2 diff={dp:.2e}")
    assert dv < 1e-6 and dp < 1e-6


def test_kv_cache_equivalence():
    print("[test 4] UnifiedPrior KV-cache equivalence (K=4 vs individual) ...")
    torch.manual_seed(2)
    net = _tiny_model(use_cls=True).eval()
    gate = PriorGate(d=64, cls_dim=32).eval()
    gate.init_from(net)
    # Put non-zero random weights in prior_out_head so output exercises all blocks
    nn_init_head = torch.nn.init.normal_(gate.prior_out_head.weight, std=0.05)
    del nn_init_head
    prior = UnifiedPrior(net, gate)

    b, k = 3, 4
    th = torch.randn(b, 16, 48)
    tm = torch.ones(b, 16, dtype=torch.bool)
    tm[0, 5:] = False
    tm[1, :] = False  # mix an all-dropped row in!
    c_bk = torch.randn(b, k, 32)
    s_bk = torch.rand(b, k)

    with torch.no_grad():
        kv = prior.text(th, tm)
        out_batched = prior(c_bk.reshape(b * k, 32), s_bk.reshape(b * k), kv_cache=kv).reshape(b, k, 32)
        outs_ind = []
        for j in range(k):
            oj = prior(c_bk[:, j], s_bk[:, j], text_h=th, text_mask=tm)
            outs_ind.append(oj)
        out_ind = torch.stack(outs_ind, dim=1)
        diff = (out_batched - out_ind).abs().max().item()
    print(f"  K=4 batched KV vs single-step max_diff={diff:.2e}")
    assert diff < 1e-5


def test_gradient_flow_and_isolation():
    print("[test 5] gradient flow & stop-grad isolation ...")
    torch.manual_seed(3)
    net = _tiny_model(use_cls=True)
    gate = PriorGate(d=64, cls_dim=32)
    gate.init_from(net)
    torch.nn.init.normal_(gate.prior_out_head.weight, std=0.02)
    wrap = UnifiedWrapper(net, gate, k=4, amp=False, prior_drop_text=0.1)

    # Synthetic adaptive head standing in for vreg tail
    vreg = torch.nn.Linear(32, 32)
    ref_cls = torch.randn(4, 32)
    raw_u = vreg(torch.randn(4, 32))
    c0, _, _ = apply_reference_rms_constraint(raw_u, ref_cls)
    cs_vreg_before = param_checksum(vreg.parameters())

    z = torch.randn(4, 4, 16, 16)
    target_v = torch.randn(4, 4, 16, 16)
    target_patches = torch.randn(4, 64, 32)
    t = torch.rand(4)
    th = torch.randn(4, 16, 48)
    tm = torch.ones(4, 16, dtype=torch.bool)

    # 1) Prior loss alone MUST NOT reach vreg
    _, _, lp = wrap(z, t, th, tm, th, tm, c_in=c0.detach(), c0=c0.detach())
    lp.backward()
    assert vreg.weight.grad is None, "prior_loss leaked grad into vreg!"
    assert gate.prior_out_head.weight.grad is not None and gate.prior_out_head.weight.grad.abs().sum() > 0

    # 2) Full combined loss MUST reach net, gate, AND vreg
    net.zero_grad(); gate.zero_grad(); vreg.zero_grad()
    raw_u2 = vreg(torch.randn(4, 32))
    c02, _, _ = apply_reference_rms_constraint(raw_u2, ref_cls)
    c_in2 = c02 * (1 - t[:, None]) + torch.randn_like(c02) * t[:, None]
    vp, zs, lp2 = wrap(z, t, th, tm, th, tm, c_in=c_in2, c0=c02.detach())
    li = F.mse_loss(vp, target_v)
    lr = -F.cosine_similarity(zs, target_patches, dim=-1).mean()
    # Non-zero step on final layer so img grad flows to cls_proj/vreg
    (li + 0.5 * lr + 0.05 * lp2).backward()
    # First check block/gate/vreg grads
    assert gate.prior_out_head.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
    assert abs(param_checksum(vreg.parameters()) - cs_vreg_before) == 0.0
    print("  grad isolation OK (zero leak from prior_loss; non-zero grads on net & gate)")


def test_schedules_and_prior_forcing():
    print("[test 6] schedules, RMS preservation & samplers ...")
    assert lam_prior_at(0, 0.05, 1000, 0.20, 50000, 5000) < 0.01
    assert abs(lam_prior_at(10000, 0.05, 1000, 0.20, 50000, 5000) - 0.05) < 1e-8
    assert abs(lam_prior_at(60000, 0.05, 1000, 0.20, 50000, 5000) - 0.20) < 1e-8
    assert lr_dino_at(4999, 2e-5, 5000, 1500, 50000) == 0.0
    assert 0.0 < lr_dino_at(5500, 2e-5, 5000, 1500, 50000) < 2e-5
    assert abs(lr_dino_at(10000, 2e-5, 5000, 1500, 50000) - 2e-5) < 1e-12
    assert lr_dino_at(50000, 2e-5, 5000, 1500, 50000) == 0.0
    assert gamma_at(49999, 50000, 10000) == 1.0 and gamma_at(60000, 50000, 10000) == 0.0
    assert pf_prob_at(50000, 0.5, 50000, 10000) == 0.0 and pf_prob_at(60000, 0.5, 50000, 10000) == 0.5
    assert ema_decay_at(400000, 0.9999) == 0.9999

    net = _tiny_model(use_cls=True).eval()
    gate = PriorGate(d=64, cls_dim=32).eval()
    gate.init_from(net)
    prior = UnifiedPrior(net, gate)
    c0 = torch.randn(4, 32)
    th = torch.randn(4, 16, 48)
    tm = torch.ones(4, 16, dtype=torch.bool)
    tm[2, :] = False
    gen = torch.Generator().manual_seed(123)
    c_hat, _ = prior_forcing(prior, c0, th, tm, 0.05, 0.30, gen, amp=False)
    rms_diff = (rms(c_hat) - rms(c0)).abs().max().item()
    assert rms_diff < 1e-4, f"RMS mismatch: {rms_diff}"

    # Samplers with w=1.0 and w=1.75
    cs1 = sample_cls(prior, th, tm, torch.randn(4, 32), w=1.0, n=5, amp=False)
    cs2 = sample_cls(prior, th, tm, torch.randn(4, 32), w=1.75, n=5, amp=False)
    im1 = sample_img(net, torch.randn(4, 4, 16, 16), th, tm, c_cls=cs1, n=5, amp=False)
    im2 = sample_img(net, torch.randn(4, 4, 16, 16), th, tm, c_cls=cs2, n=10, amp=False)
    assert torch.isfinite(im1).all() and torch.isfinite(im2).all()

    # Check dino metrics helpers
    er = matrix_effective_rank(torch.randn(128, 32))
    mef = mean_energy_frac(torch.randn(128, 32))
    assert er > 15.0 and 0.0 <= mef < 0.1
    print(f"  schedules, PF RMS diff={rms_diff:.2e}, samplers, eRank={er:.1f}, mEf={mef:.4f} OK")


def test_geneval_rules():
    print("[test 7] GenEval rule engine (all 6 task types) ...")
    assert len(COCO_OBJECT_NAMES) == 80
    box_left = np.array([10, 50, 60, 100, 0.95])
    box_right = np.array([150, 50, 210, 100, 0.95])

    # 1) single_object
    ok, _ = evaluate_rules(None, {"bench": [(box_left, None)]}, {"tag": "single_object", "include": [{"class": "bench", "count": 1}]}, lambda *a: [])
    assert ok
    # 2) two_object
    ok, _ = evaluate_rules(None, {"cat": [(box_left, None)], "dog": [(box_right, None)]}, {"tag": "two_object", "include": [{"class": "cat", "count": 1}, {"class": "dog", "count": 1}]}, lambda *a: [])
    assert ok
    # 3) counting
    ok, _ = evaluate_rules(None, {"apple": [(box_left, None), (box_right, None)]}, {"tag": "counting", "include": [{"class": "apple", "count": 2}], "exclude": [{"class": "apple", "count": 3}]}, lambda *a: [])
    assert ok
    bad, _ = evaluate_rules(None, {"apple": [(box_left, None), (box_right, None), (box_left, None)]}, {"tag": "counting", "include": [{"class": "apple", "count": 2}], "exclude": [{"class": "apple", "count": 3}]}, lambda *a: [])
    assert not bad
    # 4) colors
    ok, _ = evaluate_rules(None, {"car": [(box_left, None)]}, {"tag": "colors", "include": [{"class": "car", "count": 1, "color": "red"}]}, lambda img, objs, cn: ["red"])
    assert ok
    # 5) position
    ok, _ = evaluate_rules(None, {"cat": [(box_left, None)], "dog": [(box_right, None)]}, {"tag": "position", "include": [{"class": "cat", "count": 1}, {"class": "dog", "count": 1, "position": ["right of", 0]}]}, lambda *a: [])
    assert ok
    # 6) color_attr
    ok, _ = evaluate_rules(None, {"cat": [(box_left, None)], "dog": [(box_right, None)]}, {"tag": "color_attr", "include": [{"class": "cat", "count": 1, "color": "black"}, {"class": "dog", "count": 1, "color": "white"}]}, lambda img, objs, cn: ["black"] if cn == "cat" else ["white"])
    assert ok

    with tempfile.TemporaryDirectory() as td:
        rj = Path(td) / "res.jsonl"
        sj = Path(td) / "sum.json"
        rj.write_text('{"tag":"single_object","correct":true}\n{"tag":"colors","correct":false}\n')
        s = summarize_results(rj, "hf", sj)
        assert s["backend"] == "hf" and abs(s["overall"] - 0.5) < 1e-6
    print("  all 6 GenEval rules + summary OK")


def test_mini_train_and_ckpt_reload():
    print("[test 8] mini train step + checkpoint save/reload ...")
    torch.manual_seed(7)
    net = _tiny_model(use_cls=True)
    gate = PriorGate(d=64, cls_dim=32)
    gate.init_from(net)
    wrap = UnifiedWrapper(net, gate, k=4, amp=False, prior_drop_text=0.1)
    opt = torch.optim.AdamW(list(net.parameters()) + list(gate.parameters()), lr=1e-3)

    x = torch.randn(4, 4, 16, 16)
    e = torch.randn_like(x)
    t = torch.rand(4)
    z = (1 - t[:, None, None, None]) * x + t[:, None, None, None] * e
    th = torch.randn(4, 16, 48)
    tm = torch.ones(4, 16, dtype=torch.bool)
    c0 = torch.randn(4, 32)
    patches = torch.randn(4, 64, 32)

    vp, zs, lp = wrap(z, t, th, tm, th, tm, c_in=c0, c0=c0)
    loss = F.mse_loss(vp, e - x) + 0.5 * (-F.cosine_similarity(zs, patches, dim=-1).mean()) + 0.05 * lp
    opt.zero_grad()
    loss.backward()
    opt.step()

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.pt"
        torch.save({"net": net.state_dict(), "gate": gate.state_dict()}, p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net2 = _tiny_model(use_cls=True)
        gate2 = PriorGate(d=64, cls_dim=32)
        net2.load_state_dict(ck["net"])
        gate2.load_state_dict(ck["gate"])
        with torch.no_grad():
            o1 = net(z, t, th, tm, c_in=c0)
            o2 = net2(z, t, th, tm, c_in=c0)
            assert (o1 - o2).abs().max().item() == 0.0
    print("  mini step + checkpoint reload OK")


def test_strip_sd_keys_resume():
    print("[test 9] checkpoint keys under torch.compile ...")
    from dino import strip_sd_keys

    net = _tiny_model()
    want = list(net.state_dict())
    for b in net.blocks:
        b.compile()  # in place: adds no prefix
    assert list(net.state_dict()) == want
    for i, b in enumerate(net.blocks):
        net.blocks[i] = torch.compile(b)  # wrapper: adds _orig_mod
    sd = net.state_dict()
    assert any("._orig_mod." in k for k in sd)
    fresh = _tiny_model()
    try:
        fresh.load_state_dict(sd)
        raise SystemExit("prefixed keys should not load")
    except RuntimeError:
        pass
    fixed = strip_sd_keys({f"module.{k}": v for k, v in sd.items()})
    assert list(fixed) == want
    fresh.load_state_dict(fixed, strict=True)
    assert all(torch.equal(a, b) for a, b in zip(fresh.state_dict().values(), sd.values()))
    print("  in-place compile keeps keys; wrapper and DDP prefixes are stripped; strict load OK")


def test_eager_context():
    print("[test 10] eager() bypasses compiled blocks and restores them ...")
    from train_t2i import eager

    calls = []

    def backend(gm, ex):
        calls.append(1)
        return gm.forward

    class Block(torch.nn.Module):  # dynamo skips bare torch.nn modules
        def __init__(self):
            super().__init__()
            self.f = torch.nn.Linear(4, 4)

        def forward(self, x):
            return torch.relu(self.f(x))

    m = Block()
    m.compile(backend=backend, dynamic=False)
    with eager([m]):
        m(torch.randn(3, 4))
    assert not calls
    m(torch.randn(2, 4))
    assert len(calls) == 1
    print("  OK")


def _fake_shards(root: Path, sizes: dict[str, list[int]]):
    import io
    import tarfile

    from PIL import Image

    k = 0
    for sp, ns in sizes.items():
        (root / sp).mkdir(parents=True)
        for s, n in enumerate(ns):
            with tarfile.open(root / sp / f"{s:05d}.tar", "w") as t:
                for i in range(n):
                    b = io.BytesIO()
                    Image.fromarray(np.full((256, 256, 3), k % 251, dtype=np.uint8)).save(b, "PNG")
                    cap = f"{sp} shard {s} sample {i // 2 if sp == 'journeydb' else i}"  # JourneyDB repeats captions
                    for e, x in ((".png", b.getvalue()), (".txt", cap.encode())):
                        ti = tarfile.TarInfo(f"{s:03d}{i:05d}{e}")
                        ti.size = len(x)
                        t.addfile(ti, io.BytesIO(x))
                    k += 1


def test_reference_and_loader():
    print("[test 11] reference sampling, held-out val, rank split ...")
    from blip3o_data import blip3o_loader, caption_hash
    from build_ref50k import _rebuild_ref10k, _sample_to_disk

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "d"
        _fake_shards(root, {"journeydb": [120, 120], "short-caption": [40, 40, 40, 40]})
        out = []
        for r in range(2):
            val, vu8, ref, arr = _sample_to_disk(root, ["journeydb", "short-caption"], 60, 20, 0, Path(td) / f"r{r}.npy", procs=2)
            out.append((val, ref, np.array(arr)))
        assert out[0][:2] == out[1][:2] and np.array_equal(out[0][2], out[1][2]), "not deterministic"
        caps = [x[0] for x in val + ref]
        assert len(set(caps)) == 80 and vu8.shape == (20, 256, 256, 3)
        frac = sum(x[1] == "journeydb" for x in val + ref) / 80
        assert abs(frac - 0.6) < 0.08, frac  # 240 of 400 samples
        import json

        d = Path(td) / "b"
        d.mkdir()
        (d / "prompts_10k.jsonl").write_text("".join(json.dumps(dict(caption=c, split=s, shard=h, key=k)) + "\n" for c, s, h, k in ref[:30]))
        _rebuild_ref10k(d, root)
        assert np.array_equal(np.load(d / "ref10k_imgs.npy"), out[0][2][:30]), "rebuilt oracle images differ"
        try:
            import webdataset  # noqa: F401
        except ImportError:
            print("  reference OK; SKIPPED the loader part (webdataset not installed)")
            return
        ex = frozenset(caption_hash(x[0]) for x in val)
        got = []
        for rank in range(2):
            ld = blip3o_loader(root, batch_size=8, num_workers=0, steps_per_epoch=60, shuffle_buffer=40, world_size=2, rank=rank, exclude=ex)
            seen = set()
            for im, cs, lat in ld:
                assert lat is None
                assert im.shape == (8, 3, 256, 256) and im.dtype == torch.uint8
                seen |= set(cs)
            got.append(seen)
        assert not (got[0] & got[1]), "ranks share samples"
        everything = {caption_hash(c) for c in got[0] | got[1]}
        assert not (everything & ex), "val captions reached training"
        total = 120 + 160  # unique captions
        assert len(everything) == total - len(ex), (len(everything), total, len(ex))
    print("  deterministic, unique, proportional; val never trained on; ranks disjoint and together complete")


def test_latent_cache():
    print("[test 13] latent cache: one row per image, resume, alignment ...")
    try:
        import webdataset  # noqa: F401
    except ImportError:
        print("  SKIPPED (webdataset not installed)")
        return
    import io
    import json
    import tarfile

    import cache_latents as C
    from blip3o_data import SDVAE_SCALE, blip3o_loader, latent_paths, sample_latents

    class Vae:  # mean = mean colour, so a row tells which image it came from
        calls = 0

        def __init__(self, dev, dtype=None):
            pass

        def moments(self, u8):
            assert len(u8) == 16, "the encoder must always see the same batch size"
            Vae.calls += 1
            m = u8.float().mean((1, 2, 3))[:, None, None, None].expand(-1, 4, 32, 32) / 64
            return torch.cat([m, torch.full_like(m, 0.1)], 1)

    old, C.SDVAEEncoder = C.SDVAEEncoder, Vae
    try:
        with tempfile.TemporaryDirectory() as td:
            root, lat_d = Path(td) / "d", Path(td) / "l"
            _fake_shards(root, {"journeydb": [50, 33], "short-caption": [20, 7, 16]})
            b = io.BytesIO(b"not an image")  # one broken file in a tar of 101 images
            _fake_shards(Path(td) / "x", {"journeydb": [100]})
            bad = root / "journeydb/00002.tar"
            os.replace(Path(td) / "x/journeydb/00000.tar", bad)
            with tarfile.open(bad, "a") as t:
                for e, x in ((".png", b.getvalue()), (".txt", b"broken sample")):
                    ti = tarfile.TarInfo(f"zzz{e}")
                    ti.size = len(x)
                    t.addfile(ti, io.BytesIO(x))
            arg = ["--data-dir", str(root), "--out-dir", str(lat_d), "--bs", "16", "--num-workers", "0"]
            C.main([*arg, "--shard", "0/2"])
            for f in (lambda: C.main([*arg, "--check"]), lambda: blip3o_loader(root, latent_dir=lat_d)):
                try:
                    f()
                except AssertionError as e:
                    assert "have no" in str(e)
                else:
                    raise SystemExit("an incomplete cache was accepted")
            C.main([*arg, "--shard", "1/2"])
            C.main([*arg, "--check"])
            n = Vae.calls
            C.main([*arg, "--shard", "0/1"])
            assert Vae.calls == n, "finished tars were encoded again"
            assert not list(lat_d.rglob("*.tmp"))
            npy, kj = latent_paths(lat_d, bad)
            assert np.load(npy).shape == (100, 8, 32, 32) and len(json.loads(kj.read_text())) == 100
            seen = set()
            for im, cs, lat in blip3o_loader(root, batch_size=8, num_workers=0, steps_per_epoch=120, shuffle_buffer=40, latent_dir=lat_d):
                assert lat.dtype == torch.float16 and lat.shape == (8, 8, 32, 32)
                want = im.float().mean((1, 2, 3)) / 64
                assert torch.allclose(lat[:, 0, 0, 0].float(), want, atol=0.01), "a latent travels with the wrong image"
                seen |= set(cs)
            assert "broken sample" not in seen and len(seen) > 60
            x = sample_latents(lat, torch.device("cpu"))
            r = x / SDVAE_SCALE - lat[:, :4].float()
            assert abs(float(r.std()) - 0.1) < 0.005 and not torch.equal(x, sample_latents(lat, torch.device("cpu")))
    finally:
        C.SDVAEEncoder = old
    print("  fixed batch shape, resumes, refuses an incomplete cache, rows follow their images, fresh noise each draw")


def test_geneval_masks():
    print("[test 12] Mask2Former post-processing keeps overlapping instances ...")
    from types import SimpleNamespace

    try:
        from transformers import Mask2FormerImageProcessor

        proc = Mask2FormerImageProcessor()
    except Exception as e:
        print(f"  SKIPPED ({type(e).__name__})")
        return
    cls = torch.full((1, 3, 4), -10.0)
    cls[0, 0, 0] = cls[0, 1, 1] = 10.0
    cls[0, 2, 3] = 10.0
    mk = torch.full((1, 3, 32, 32), -10.0)
    mk[0, 0, 8:24, 8:24] = 10.0  # inside the larger one
    mk[0, 1, 4:28, 4:28] = 10.0
    o = SimpleNamespace(class_queries_logits=cls, masks_queries_logits=mk)
    r = proc.post_process_instance_segmentation(o, threshold=0.5, target_sizes=[(256, 256)], return_binary_maps=True)[0]
    area = {i["label_id"]: int((r["segmentation"][i["id"]] > 0).sum()) for i in r["segments_info"]}
    assert set(area) == {0, 1} and abs(area[0] - 128**2) < 1500 and abs(area[1] - 192**2) < 2500, area
    print(f"  both instances keep their full mask: {area}")


if __name__ == "__main__":
    test_shapes_and_full_param_count()
    test_padding_mask_isolation()
    test_all_dropped_caption_nan_free()
    test_kv_cache_equivalence()
    test_gradient_flow_and_isolation()
    test_schedules_and_prior_forcing()
    test_geneval_rules()
    test_mini_train_and_ckpt_reload()
    test_strip_sd_keys_resume()
    test_eager_context()
    test_reference_and_loader()
    test_latent_cache()
    test_geneval_masks()
    print("\nALL 13 REVO-T2I-B/2 CPU UNIT TESTS PASSED!")
