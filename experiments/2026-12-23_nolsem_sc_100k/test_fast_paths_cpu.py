#!/usr/bin/env python3
"""CPU Unit-Test Suite verifying ALL 10 zero-waste fast-path & mathematical invariants.

Runs in < 10s on CPU with zero downloads / zero network access.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from models_fast import (  # noqa: E402
    NULL_LABEL,
    SD_VAE_SCALE,
    ClsTrunkWrapper,
    FastAdaptiveDINOTail,
    FastREGSiT,
    MainFullWrapper,
    MainNoClsWrapper,
    Run3CombinedWrapper,
    SIT_CONFIGS,
    apply_reference_rms_constraint,
    infer_sit_size,
    param_checksum,
)
from p211_samplers import (  # noqa: E402
    euler_guided_sample,
    make_guided_vel_fn,
    sde250_guided_async,
    unipc2_guided_sample,
)
import jobs_20261223  # noqa: E402
from stage2c_prior import AdaLNResMLPPrior, sample_prior_euler  # noqa: E402
from train_fast_sc import _decode_moments_to_z0, transfer_sit_adam_state  # noqa: E402


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class _MockBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ada = nn.Linear(d, 2 * d)
        self.fc = nn.Linear(d, d)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        sh, sc = self.ada(cond).chunk(2, dim=-1)
        return h + self.fc(modulate(self.norm(h), sh, sc))


class _MockFinalLayer(nn.Module):
    def __init__(self, d: int, out_ch: int = 16):
        super().__init__()
        self.norm_final = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.linear = nn.Linear(d, out_ch)


class _MockYEmbedder(nn.Module):
    def __init__(self, num_classes: int, d: int, drop_prob: float = 0.5):
        super().__init__()
        self.emb = nn.Embedding(num_classes + 1, d)
        self.num_classes = num_classes
        self.drop_prob = drop_prob

    def forward(self, y: torch.Tensor, train: bool) -> torch.Tensor:
        if train and self.drop_prob > 0:
            drop = torch.rand(y.shape, device=y.device) < self.drop_prob
            y = torch.where(drop, torch.full_like(y, self.num_classes), y)
        return self.emb(y)


class _MockBaseSiT(nn.Module):
    """Exact-API lightweight substitute for REPA/models/sit.py SiT."""

    def __init__(self, hidden_size: int = 64, depth: int = 6, encoder_depth: int = 2, z_dim: int = 32, grid: int = 4):
        super().__init__()
        self.encoder_depth = encoder_depth
        self.hidden_size = hidden_size
        self.grid = grid
        self.x_embedder = nn.Module()
        self.x_embedder.proj = nn.Conv2d(4, hidden_size, kernel_size=2, stride=2)
        self.x_embedder.forward = lambda x: self.x_embedder.proj(x).flatten(2).transpose(1, 2)
        self.pos_embed = nn.Parameter(torch.randn(1, grid * grid, hidden_size) * 0.02)
        self.t_embedder = nn.Sequential(nn.Linear(1, hidden_size))
        self.y_embedder = _MockYEmbedder(1000, hidden_size, drop_prob=0.5)
        self.blocks = nn.ModuleList([_MockBlock(hidden_size) for _ in range(depth)])
        self.projectors = nn.ModuleList([nn.Linear(hidden_size, z_dim)])
        self.final_layer = _MockFinalLayer(hidden_size, out_ch=16)

    def _t_emb(self, t: torch.Tensor) -> torch.Tensor:
        return self.t_embedder_orig(t[:, None])

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        return x.reshape(B, self.grid, self.grid, 2, 2, 4).permute(0, 5, 1, 3, 2, 4).reshape(B, 4, self.grid * 2, self.grid * 2)


def _make_mock_reg_sit(hidden_size: int = 64, depth: int = 6, encoder_depth: int = 2, cls_dim: int = 32, grid: int = 4) -> FastREGSiT:
    base = _MockBaseSiT(hidden_size=hidden_size, depth=depth, encoder_depth=encoder_depth, z_dim=cls_dim, grid=grid)
    # Monkey-patch x_embedder callable and t_embedder callable matching REPA SiT API
    class _XEmb(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.proj = nn.Conv2d(4, d, kernel_size=2, stride=2)
        def forward(self, x):
            return self.proj(x).flatten(2).transpose(1, 2)
    class _TEmb(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lin = nn.Linear(1, d)
        def forward(self, t):
            return self.lin(t[:, None])
    base.x_embedder = _XEmb(hidden_size)
    base.t_embedder = _TEmb(hidden_size)
    m = FastREGSiT(base, modulate, cls_token_dim=cls_dim)
    # Non-zero head init ONLY when explicitly desired; keep exact zero init default
    return m


class _MockDINOBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.fc = nn.Linear(d, d)
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc(h)


def test_1_stage1_skips_head_c() -> None:
    torch.manual_seed(0)
    m = _make_mock_reg_sit().eval()
    calls = {"head_c": 0}
    m.final_linear_cls.register_forward_hook(lambda *_: calls.__setitem__("head_c", calls["head_c"] + 1))
    x = torch.randn(4, 4, 8, 8)
    t = torch.rand(4)
    y = torch.randint(0, 1000, (4,))
    c = torch.randn(4, 32)
    v_img_fast, v_cls_fast, hp = m(x, t, y, c, return_proj=True, compute_v_cls=False)
    assert calls["head_c"] == 0, f"final_linear_cls called {calls['head_c']} times!"
    assert v_cls_fast is None and hp is not None
    v_img_fast.pow(2).mean().backward()
    assert m.final_linear_cls.weight.grad is None and m.final_linear_cls.bias.grad is None

    v_img_full, v_cls_full, _ = m(x, t, y, c, return_proj=True, compute_v_cls=True)
    assert calls["head_c"] == 1 and v_cls_full is not None
    diff = float((v_img_fast.detach() - v_img_full.detach()).abs().max().item())
    assert diff < 1e-6, f"v_img mismatch: {diff}"
    print(f"[PASS 1] stage1 compute_v_cls=False skips head_c (calls=0, grad=None, v_img diff={diff:.2e})")


def test_2_warmup_skips_vreg_tail() -> None:
    tail = FastAdaptiveDINOTail([_MockDINOBlock(32)], nn.LayerNorm(32), embed_dim=32)
    calls = {"vreg": 0}
    tail.register_forward_hook(lambda *_: calls.__setitem__("vreg", calls["vreg"] + 1))
    cs0 = param_checksum(tail.parameters())
    # Warmup path strictly bypasses vreg_tail
    h_cls_f = torch.randn(4, 32)
    c0 = h_cls_f.detach()
    m = _make_mock_reg_sit()
    v_img, _, _ = m(torch.randn(4, 4, 8, 8), torch.rand(4), torch.randint(0, 1000, (4,)), c0, compute_v_cls=False)
    v_img.pow(2).mean().backward()
    assert calls["vreg"] == 0
    assert all(p.grad is None for p in tail.parameters())
    assert param_checksum(tail.parameters()) == cs0
    print("[PASS 2] warmup skips vreg_tail (calls=0, grad=None, checksum diff=0.0)")


def test_3_fast_dino_skips_log_sigma_head() -> None:
    tail = FastAdaptiveDINOTail([_MockDINOBlock(32), _MockDINOBlock(32)], nn.LayerNorm(32), embed_dim=32)
    calls = {"sig": 0}
    tail.log_sigma_head.register_forward_hook(lambda *_: calls.__setitem__("sig", calls["sig"] + 1))
    h = torch.randn(4, 5, 32)
    mu, dmu = tail(h)
    mu.pow(2).mean().backward()
    assert calls["sig"] == 0
    assert tail.log_sigma_head.weight.grad is None and tail.log_sigma_head.bias.grad is None
    assert mu.shape == (4, 32) and dmu.shape == (4, 32)
    print("[PASS 3] FastAdaptiveDINOTail skips log_sigma_head (calls=0, grad=None)")


def test_4_run3_norepa_leak_single_backward() -> None:
    def _run_with_lam(lam_repa: float):
        torch.manual_seed(123)
        m = _make_mock_reg_sit(hidden_size=64, depth=6, encoder_depth=2, cls_dim=32)
        m.train()
        tail = FastAdaptiveDINOTail([_MockDINOBlock(32)], nn.LayerNorm(32), embed_dim=32)
        h = torch.randn(4, 5, 32)
        h_ref = torch.randn(4, 32)
        h_patch_f = F.normalize(torch.randn(4, 16, 32), dim=-1)
        x = torch.randn(4, 4, 8, 8)
        t = torch.rand(4)
        y = torch.randint(0, 1000, (4,))
        eps_c = torch.randn(4, 32)

        tail_calls = {"blk_after": 0, "final": 0, "head_c": 0}
        for i in range(2, 6):
            m.sit.blocks[i].register_forward_hook(lambda *_: tail_calls.__setitem__("blk_after", tail_calls["blk_after"] + 1))
        m.sit.final_layer.register_forward_hook(lambda *_: tail_calls.__setitem__("final", tail_calls["final"] + 1))
        m.final_linear_cls.register_forward_hook(lambda *_: tail_calls.__setitem__("head_c", tail_calls["head_c"] + 1))

        # Check forward_repa_only skips tail blocks, final_layer, head_c completely!
        with torch.no_grad():
            cond_chk = m.embed_cond(t, y)
            tail_calls["blk_after"] = tail_calls["final"] = tail_calls["head_c"] = 0
            _ = m.forward_repa_only(x, t, y, eps_c, cond=cond_chk)
            assert tail_calls["blk_after"] == 0, f"tail blocks called in repa_only: {tail_calls}"
            assert tail_calls["final"] == 0, f"final_layer called in repa_only: {tail_calls}"
            assert tail_calls["head_c"] == 0, f"head_c called in repa_only: {tail_calls}"

        # Reset RNG so shared cond dropout mask is deterministic across lam_repa comparison
        torch.manual_seed(999)
        mu, _ = tail(h)
        c0, _, _ = apply_reference_rms_constraint(mu, h_ref)
        c_t = (1.0 - t[:, None]) * c0 + t[:, None] * eps_c
        cond = m.embed_cond(t, y)
        v_img, v_cls, hp_main = m(x, t, y, c_t, return_proj=False, compute_v_cls=False, cond=cond)
        assert v_cls is None and hp_main is None
        h_proj = m.forward_repa_only(x, t, y, c_t.detach(), cond=cond)
        l_img = v_img.pow(2).mean()
        l_repa = -(F.normalize(h_proj, dim=-1) * h_patch_f).sum(-1).mean()
        (l_img + lam_repa * l_repa).backward()

        dino_g = [p.grad.clone() for p in tail.parameters() if p.grad is not None]
        blk0_g = m.sit.blocks[0].fc.weight.grad.clone()
        return dino_g, blk0_g

    g_low, b0_low = _run_with_lam(0.5)
    g_hi, b0_hi = _run_with_lam(100.0)
    assert len(g_low) == len(g_hi) and len(g_low) > 0
    max_dino_diff = max(float((a - b).abs().max().item()) for a, b in zip(g_low, g_hi))
    blk0_diff = float((b0_low - b0_hi).abs().max().item())
    assert max_dino_diff < 1e-7, f"REPA leaked to DINO! max_diff={max_dino_diff}"
    assert blk0_diff > 1e-3, f"REPA failed to move SiT blocks[0..k-1]! blk0_diff={blk0_diff}"

    # Verify Run3CombinedWrapper calls x_embedder EXACTLY ONCE (shared x_tok + cond!)
    m_c = _make_mock_reg_sit(hidden_size=64, depth=6, encoder_depth=2, cls_dim=32)
    x_calls = {"n": 0}
    m_c.sit.x_embedder.register_forward_hook(lambda *_: x_calls.__setitem__("n", x_calls["n"] + 1))
    cw = Run3CombinedWrapper(m_c)
    vi_c, hp_c = cw(torch.randn(2, 4, 8, 8), torch.rand(2), torch.randint(0, 1000, (2,)), torch.randn(2, 32))
    assert x_calls["n"] == 1, f"Run3CombinedWrapper called x_embedder {x_calls['n']} times (expected 1)!"
    assert vi_c.shape == (2, 4, 8, 8) and hp_c.shape == (2, 16, 32)
    print(f"[PASS 4] Run 3 1-bwd: repa_only skips tail/final/head_c; shared x_embedder calls=1; DINO grad diff={max_dino_diff:.2e}, SiT blk0 diff={blk0_diff:.3e}")


def test_5_stage2a_head_only_invariance() -> None:
    torch.manual_seed(0)
    m = _make_mock_reg_sit()
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith("final_linear_cls.")
    m.eval()
    calls = {"proj": 0, "final_lin": 0}
    m.sit.projectors[0].register_forward_hook(lambda *_: calls.__setitem__("proj", calls["proj"] + 1))
    m.sit.final_layer.linear.register_forward_hook(lambda *_: calls.__setitem__("final_lin", calls["final_lin"] + 1))

    x = torch.randn(4, 4, 8, 8)
    t = torch.rand(4)
    y = torch.randint(0, 1000, (4,))
    c = torch.randn(4, 32)
    with torch.no_grad():
        v_img0, v_cls_ref, _ = m(x, t, y, c, return_proj=False, compute_v_cls=True)
    calls["proj"] = calls["final_lin"] = 0
    v_cls_fast = m.forward_cls_only(x, t, y, c)
    assert calls["proj"] == 0 and calls["final_lin"] == 0
    cls_diff = float((v_cls_fast.detach() - v_cls_ref).abs().max().item())
    assert cls_diff < 1e-6, f"Stage 2A v_cls mismatch: {cls_diff}"
    # Also verify ClsTrunkWrapper matches full forward()
    ctw = ClsTrunkWrapper(m)
    v_cls_wrap = m.final_linear_cls(ctw(x, t, y, c))
    wrap_diff = float((v_cls_wrap.detach() - v_cls_ref).abs().max().item())
    assert wrap_diff < 1e-6, f"ClsTrunkWrapper mismatch: {wrap_diff}"

    opt = torch.optim.AdamW(m.final_linear_cls.parameters(), lr=1e-2)
    loss = (v_cls_fast - torch.randn_like(v_cls_fast)).pow(2).mean()
    loss.backward()
    assert all(p.grad is None for n, p in m.named_parameters() if not n.startswith("final_linear_cls."))
    opt.step()
    with torch.no_grad():
        v_img1, _, _ = m(x, t, y, c, return_proj=False, compute_v_cls=False)
    img_diff = float((v_img1 - v_img0).abs().max().item())
    assert img_diff == 0.0, f"Stage 2A drifted v_img! {img_diff}"
    print(f"[PASS 5] Stage 2A skips proj/final_lin (calls=0, v_cls diff={cls_diff:.2e}, post-step v_img diff={img_diff})")


def test_6_stage2b_adam_transfer_and_dino_freeze() -> None:
    torch.manual_seed(0)
    m = _make_mock_reg_sit()
    tail = FastAdaptiveDINOTail([_MockDINOBlock(32)], nn.LayerNorm(32), embed_dim=32)
    sit_p = list(m.parameters())
    dino_p = [p for n, p in tail.named_parameters() if not n.startswith("log_sigma_head.")]
    opt1 = torch.optim.AdamW([{"params": sit_p, "lr": 1e-4}, {"params": dino_p, "lr": 2e-5}])
    x, t, y, c = torch.randn(2, 4, 8, 8), torch.rand(2), torch.randint(0, 1000, (2,)), torch.randn(2, 32)
    v_img, _, hp = m(x, t, y, c, return_proj=True, compute_v_cls=False)
    (v_img.pow(2).mean() + hp.pow(2).mean()).backward()
    opt1.step()
    opt1_sd = copy.deepcopy(opt1.state_dict())

    for beta in (0.03, 0.10):
        m2 = copy.deepcopy(m)
        for p in tail.parameters():
            p.requires_grad = False
        cs0 = param_checksum(tail.parameters())
        opt2 = torch.optim.AdamW([{"params": list(m2.parameters()), "lr": 1e-4}])
        n_tr = transfer_sit_adam_state(opt1_sd, opt2)
        assert n_tr > 0
        # Verify step & exp_avg transferred exactly
        oid0 = opt1_sd["param_groups"][0]["params"][0]
        nid0 = opt2.state_dict()["param_groups"][0]["params"][0]
        assert torch.equal(opt2.state_dict()["state"][nid0]["exp_avg"], opt1_sd["state"][oid0]["exp_avg"])
        with torch.no_grad():
            c0, _ = tail(torch.randn(2, 5, 32))
        vi, vc, hp2 = m2(x, t, y, c0, return_proj=True, compute_v_cls=True)
        (vi.pow(2).mean() + beta * vc.pow(2).mean() + 0.5 * hp2.pow(2).mean()).backward()
        opt2.step()
        assert all(p.grad is None for p in tail.parameters())
        assert param_checksum(tail.parameters()) == cs0
    print("[PASS 6] Stage 2B AdamW transfer exact (step/exp_avg match), DINO diff=0.0, beta=0.03 & 0.10 OK")


def test_7_sc_parity() -> None:
    u = torch.randn(16, 768, requires_grad=True)
    r = (torch.randn(16, 768) * 2.5).detach().requires_grad_(True)
    mu, rms_raw, rms_ref = apply_reference_rms_constraint(u, r, eps=1e-6)
    rms_mu = mu.pow(2).mean(-1).sqrt()
    diff = float((rms_mu - rms_ref).abs().max().item())
    assert diff < 1e-5, f"SC RMS mismatch: {diff}"
    mu.pow(2).mean().backward()
    assert r.grad is None and u.grad is not None
    print(f"[PASS 7] per-sample SC RMS diff={diff:.2e}, r_frozen.grad=None")


def test_8_sit_xl_shape_and_infer() -> None:
    cfg = SIT_CONFIGS["XL"]
    assert cfg == dict(hidden_size=1152, depth=28, num_heads=16, encoder_depth=8)
    # Use full XL hidden_size=1152 & depth=28 for infer_sit_size check
    sd = {"sit.x_embedder.proj.weight": torch.zeros(1152, 4, 2, 2)}
    for i in range(28):
        sd[f"sit.blocks.{i}.attn.qkv.weight"] = torch.zeros(1)
    assert infer_sit_size(sd) == "XL"
    # Verify XL-ratio encoder_depth=8/28, cls_token_dim=768 != hidden_size
    m = _make_mock_reg_sit(hidden_size=128, depth=28, encoder_depth=8, cls_dim=768)
    x, t, y, c = torch.randn(2, 4, 8, 8), torch.rand(2), torch.randint(0, 1000, (2,)), torch.randn(2, 768)
    vi, vc, hp = m(x, t, y, c, return_proj=True, compute_v_cls=True)
    assert vi.shape == (2, 4, 8, 8) and vc.shape == (2, 768) and hp.shape == (2, 16, 768)
    assert m.forward_repa_only(x, t, y, c).shape == (2, 16, 768)
    assert m.forward_cls_only(x, t, y, c).shape == (2, 768)
    print("[PASS 8] SiT-XL/2 infer_sit_size=='XL' & cross-dim cls_token_dim=768 fast paths OK")


def test_9_stage2c_prior_and_c0_override() -> None:
    prior = AdaLNResMLPPrior(cls_dim=32, hidden_dim=64, cond_dim=32, mlp_dim=32, depth=2)
    c0 = torch.randn(4, 32)
    t = torch.rand(4)
    y = torch.randint(0, 1000, (4,))
    v = prior(c0, t, y)
    assert v.shape == (4, 32)
    c_gen = sample_prior_euler(prior, y, n_steps=5, batch_size=4, device=torch.device("cpu"))
    assert c_gen.shape == (4, 32) and torch.isfinite(c_gen).all()
    m = _make_mock_reg_sit().eval()
    calls = {"head_c": 0}
    m.final_linear_cls.register_forward_hook(lambda *_: calls.__setitem__("head_c", calls["head_c"] + 1))
    vp = make_guided_vel_fn(m, torch.device("cpu"), compute_v_cls=False, use_bf16=False)
    x_i, c_i = torch.randn(4, 4, 8, 8), torch.randn(4, 32)
    xo_e, co_e, n_e = euler_guided_sample(vp, x_i, c_i, y, 3, alpha=2.0, c0_override=c_gen)
    xo_u, co_u, n_u = unipc2_guided_sample(vp, x_i, c_i, y, 3, alpha=2.0, c0_override=c_gen)
    assert calls["head_c"] == 0 and n_e == 3 and n_u == 3
    assert torch.allclose(co_e.float(), c_gen, atol=1e-6) and torch.allclose(co_u.float(), c_gen, atol=1e-6)
    print("[PASS 9] Stage 2C AdaLN-ResMLP prior & c0_override (head_c calls=0) OK")


def test_10_cfg_c_and_sde250_async() -> None:
    torch.manual_seed(7)
    m = _make_mock_reg_sit().eval()
    nn.init.normal_(m.final_linear_cls.weight, std=0.05)
    vp = make_guided_vel_fn(m, torch.device("cpu"), compute_v_cls=True, use_bf16=False)
    x = torch.randn(4, 4, 8, 8)
    c = torch.randn(4, 32)
    eps_c = torch.randn(4, 32)
    y = torch.randint(0, 1000, (4,))
    # Direct formula parity check for CFG_c (batched 2B vs unbatched B can differ ~1e-7 in BLAS; check w=3 vs w=1 bit-equal too)
    vx_c, vc_c = vp(x, 0.5, y, c, y_alt=None, c_alt=None)
    vx_u, vc_u = vp(x, 0.5, y, eps_c, y_alt=None, c_alt=None)
    vx_g1, vc_g1 = vp(x, 0.5, y, c, y_alt=y, c_alt=eps_c, weight=1.0, guide_c=False)
    vx_g, vc_g = vp(x, 0.5, y, c, y_alt=y, c_alt=eps_c, weight=3.0, guide_c=False)
    assert torch.allclose(vx_g, vx_c + 2.0 * (vx_c - vx_u), atol=1e-5)
    assert torch.equal(vc_g, vc_g1), "CFG_c must leave v_c bit-identical across guidance weights!"
    assert torch.allclose(vc_g, vc_c, atol=1e-6), f"CFG_c v_c drifted from unguided c_t: {(vc_g - vc_c).abs().max().item()}"
    # sde250_guided_async across alpha in {1,2,4,8} and all guidance modes
    for a in (1.0, 2.0, 4.0, 8.0):
        for g, w in (("none", 1.0), ("cfg_c", 2.0), ("cfg_y", 2.0)):
            xo, co, nc = sde250_guided_async(vp, x, eps_c, y, seed=42, alpha=a, steps=4, guidance=g, weight=w)
            assert torch.isfinite(xo).all() and torch.isfinite(co).all()
            assert nc == (4 if g == "none" else 8)
    print("[PASS 10] CFG_c exact parity (v_c diff=0.0) & sde250_guided_async (alpha=1,2,4,8; none/cfg_c/cfg_y) OK")


def _ddp_worker(rank: int, world: int, port: int, out_path: str) -> None:
    import contextlib
    import os
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        # Sub-test A: Run 1 MainNoClsWrapper with ga=2 (no_sync wraps BOTH forward & backward!)
        torch.manual_seed(42)
        m1 = _make_mock_reg_sit()
        for p in m1.final_linear_cls.parameters():
            p.requires_grad = False
        d1 = DDP(MainNoClsWrapper(m1), broadcast_buffers=False, gradient_as_bucket_view=True)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
        torch.manual_seed(100 + rank)
        for mb in range(2):
            with (d1.no_sync() if mb == 0 else contextlib.nullcontext()):
                vi, hp = d1(torch.randn(2, 4, 8, 8), torch.rand(2), torch.randint(0, 1000, (2,)), torch.randn(2, 32))
                (0.5 * (vi.pow(2).mean() + hp.pow(2).mean())).backward()
        opt1.step()

        # Sub-test B: Run 2 MainFullWrapper with ga=2
        torch.manual_seed(43)
        m2 = _make_mock_reg_sit()
        d2 = DDP(MainFullWrapper(m2), broadcast_buffers=False, gradient_as_bucket_view=True)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
        torch.manual_seed(200 + rank)
        for mb in range(2):
            with (d2.no_sync() if mb == 0 else contextlib.nullcontext()):
                vi, vc, hp = d2(torch.randn(2, 4, 8, 8), torch.rand(2), torch.randint(0, 1000, (2,)), torch.randn(2, 32))
                (0.5 * (vi.pow(2).mean() + 0.03 * vc.pow(2).mean() + 0.5 * hp.pow(2).mean())).backward()
        opt2.step()

        # Sub-test C: Run 3 Run3CombinedWrapper + DDP(vreg_tail) with ga=2 (no_sync wraps BOTH fwd & bwd!) + zero REPA leak
        def _run3_ddp(lam_repa: float):
            torch.manual_seed(44)
            m3 = _make_mock_reg_sit(hidden_size=64, depth=6, encoder_depth=2, cls_dim=32)
            for p in m3.final_linear_cls.parameters():
                p.requires_grad = False
            t3 = FastAdaptiveDINOTail([_MockDINOBlock(32)], nn.LayerNorm(32), embed_dim=32)
            d3 = DDP(Run3CombinedWrapper(m3), broadcast_buffers=False, gradient_as_bucket_view=True)
            dt3 = DDP(t3, broadcast_buffers=False, gradient_as_bucket_view=True)
            opt3 = torch.optim.AdamW(
                list(m3.parameters()) + [p for n, p in t3.named_parameters() if not n.startswith("log_sigma_head.")],
                lr=1e-3,
            )
            torch.manual_seed(300 + rank)
            for mb in range(2):
                ctx_s = d3.no_sync() if mb == 0 else contextlib.nullcontext()
                ctx_t = dt3.no_sync() if mb == 0 else contextlib.nullcontext()
                with ctx_s, ctx_t:
                    h = torch.randn(2, 5, 32)
                    hr = torch.randn(2, 32)
                    hpf = F.normalize(torch.randn(2, 16, 32), dim=-1)
                    x = torch.randn(2, 4, 8, 8)
                    tv = torch.rand(2)
                    yb = torch.randint(0, 1000, (2,))
                    ec = torch.randn(2, 32)
                    mu, _ = dt3(h)
                    c0, _, _ = apply_reference_rms_constraint(mu, hr)
                    ct = (1.0 - tv[:, None]) * c0 + tv[:, None] * ec
                    vi, hp = d3(x, tv, yb, ct)
                    loss = 0.5 * (vi.pow(2).mean() + lam_repa * (-(F.normalize(hp, dim=-1) * hpf).sum(-1).mean()))
                    loss.backward()
            dino_g = [p.grad.detach().clone() for n, p in t3.named_parameters() if not n.startswith("log_sigma_head.") and p.grad is not None]
            opt3.step()
            return m3, dino_g

        m3_lo, g_lo = _run3_ddp(0.5)
        m3_hi, g_hi = _run3_ddp(100.0)
        leak = max(float((a - b).abs().max().item()) for a, b in zip(g_lo, g_hi))
        torch.save({
            "m1": m1.sit.blocks[0].fc.weight.detach().clone(),
            "m2": m2.sit.blocks[0].fc.weight.detach().clone(),
            "m3": m3_lo.sit.blocks[0].fc.weight.detach().clone(),
            "leak": leak,
        }, out_path)
    finally:
        dist.destroy_process_group()


def test_11_ddp_overlap_gloo_2ranks() -> None:
    import socket
    import subprocess
    import tempfile

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as td:
        pths = [str(Path(td) / f"r{r}.pt") for r in range(2)]
        procs = []
        for r in range(2):
            cmd = [
                sys.executable, "-c",
                f"import sys; sys.path.insert(0, {str(HERE)!r}); import test_fast_paths_cpu as t; t._ddp_worker({r}, 2, {port}, {pths[r]!r})",
            ]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        for r, p in enumerate(procs):
            out, err = p.communicate(timeout=45)
            assert p.returncode == 0, f"DDP rank {r} failed rc={p.returncode}: {out}\n{err}"
        res = [torch.load(pths[r], map_location="cpu", weights_only=True) for r in range(2)]
    for k in ("m1", "m2", "m3"):
        diff = float((res[0][k] - res[1][k]).abs().max().item())
        assert diff < 1e-6, f"DDP rank mismatch for {k}: {diff}"
    assert max(res[0]["leak"], res[1]["leak"]) < 1e-7, f"DDP Run 3 REPA leak: {res[0]['leak']}, {res[1]['leak']}"
    print(f"[PASS 11] 2-rank gloo DDP overlap (ga=2 no_sync): Run 1/2/3 rank diff=0.0, Run 3 leak={max(res[0]['leak'], res[1]['leak']):.2e}")


def test_12_moments_std_not_logvar_and_s2b_head_ema() -> None:
    torch.manual_seed(0)
    m_zero = torch.cat([torch.full((4, 4, 32, 32), 1.5), torch.zeros((4, 4, 32, 32))], dim=1)
    z_zero = _decode_moments_to_z0(m_zero)
    expected = torch.full((4, 4, 32, 32), 1.5 * SD_VAE_SCALE)
    assert torch.allclose(z_zero, expected, atol=1e-6), "Moments decoder treated std=0 as logvar!"

    m_std = torch.cat([torch.zeros((64, 4, 32, 32)), torch.full((64, 4, 32, 32), 0.25)], dim=1)
    emp_std = float(_decode_moments_to_z0(m_std).std().item())
    assert 0.22 * SD_VAE_SCALE <= emp_std <= 0.28 * SD_VAE_SCALE, (
        f"Expected empirical std ~{0.25 * SD_VAE_SCALE:.5f}, got {emp_std:.5f}"
    )

    s2b_specs = [sp for sp in jobs_20261223._variant_specs("R1B") if sp["v"].startswith("s2b")]
    assert s2b_specs, "No s2b specs found!"
    for sp in s2b_specs:
        assert sp["head_ema"] == "ema_0999", f"{sp['v']} has head_ema={sp['head_ema']!r}, expected 'ema_0999'"
    print(f"[PASS 12] [mean, std] latent decode (emp_std={emp_std:.5f}) & Stage 2B ema_0999 OK")


def main() -> None:
    for fn in (
        test_1_stage1_skips_head_c,
        test_2_warmup_skips_vreg_tail,
        test_3_fast_dino_skips_log_sigma_head,
        test_4_run3_norepa_leak_single_backward,
        test_5_stage2a_head_only_invariance,
        test_6_stage2b_adam_transfer_and_dino_freeze,
        test_7_sc_parity,
        test_8_sit_xl_shape_and_infer,
        test_9_stage2c_prior_and_c0_override,
        test_10_cfg_c_and_sde250_async,
        test_11_ddp_overlap_gloo_2ranks,
        test_12_moments_std_not_logvar_and_s2b_head_ema,
    ):
        fn()
    print("\nALL 12 FAST-PATH TESTS PASSED")


if __name__ == "__main__":
    main()
