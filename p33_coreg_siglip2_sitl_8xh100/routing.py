"""Shared forward / parameter-specific backward with explicit repa_to_encoder control."""
import torch

MODES = ('coreg','coreg_sg','coreg_io','vreg_sg','vreg_io','vreg_full')
IO = ('coreg_io','vreg_io')
FULL = ('coreg','vreg_full')

def encoder_cotangent(mode, c_in, c_target, img, sem, repa, beta, lam, audit=False, repa_to_encoder=False):
    # c_in and c_target are independent leaves with the same value as encoder output.
    # The derivative of semantic FM through the regression target is separate.
    assert mode in MODES
    enc_loss = img + (beta * sem if mode not in IO else 0) + (lam * repa if repa_to_encoder else 0)
    inputs = (c_in, c_target) if mode in FULL else (c_in,)
    grads = torch.autograd.grad(enc_loss, inputs, retain_graph=True, allow_unused=True)
    out = sum((g for g in grads if g is not None), torch.zeros_like(c_in))
    info = None
    if audit:
        def g(loss, x):
            r = torch.autograd.grad(loss, x, retain_graph=True, allow_unused=True)[0]
            return torch.zeros_like(x) if r is None else r
        gi, gs, gt, gr = g(img,c_in), g(sem,c_in), g(sem,c_target), g(repa,c_in)
        expected = gi + (beta*gs if mode not in IO else 0) + (beta*gt if mode in FULL else 0) + (lam*gr if repa_to_encoder else 0)
        torch.testing.assert_close(out, expected, rtol=3e-3, atol=1e-6)
        def norm(v): return float(v.float().norm())
        def cos(a,b): return float(torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0))
        info = {'image_input_norm':norm(gi),'semantic_input_norm_unweighted':norm(gs),'semantic_target_norm_unweighted':norm(gt),'repa_input_norm_unrouted':norm(gr),'repa_input_norm_weighted':norm(lam*gr),'encoder_cotangent_norm':norm(out),'cos_image_sem_input':cos(gi,gs),'cos_image_sem_target':cos(gi,gt),'cos_image_sem_full':cos(gi,gs+gt),'cos_image_repa':cos(gi,gr),'cos_repa_sem_input':cos(gr,gs),'cos_repa_sem_target':cos(gr,gt),'cos_repa_sem_full':cos(gr,gs+gt),'semantic_input_enabled':mode not in IO,'semantic_target_enabled':mode in FULL,'repa_to_encoder':bool(repa_to_encoder)}
    return out, info
