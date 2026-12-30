"""torchrun test_ddp.py: DDP + block compile + gradient accumulation must give the gradients of the plain model (torch 2.7/2.8 can get this wrong)."""
import copy, os
import torch, torch._dynamo, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import models_fast as M
from unified import PriorGate, UnifiedWrapper

torch._dynamo.config.optimize_ddp = False
r, n, cuda = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), torch.cuda.is_available(); dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
if cuda: torch.cuda.set_device(dev)
if n > 1: dist.init_process_group("nccl" if cuda else "gloo")
M.SIT_CONFIGS["XL"] = dict(hidden_size=1152 if cuda else 192, depth=3, num_heads=16 if cuda else 4, encoder_depth=2)
reg = M.build_fast_reg_sit(os.environ["REPA_DIR"], "XL"); gate = PriorGate(M.SIT_CONFIGS["XL"]["hidden_size"]); gate.init_from(reg); torch.manual_seed(5)
for b in reg.sit.blocks: torch.nn.init.normal_(b.adaLN_modulation[1].weight, std=0.02)
torch.nn.init.normal_(reg.sit.final_layer.linear.weight, std=0.02); torch.nn.init.normal_(gate.prior_out_head.weight, std=0.02); reg.final_linear_cls.requires_grad_(False)
plain = UnifiedWrapper(reg, gate, 8, False, prior_drop_y=0.0).to(dev).train(); fast = copy.deepcopy(plain)
if cuda:
    for b in [*fast.m.sit.blocks, *fast.m.sit.projectors]: b.compile(dynamic=False)
    fast.prior.compile(dynamic=False)
net = DDP(fast, device_ids=[dev.index] if cuda else None, broadcast_buffers=False, gradient_as_bucket_view=True) if n > 1 else fast


def run(m, mb):
    torch.manual_seed(100 + 10 * r + mb); B = 8; f = lambda *s: torch.randn(*s, device=dev); y = torch.randint(0, 1000, (B,), device=dev); drop = torch.arange(B, device=dev) % 4 == 0
    v, h, lp = m(f(B, 4, 32, 32), torch.rand(B, device=dev), y, f(B, 768), f(B, 768), drop); return (v.pow(2).mean() + (v * f(*v.shape)).mean() + h.pow(2).mean() + lp) / 2


for mb in range(2):
    run(plain, mb).backward()
    if mb == 0 and n > 1:
        with net.no_sync(): run(net, mb).backward()
    else: run(net, mb).backward()
worst = 0.0
for (k, a), b in zip(plain.named_parameters(), fast.parameters()):
    if not a.requires_grad: continue
    if n > 1: dist.all_reduce(a.grad); a.grad /= n
    e = float((a.grad - b.grad).norm() / a.grad.norm().clamp(min=1e-8)); worst = max(worst, e); assert e < 1e-2, f"{k}: gradient differs by {e:.3f}"
if r == 0: print(f"DDP_OK {n} process(es), largest relative gradient difference {worst:.1e}")
if n > 1: dist.destroy_process_group()
