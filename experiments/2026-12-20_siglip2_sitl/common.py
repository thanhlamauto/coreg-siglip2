import hashlib
import re
import importlib.util
import json
import netrc
import os
import sys
from pathlib import Path

import torch
import safetensors.torch  # noqa: F401  diffusers 0.32 uses safetensors.torch without importing it

from train_reg_vreg import REGSiT, strip_sd_keys


def get_hf_token(prefer_data: bool = False) -> str | None:
    keys = ("DATA_HF_TOKEN", "HF_TOKEN") if prefer_data else ("HF_TOKEN", "DATA_HF_TOKEN")
    for k in keys:
        tok = (os.environ.get(k) or "").strip()
        if tok:
            return tok
    for p in (Path("/workspace/.hf_token"), Path.home() / ".cache" / "huggingface" / "token", Path("/root/.cache/huggingface/token")):
        if p.is_file():
            tok = p.read_text().strip()
            if tok:
                return tok
    return None


def get_wandb_auth() -> tuple[str | None, str]:
    key = (os.environ.get("WANDB_API_KEY") or "").strip() or None
    base_url = (os.environ.get("WANDB_BASE_URL") or "").strip()
    hosts = []
    if base_url:
        hosts.append(base_url.replace("https://", "").replace("http://", "").split("/")[0])
    hosts.extend(["api.forge.coreweave.com", "forge.coreweave.com", "api.wandb.ai"])
    if not key:
        try:
            nr = netrc.netrc()
            for h in hosts:
                auth = nr.authenticators(h)
                if auth and auth[2]:
                    key = auth[2].strip()
                    if not base_url:
                        base_url = f"https://{h}"
                    break
        except Exception:
            pass
    return key, base_url or "https://api.wandb.ai"


def load_module(name, path):
    sys.path.insert(0, str(Path(path).parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SIT_SIZES = {
    "B": dict(hidden_size=768, depth=12, num_heads=12, encoder_depth=4),
    "L": dict(hidden_size=1024, depth=24, num_heads=16, encoder_depth=8),
    "XL": dict(hidden_size=1152, depth=28, num_heads=16, encoder_depth=8),
}


def infer_sit_size(sd) -> str:
    """P3.2: SiT size from a REGSiT state dict (hidden width + depth)."""
    w = next(v for k, v in sd.items() if k.endswith("x_embedder.proj.weight"))
    depth = len({m.group(1) for k in sd for m in [re.match(r"(?:sit\.)?blocks\.(\d+)\.", k)] if m})
    for name, c in SIT_SIZES.items():
        if c["hidden_size"] == int(w.shape[0]) and c["depth"] == depth:
            return name
    raise ValueError(f"unknown SiT size hidden={int(w.shape[0])} depth={depth}")


def build_model(repa_dir, device="cuda", size="B"):
    c = SIT_SIZES[size]
    s = load_module("repa_sit", Path(repa_dir) / "models/sit.py")
    base = s.SiT(
        path_type="linear",
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=c["hidden_size"],
        decoder_hidden_size=c["hidden_size"],
        encoder_depth=c["encoder_depth"],
        depth=c["depth"],
        num_heads=c["num_heads"],
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        use_cfg=True,
        z_dims=[768],
        projector_dim=2048,
        fused_attn=True,
        qk_norm=False,
    )
    return REGSiT(base, s.modulate, 768).to(device).eval().requires_grad_(False)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def publish(path, repo, run, step, kind, metrics, entity, project, group):
    import wandb
    from huggingface_hub import HfApi

    path = Path(path)
    tok = get_hf_token(prefer_data=False)
    api = HfApi(token=tok)

    # Separate evaluation run avoids W&B nonmonotonic training history on delayed evaluations.
    def flatten(d, p=""):
        out = {}
        for k, v in d.items():
            key = f"{p}/{k}" if p else k
            if isinstance(v, dict):
                out.update(flatten(v, key))
            elif isinstance(v, (float, int)) and not isinstance(v, bool):
                out[key] = v
        return out

    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=f"runs/{run}/{kind}/{path.name}",
        repo_id=repo,
        repo_type="model",
    )
    wkey, wbase = get_wandb_auth()
    if wkey:
        os.environ["WANDB_API_KEY"] = wkey
    os.environ["WANDB_BASE_URL"] = wbase
    wandb.login(key=wkey, host=wbase, relogin=False)
    with wandb.init(
        entity=entity,
        project=project,
        group=group,
        name=f"{run}-{kind}-{step}",
        id=f"{run}-{kind}-{step}",
        resume="allow",
        job_type=kind,
        mode="online",
        settings=wandb.Settings(console="off", save_code=False, disable_git=True),
    ) as wb:
        wb.log({"train_step": step, **flatten(metrics)})
        artifact = wandb.Artifact(f"{run}-{kind}-{step}", type=kind)
        artifact.add_file(str(path))
        wb.log_artifact(artifact)
