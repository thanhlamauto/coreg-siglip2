"""creds.py check : W&B login and HF token.   creds.py smoke-ok FILE : put FILE on HF as <prefix>/_smoke_ok.txt. Never prints a key."""
import os, sys
os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import HfApi
api, repo, pre = HfApi(token=os.environ.get("HF_TOKEN") or None), os.environ["HF_REPO"], os.environ["HF_PREFIX"]
if sys.argv[1] == "check":
    import requests, wandb
    url = os.environ["WANDB_BASE_URL"].rstrip("/"); key = os.environ.get("WANDB_API_KEY") or wandb.api.api_key
    if not key: sys.exit("no W&B key: export WANDB_API_KEY=... or run wandb login")
    try: r = requests.post(url + "/graphql", auth=("api", key), json={"query": "{ viewer { username } }"}, timeout=30); ok = r.status_code == 200 and (r.json().get("data") or {}).get("viewer")
    except Exception as e: sys.exit(f"W&B at {url} is not reachable: {type(e).__name__}")
    if not ok: sys.exit(f"W&B at {url} refused the key (HTTP {r.status_code}). If the key belongs to another server, export WANDB_BASE_URL, e.g. https://api.wandb.ai")
    try: api.whoami(); i = api.repo_info(repo)
    except Exception as e: sys.exit(f"Hugging Face: token or repo {repo} is not usable: {type(e).__name__}. export HF_TOKEN=...")
    if not i.private and os.environ.get("ALLOW_PUBLIC") != "1": sys.exit(f"{repo} is PUBLIC: export ALLOW_PUBLIC=1 to upload there anyway")
    print(f"CREDS_OK W&B {url}, HF {repo} ({'private' if i.private else 'PUBLIC'})")
else:
    api.upload_file(path_or_fileobj=sys.argv[2], path_in_repo=f"{pre}/_smoke_ok.txt", repo_id=repo); print(f"HF_WRITE_OK https://huggingface.co/{repo}/blob/main/{pre}/_smoke_ok.txt")
