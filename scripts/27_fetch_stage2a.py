import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path("cache/stage2a")
ROOT.mkdir(parents=True, exist_ok=True)
api = HfApi()
MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"],
    "ProsusAI/finbert": ["config.json", "model.safetensors", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"],
}
DATASETS = {
    "nyu-mll/glue": ["sst2/train-00000-of-00001.parquet", "sst2/validation-00000-of-00001.parquet"],
    "takala/financial_phrasebank": ["data/FinancialPhraseBank-v1.0.zip"],
    "zeroshot/twitter-financial-news-sentiment": ["sent_train.csv", "sent_valid.csv"],
}
ap = argparse.ArgumentParser()
ap.add_argument("--verify", type=Path, help="Fetch exact recorded revisions and verify all input hashes")
args = ap.parse_args()
expected = json.loads(args.verify.read_text()) if args.verify else None
prov = {}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


for kind, table in (("model", MODELS), ("dataset", DATASETS)):
    for repo, files in table.items():
        if expected is None:
            info = api.model_info(repo) if kind == "model" else api.dataset_info(repo)
            lic = getattr(info.card_data, "license", None) if info.card_data else None
            revision = info.sha
        else:
            lic = expected[repo]["license"]
            revision = expected[repo]["revision"]
        entry = {"kind": kind, "revision": revision, "license": lic, "files": {}}
        for fn in files:
            p = hf_hub_download(repo, fn, repo_type=kind, revision=revision, local_dir=str(ROOT / repo.replace("/", "__")))
            file_info = {"bytes": os.path.getsize(p), "sha256": sha(p)}
            if expected is not None and file_info != expected[repo]["files"][fn]:
                raise ValueError(f"Checksum mismatch: {repo}/{fn}")
            entry["files"][fn] = file_info
            print(kind, repo, fn, file_info["bytes"], flush=True)
        prov[repo] = entry
if expected is not None and prov != expected:
    raise ValueError("Fetched input manifest differs from the recorded manifest")
out = ROOT / "verified_sources.json" if expected is not None else Path("docs/STAGE2A_PROVENANCE.json")
out.write_text(json.dumps(prov, indent=1))
