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
prov = {}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


for kind, table in (("model", MODELS), ("dataset", DATASETS)):
    for repo, files in table.items():
        info = api.model_info(repo) if kind == "model" else api.dataset_info(repo)
        lic = getattr(info.card_data, "license", None) if info.card_data else None
        entry = {"kind": kind, "revision": info.sha, "license": lic, "files": {}}
        for fn in files:
            p = hf_hub_download(repo, fn, repo_type=kind, revision=info.sha, local_dir=str(ROOT / repo.replace("/", "__")))
            entry["files"][fn] = {"bytes": os.path.getsize(p), "sha256": sha(p)}
            print(kind, repo, fn, entry["files"][fn]["bytes"], flush=True)
        prov[repo] = entry
json.dump(prov, open("docs/STAGE2A_PROVENANCE.json", "w"), indent=1)
