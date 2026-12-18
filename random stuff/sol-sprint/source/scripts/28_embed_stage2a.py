import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", choices=("E0", "E1", "E2"))
ap.add_argument("--threads", type=int, default=8)
args = ap.parse_args()
torch.set_num_threads(args.threads)
ROOT = Path("cache/stage2a")
OUT = ROOT / "emb"
OUT.mkdir(exist_ok=True)
TMAX = 32


def load_texts():
    g = ROOT / "nyu-mll__glue" / "sst2"
    tr = pd.read_parquet(g / "train-00000-of-00001.parquet")
    te = pd.read_parquet(g / "validation-00000-of-00001.parquet")
    sub = tr.sample(n=20000, random_state=0).reset_index(drop=True)
    cut = int(0.8 * len(sub))
    sst = {"train": sub.iloc[:cut], "dev": sub.iloc[cut:], "test": te}
    sst = {k: (v["sentence"].tolist(), (2 * v["label"].to_numpy() - 1).astype(np.int8)) for k, v in sst.items()}
    with zipfile.ZipFile(ROOT / "takala__financial_phrasebank" / "data" / "FinancialPhraseBank-v1.0.zip") as z:
        name = [n for n in z.namelist() if n.endswith("Sentences_50Agree.txt")][0]
        rows = [ln.rsplit("@", 1) for ln in io.TextIOWrapper(z.open(name), encoding="latin-1").read().splitlines() if "@" in ln]
    fpb = pd.DataFrame(rows, columns=["text", "lab"])
    fpb = fpb[fpb.lab.isin(["positive", "negative"])].sample(frac=1.0, random_state=0).reset_index(drop=True)
    n = len(fpb)
    a, b = int(0.6 * n), int(0.8 * n)
    fp = {"train": fpb.iloc[:a], "dev": fpb.iloc[a:b], "test": fpb.iloc[b:]}
    fp = {k: (v["text"].tolist(), np.where(v["lab"] == "positive", 1, -1).astype(np.int8)) for k, v in fp.items()}
    d = ROOT / "zeroshot__twitter-financial-news-sentiment"
    ttr = pd.read_csv(d / "sent_train.csv")
    tte = pd.read_csv(d / "sent_valid.csv")
    ttr, tte = ttr[ttr.label != 2].sample(frac=1.0, random_state=0).reset_index(drop=True), tte[tte.label != 2].reset_index(drop=True)
    cut = int(0.8 * len(ttr))
    tw = {"train": ttr.iloc[:cut], "dev": ttr.iloc[cut:], "test": tte}
    tw = {k: (v["text"].tolist(), np.where(v["label"] == 1, 1, -1).astype(np.int8)) for k, v in tw.items()}
    return {"sst2": sst, "fpb": fp, "tfn": tw}


@torch.no_grad()
def embed(tok, model, texts, static):
    n = len(texts)
    d = model.config.hidden_size
    X = np.zeros((n, TMAX, d), dtype=np.float16)
    M = np.zeros((n, TMAX), dtype=bool)
    for i in range(0, n, 64):
        enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=TMAX + 2, return_tensors="pt")
        if static:
            h = model.embeddings.word_embeddings(enc["input_ids"])
        else:
            h = model(**enc).last_hidden_state
        am = enc["attention_mask"].clone()
        ids = enc["input_ids"]
        special = (ids == tok.cls_token_id) | (ids == tok.sep_token_id) | (ids == tok.pad_token_id)
        keep = (am.bool() & ~special)
        for j in range(h.shape[0]):
            t = h[j][keep[j]][:TMAX]
            X[i + j, :len(t)] = t.numpy().astype(np.float16)
            M[i + j, :len(t)] = True
    return X, M


data = load_texts()
info = {}
t0 = time.time()
for enc_name, repo, static in (("E1", "sentence-transformers__all-MiniLM-L6-v2", False), ("E2", "ProsusAI__finbert", False), ("E0", "sentence-transformers__all-MiniLM-L6-v2", True)):
    if args.encoder is not None and enc_name != args.encoder:
        continue
    path = ROOT / repo
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).eval()
    for ds, splits in data.items():
        for sp, (texts, y) in splits.items():
            X, M = embed(tok, model, texts, static)
            np.savez(OUT / f"{enc_name}_{ds}_{sp}.npz", X=X, M=M, y=y)
            info[f"{enc_name}_{ds}_{sp}"] = {"n": len(y), "pos": int((y > 0).sum()), "mean_len": float(M.sum(1).mean())}
            print(enc_name, ds, sp, len(y), round(time.time() - t0), flush=True)
info_name = f"info-{args.encoder}.json" if args.encoder else "info.json"
(OUT / info_name).write_text(json.dumps(info, indent=1))
