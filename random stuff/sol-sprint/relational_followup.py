"""Compare learned and fixed pair selection on fresh synthetic relational inputs."""
import argparse
import concurrent.futures
import importlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR / "source/scripts"), str(SCRIPT_DIR.parents[1] / "scripts")]
stage = importlib.import_module("45_stage4_synthetic")
base = stage.base
ContextPool = stage.stage4.ContextPool

SEEDS = (10, 11, 12)
CORRELATIONS = (0.50, 0.75, 0.97**2)


def data(n, seed, correlation):
    split = stage.Planted(n, seed, "relational")
    native = split.native.numpy()
    keys = split.X[..., :-1]
    rng = np.random.default_rng(seed + 89_000)
    retain = correlation / 0.97**2
    keys[native] = (
        np.sqrt(retain) * keys[native]
        + np.sqrt(1 - retain) * rng.standard_normal(keys[native].shape)
    )
    return split


class OffDiagonalSA2(ContextPool):
    def context(self, x, mask):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        allowed = mask[:, None, None, :] & ~torch.eye(x.size(1), dtype=torch.bool, device=x.device)
        mixed = F.scaled_dot_product_attention(
            q[:, None], k[:, None], v[:, None], attn_mask=allowed
        ).squeeze(1)
        return (x + self.project(mixed)) * mask.unsqueeze(-1)


def fixed_pair(split):
    keys = split.X[..., :-1]
    keys = keys / np.linalg.norm(keys, axis=-1, keepdims=True)
    similarity = keys @ keys.transpose(0, 2, 1)
    i, j = np.tril_indices(keys.shape[1])
    similarity[:, i, j] = -np.inf
    first, second = np.divmod(similarity.reshape(len(keys), -1).argmax(1), keys.shape[1])
    rows = np.arange(len(keys))
    selected = np.stack((first, second), axis=1)
    recall = split.native.numpy()[rows[:, None], selected].all(1)
    logits = split.X[rows[:, None], selected, -1].sum(1)
    return {"accuracy": float(np.mean(np.sign(logits) == split.y)),
            "pair_recovery": float(recall.mean()), "log_loss": float(base.logloss_vec(logits, split.y).mean())}


def learned_metrics(net, split, off_diagonal):
    logits = []
    pair_hits, mass, neighbor_hits = [], [], []
    with torch.no_grad():
        for start in range(0, len(split.y), 256):
            idx = np.arange(start, min(start + 256, len(split.y)))
            x, mask, _ = split.batch(idx)
            native = split.native[idx]
            h = net.context(x, mask)
            weights = net.weights(h, mask)
            logits.extend(net.w((weights.unsqueeze(-1) * h).sum(1)).squeeze(1).numpy())
            mass.extend((weights * native).sum(1).numpy())
            pair_hits.extend(native.gather(1, weights.topk(2).indices).all(1).numpy())
            q, k, _ = net.qkv(x).chunk(3, dim=-1)
            scores = q @ k.transpose(1, 2)
            eye = torch.eye(x.shape[1], dtype=torch.bool)
            if off_diagonal:
                scores = scores.masked_fill(eye, -torch.inf)
            neighbor = scores.argmax(2)
            matched = native.gather(1, neighbor) & (neighbor != torch.arange(x.shape[1]))
            neighbor_hits.extend(matched[native].numpy())
    z = np.asarray(logits)
    return {"accuracy": float(np.mean(np.sign(z) == split.y)),
            "pair_recovery": float(np.mean(pair_hits)), "planted_mass": float(np.mean(mass)),
            "planted_query_partner_rate": float(np.mean(neighbor_hits)),
            "log_loss": float(base.logloss_vec(z, split.y).mean())}


def run(job):
    seed, correlation, train, dev, epochs = job
    torch.set_num_threads(1)
    tr = data(train, 3000 + seed, correlation)
    dv = data(dev, 4000 + seed, correlation)
    metrics = {"cosine_pair_sum": fixed_pair(dv)}
    for model, name in ((ContextPool, "SA2"), (OffDiagonalSA2, "off_diagonal_SA2")):
        net, _ = base.fit("SA2", .003, 0., tr, tr.y, seed, epochs=epochs, model=model)
        metrics[name] = learned_metrics(net, dv, model is OffDiagonalSA2)
    return {"seed": seed, "key_correlation": correlation, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--dev", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    jobs = [(seed, r, args.train, args.dev, args.epochs) for r, seed in product(CORRELATIONS, SEEDS)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(run, jobs):
            rows.append(row)
            print(f"Finished correlation={row['key_correlation']:.3f}, seed={row['seed']}", flush=True)
    config = {"epochs": args.epochs, "train": args.train, "dev": args.dev, "learning_rate": .003,
              "seeds": SEEDS, "training_seed_offset": 3000, "development_seed_offset": 4000}
    args.out.write_text(json.dumps({"config": config, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
