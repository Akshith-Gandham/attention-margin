"""Calibrate pair pooling on separate samples and replicate the frozen-layer comparison."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from frozen_pooling import (
    CORRELATIONS,
    OffDiagonalSA2,
    base,
    data,
    pooled_features,
    refit_head,
    score,
)

SEEDS = tuple(range(20, 28))


def predictions(model, heads, split):
    pools, recovery, confidence = pooled_features(model, split)
    with torch.no_grad():
        logits = {name: head(pools[name].double()).flatten().numpy() for name, head in heads.items()}
        logits["as_trained"] = model.w(pools["original_weights"]).flatten().numpy()
    return logits, confidence["gap"], recovery


def blend(logits, confidence, threshold, width):
    if threshold is None:
        return logits["uniform"], np.zeros_like(confidence)
    weight = np.clip((confidence - threshold) / width, 0., 1.)
    z = logits["uniform"] + weight * (logits["learned_pair"] - logits["uniform"])
    return z, weight


def calibrate(model, heads, n, seed):
    samples = [data(n, 7000 + 10 * seed + i, r) for i, r in enumerate(CORRELATIONS)]
    preds = [predictions(model, heads, split) for split in samples]
    confidence = np.concatenate([p[1] for p in preds])
    y = np.concatenate([s.y for s in samples])
    logits = {name: np.concatenate([p[0][name] for p in preds])
              for name in ("uniform", "learned_pair")}
    candidates = [(None, 1.)]
    for q in (0., .25, .50, .75, .90):
        t = float(np.quantile(confidence, q))
        for width in (.10, .25, .50):
            candidates.append((t, width))
    threshold, width = min(
        candidates,
        key=lambda p: float(base.logloss_vec(blend(logits, confidence, *p)[0], y).mean()),
    )
    return threshold, width


def run(job):
    train_r, seed, n_train, n_cal, n_eval, epochs = job
    torch.set_num_threads(1)
    train = data(n_train, 5000 + seed, train_r)
    model, _ = base.fit("SA2", .003, 0., train, train.y, seed, epochs=epochs, model=OffDiagonalSA2)
    model.eval()
    pools, _, _ = pooled_features(model, train)
    heads = {name: refit_head(x, train.y) for name, x in pools.items()}
    threshold, width = calibrate(model, heads, n_cal, seed)
    results = []
    for r in CORRELATIONS:
        split = data(n_eval, 8000 + seed, r)
        pred, confidence, recovery = predictions(model, heads, split)
        mixed, weights = blend(pred, confidence, threshold, width)
        metrics = {name: score(torch.from_numpy(z), split.y) for name, z in pred.items()}
        metrics["confidence_gate"] = score(torch.from_numpy(mixed), split.y)
        results.append({"train_correlation": train_r, "eval_correlation": r, "seed": seed,
                        "gate_threshold": threshold, "gate_width": width,
                        "mean_pair_weight": float(weights.mean()), "exact_pair_recovery": recovery,
                        "metrics": metrics})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--cal", type=int, default=1024)
    parser.add_argument("--eval", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    jobs = [(r, seed, args.train, args.cal, args.eval, args.epochs)
            for r, seed in product(CORRELATIONS[1:], SEEDS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for block in pool.map(run, jobs):
            rows.extend(block)
            print(f"Finished train correlation={block[0]['train_correlation']:.3f}, seed={block[0]['seed']}", flush=True)
    config = {"train": args.train, "cal_per_strength": args.cal, "eval_per_strength": args.eval,
              "epochs": args.epochs, "seeds": SEEDS, "training_seed_offset": 5000,
              "calibration_seed_offset": 7000, "eval_seed_offset": 8000}
    args.out.write_text(json.dumps({"config": config, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
