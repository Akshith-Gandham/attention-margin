"""Test mutual-agreement gating and same-count coherent decoys on fresh synthetic seeds."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
import torch
from confidence_gate import blend, calibrate
from frozen_pooling import (
    CORRELATIONS,
    OffDiagonalSA2,
    base,
    data,
    pooled_features,
    refit_head,
    score,
)

SEEDS = tuple(range(30, 38))
EVAL_CORRELATIONS = (.35, *CORRELATIONS)
DECOY_CORRELATION = CORRELATIONS[-1]


def predictions(model, heads, split):
    features, recovery, confidence = pooled_features(model, split)
    with torch.no_grad():
        logits = {name: head(features[name].double()).flatten().numpy() for name, head in heads.items()}
    return logits, confidence, recovery


def mutual_weights(matched, thresholds):
    return np.where(matched, thresholds[1], thresholds[0])


def mix(logits, weight):
    return logits["uniform"] + weight * (logits["learned_pair"] - logits["uniform"])


def fit_mutual_gate(model, heads, n, seed):
    splits = [data(n, 7000 + 10 * seed + i, r) for i, r in enumerate(CORRELATIONS)]
    predictions_by_strength = [predictions(model, heads, split) for split in splits]
    labels = np.concatenate([s.y for s in splits])
    mutual = np.concatenate([stats["mutual"] for _, stats, _ in predictions_by_strength])
    logits = {name: np.concatenate([z[name] for z, _, _ in predictions_by_strength])
              for name in ("uniform", "learned_pair")}
    weights = (0., .25, .5, .75, 1.)
    candidates = [(a, b) for a, b in product(weights, repeat=2) if a <= b]
    def loss(pair):
        return float(base.logloss_vec(mix(logits, mutual_weights(mutual, pair)), labels).mean())

    constant = min(weights, key=lambda w: loss((w, w)))
    return min(candidates, key=loss), constant


def with_decoy(control, seed):
    split = copy(control)
    split.X = control.X.copy()
    rng = np.random.default_rng(seed)
    ranks = np.where(control.native.numpy(), np.inf, rng.random(control.native.shape))
    pair = np.sort(np.argsort(ranks, axis=1)[:, :2], axis=1)
    rows = np.arange(len(control.y))[:, None]
    width = split.X.shape[2] - 1
    shared = rng.standard_normal((len(rows), 1, width))
    noise = rng.standard_normal((len(rows), 2, width))
    split.X[rows, pair, :-1] = (np.sqrt(DECOY_CORRELATION) * shared
                                + np.sqrt(1. - DECOY_CORRELATION) * noise)
    return split, pair


def evaluate(model, heads, split, gap_gate, mutual_gate, constant, decoy=None):
    logits, confidence, recovery = predictions(model, heads, split)
    gap, gap_weights = blend(logits, confidence["gap"], *gap_gate)
    weights = mutual_weights(confidence["mutual"], mutual_gate)
    logits.update(gap_gate=gap, mutual_gate=mix(logits, weights), constant_mix=mix(logits, constant))
    selection = {"planted_pair_recovery": recovery,
                 "mutual_agreement": float(confidence["mutual"].mean()),
                 "gap_gate_pair_weight": float(gap_weights.mean()),
                 "mutual_gate_pair_weight": float(weights.mean())}
    if decoy is not None:
        selection["decoy_pair_selected"] = float(np.mean(np.all(confidence["pairs"] == decoy, axis=1)))
    return {"selection": selection,
            "metrics": {name: score(torch.from_numpy(z), split.y) for name, z in logits.items()}}


def run(job):
    train_r, seed, train_count, cal_count, eval_count, epochs = job
    torch.set_num_threads(1)
    train = data(train_count, 5000 + seed, train_r)
    model, _ = base.fit("SA2", .003, 0., train, train.y, seed, epochs=epochs, model=OffDiagonalSA2)
    model.eval()
    features, _, _ = pooled_features(model, train)
    heads = {name: refit_head(features[name], train.y) for name in ("uniform", "learned_pair")}
    gap_gate = calibrate(model, heads, cal_count, seed)
    mutual_gate, constant = fit_mutual_gate(model, heads, cal_count, seed)
    results = []
    for r in EVAL_CORRELATIONS:
        control = data(eval_count, 9000 + seed, r)
        decoy, positions = with_decoy(control, 11_000 + seed)
        results.append({"train_correlation": train_r, "eval_correlation": r, "seed": seed,
                        "gap_gate": gap_gate, "mutual_gate": mutual_gate, "constant_pair_weight": constant,
                        "control": evaluate(model, heads, control, gap_gate, mutual_gate, constant),
                        "decoy": evaluate(model, heads, decoy, gap_gate, mutual_gate, constant, positions)})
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
    config = {"train": args.train, "cal_per_strength": args.cal, "eval_per_setting": args.eval,
              "epochs": args.epochs, "seeds": SEEDS, "decoy_correlation": DECOY_CORRELATION,
              "training_seed_offset": 5000, "calibration_seed_offset": 7000,
              "evaluation_seed_offset": 9000, "decoy_seed_offset": 11000}
    args.out.write_text(json.dumps({"config": config, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
