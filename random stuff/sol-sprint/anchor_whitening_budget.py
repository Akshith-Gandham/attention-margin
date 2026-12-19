"""Test the unlabeled sample budget and source needed for input whitening."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from anchor_adaptive import fit_conditions, initialize, whitening
from anchor_distortion import nuisance, route
from frozen_pooling import CORRELATIONS


def run(job):
    r, seed, train_n, eval_n = job
    torch.set_num_threads(1)
    transform = nuisance(32)
    distorted = route(transform)
    unlabeled, _ = distorted(4096, 31000 + seed, r)
    rng = np.random.default_rng(32000 + seed)
    null = rng.standard_normal((64, 24, 32), dtype=np.float32) @ transform
    identity = np.eye(32, dtype=np.float32)
    maps = {"none": identity, "task_16": whitening(unlabeled.X[:16]),
            "task_64": whitening(unlabeled.X[:64]), "task_4096": whitening(unlabeled.X),
            "gaussian_64": whitening(null)}
    results = {}
    for key, white in maps.items():
        prep = route(transform @ white)
        train, _ = prep(train_n, 19000 + seed, r)
        row = fit_conditions(r, seed, train, eval_n, {key: initialize(1.4 * identity)}, prep)
        results.update(row["metrics"])
    return {"correlation": r, "seed": seed, "metrics": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train", type=int, default=4096)
    ap.add_argument("--eval", type=int, default=2048)
    args = ap.parse_args()
    seeds = (78, 79, 80, 81)
    jobs = [(r, s, args.train, args.eval) for r, s in product(CORRELATIONS[1:], seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(run, jobs):
            rows.append(row)
            print(row["correlation"], row["seed"], flush=True)
    args.out.write_text(json.dumps({"seeds": seeds, "train": args.train, "eval": args.eval,
                                    "unlabeled_seed_offset": 31000,
                                    "gaussian_seed_offset": 32000, "rows": rows}, indent=2)+"\n")


if __name__ == "__main__":
    main()
