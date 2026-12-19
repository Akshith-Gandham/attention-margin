"""Compare weight initialization with input whitening under a rotated nuisance transform."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from anchor_adaptive import fit_conditions, initialize, whitening
from anchor_interventions import examples
from frozen_pooling import CORRELATIONS, OffDiagonalSA2


def nuisance(d):
    rng = np.random.default_rng(20261)
    u, _ = np.linalg.qr(rng.normal(size=(d, d)))
    v, _ = np.linalg.qr(rng.normal(size=(d, d)))
    scales = np.geomspace(.25, 4., num=d)
    return ((u * (scales / np.sqrt(np.mean(scales**2)))) @ v.T).astype(np.float32)


def route(transform):
    def evaluate(n, seed, r, mode="intact"):
        split, partner = examples(n, seed, r, mode)
        split.X = split.X @ transform
        return split, partner

    return evaluate


def run(job):
    r, seed, n_train, n_eval = job
    torch.set_num_threads(1)
    raw_train, _ = examples(n_train, 19000 + seed, r)
    diag = np.eye(raw_train.X.shape[-1], dtype=np.float32)
    transform = nuisance(len(diag))
    distorted = route(transform)
    tr, _ = distorted(n_train, 19000 + seed, r)
    white = whitening(tr.X)
    methods = {"distorted_random": OffDiagonalSA2, "distorted_identity": initialize(1.4 * diag),
               "distorted_weight_whitening": initialize(1.4 * white)}
    result = fit_conditions(r, seed, tr, n_eval, methods, distorted)
    whitened = route(transform @ white)
    tr_white, _ = whitened(n_train, 19000 + seed, r)
    more = fit_conditions(r, seed, tr_white, n_eval,
                          {"input_whitening": initialize(1.4 * diag)}, whitened)
    result["metrics"].update(more["metrics"])
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train", type=int, default=4096)
    ap.add_argument("--eval", type=int, default=2048)
    args = ap.parse_args()
    seeds = (74, 75, 76, 77)
    jobs = [(r, s, args.train, args.eval) for r, s in product(CORRELATIONS[1:], seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(run, jobs):
            rows.append(row)
            print(row["correlation"], row["seed"], flush=True)
    args.out.write_text(json.dumps({"seeds": seeds, "train": args.train, "eval": args.eval,
                                    "distortion_condition_number": 16, "rows": rows}, indent=2)+"\n")


if __name__ == "__main__":
    main()
