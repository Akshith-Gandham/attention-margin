"""Test unlabeled initialization for cue-guided partner retrieval."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from anchor_initialization import SimilarityInit
from anchor_interventions import examples
from frozen_pooling import CORRELATIONS, OffDiagonalSA2, base, score


def initialize(transform):
    def make(arm, d):
        model = OffDiagonalSA2(arm, d)
        with torch.no_grad():
            model.qkv.weight[:2 * d].copy_(torch.from_numpy(np.concatenate([transform, transform])))
        return model

    return make


def whitening(x):
    covariance = np.cov(x.reshape(-1, x.shape[-1]).T)
    values, vectors = np.linalg.eigh(covariance)
    return ((vectors * np.maximum(values, 1e-3) ** -.5) @ vectors.T).astype(np.float32)


def run(job):
    r, seed, train_n, eval_n = job
    torch.set_num_threads(1)
    tr, _ = examples(train_n, 19000 + seed, r)
    diag = np.eye(tr.X.shape[-1], dtype=np.float32)
    models = {"random": OffDiagonalSA2, "identity": initialize(1.4 * diag),
              "whitened": initialize(1.4 * whitening(tr.X)), "known_keys": SimilarityInit}
    return fit_conditions(r, seed, tr, eval_n, models)


def fit_conditions(r, seed, tr, eval_n, models, evaluation=examples):
    sets = {name: evaluation(eval_n, 20000 + seed, r, name)[0]
            for name in ("intact", "break_partner_key", "move_cue")}
    metrics = {}
    for name, model in models.items():
        net, _ = base.fit("SA2", .003, 0., tr, tr.y, seed, epochs=25, model=model)
        metrics[name] = {key: score(torch.from_numpy(base.predict(net, split)), split.y)
                         for key, split in sets.items()}
    return {"correlation": r, "seed": seed, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--eval", type=int, default=2048)
    args = parser.parse_args()
    seeds = (70, 71, 72, 73)
    jobs = [(r, s, args.train, args.eval) for r, s in product(CORRELATIONS[1:], seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(run, jobs):
            rows.append(row)
            print(row["correlation"], row["seed"], flush=True)
    args.out.write_text(json.dumps({"seeds": seeds, "train": args.train, "eval": args.eval,
                                    "rows": rows}, indent=2)+"\n")


if __name__ == "__main__":
    main()
