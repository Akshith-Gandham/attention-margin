"""Study a planted cue and decoy-aware training with paired synthetic evaluations."""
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
from pair_decoys import with_decoy

CUES = (0., .5, 1.5, 3.)
SEEDS = (40, 41, 42, 43)


def add_cue(split, strength):
    split.X[..., 0] += split.native.numpy() * strength


def run(job):
    correlation, seed, decoy_train, train_size, eval_size, epochs = job
    torch.set_num_threads(1)
    train = data(train_size, 5000 + seed, correlation)
    if decoy_train:
        train, _ = with_decoy(train, 11000 + seed)
    random = np.random.default_rng(6300 + seed)
    add_cue(train, random.choice(CUES, train_size)[:, None])
    model, _ = base.fit("SA2", .003, 0., train, train.y, seed, epochs=epochs, model=OffDiagonalSA2)
    model.eval()
    pooled, _, _ = pooled_features(model, train)
    heads = {key: refit_head(pooled[key], train.y) for key in ("uniform", "learned_pair")}
    rows = []
    for cue, decoy_eval in product(CUES, (False, True)):
        examples = data(eval_size, 12000 + seed, correlation)
        if decoy_eval:
            examples, decoy = with_decoy(examples, 14000 + seed)
        add_cue(examples, cue)
        features, recovered, stats = pooled_features(model, examples)
        accuracy = {name: score(head(features[name].double()), examples.y)
                    for name, head in heads.items()}
        accuracy["original"] = score(model.w(features["original_weights"]), examples.y)
        by_cue = examples.X[..., 0].argsort(axis=1)[:, -2:]
        idx = np.arange(eval_size)[:, None]
        accuracy["known_cue_coordinate"] = score(
            torch.from_numpy(examples.X[idx, by_cue, -1].sum(axis=1)), examples.y
        )
        rows.append({"correlation": correlation, "seed": seed, "cue": cue,
                     "decoy_train": decoy_train, "decoy_eval": decoy_eval,
                     "pair_recovery": recovered,
                     "decoy_pair_selected": float(np.mean(np.all(stats["pairs"] == decoy, axis=1)))
                     if decoy_eval else None,
                     "cue_pair_recovery": float(examples.native.numpy()[idx, by_cue].all(axis=1).mean()),
                     "metrics": accuracy})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train", type=int, default=4096)
    ap.add_argument("--eval", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    jobs = [(r, seed, condition, args.train, args.eval, args.epochs)
            for r, seed, condition in product(CORRELATIONS[1:], SEEDS, (False, True))]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for block in pool.map(run, jobs):
            rows.extend(block)
            first = block[0]
            print(first["correlation"], first["seed"], first["decoy_train"], flush=True)
    config = {"training_examples": args.train, "evaluation_examples": args.eval,
              "epochs": args.epochs, "seeds": SEEDS, "cue_levels": CUES,
              "training_seed_offset": 5000, "evaluation_seed_offset": 12000}
    args.out.write_text(json.dumps({"config": config, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
