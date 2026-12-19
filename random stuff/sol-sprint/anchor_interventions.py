"""Test whether a cued anchor routes attention to an uncued predictive partner."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from cue_length_controls import ARMS
from frozen_pooling import CORRELATIONS, base, data, score
from pair_decoys import with_decoy

SEEDS = (50, 51, 52, 53)
CUE = 3.
INTERVENTIONS = ("intact", "break_partner_key", "replace_partner", "move_cue", "drop_cue")


def examples(n, seed, correlation, intervention="intact"):
    split, decoy = with_decoy(data(n, seed, correlation), seed + 70000)
    rng = np.random.default_rng(seed + 80000)
    rows = np.arange(n)
    planted = np.where(split.native.numpy())[1].reshape(n, 2)
    side = rng.integers(0, 2, size=n)
    anchor, partner = planted[rows, side], planted[rows, 1 - side]
    # The anchor's value is independent of the label. Only its uncued partner carries it.
    split.X[rows, anchor, -1] = rng.choice([-1., 1.], n) + .25 * rng.standard_normal(n)
    replacement_keys = rng.standard_normal((n, split.X.shape[-1] - 1), dtype=np.float32)
    replacement_value = rng.choice([-1., 1.], n) + .25 * rng.standard_normal(n)
    if intervention in ("break_partner_key", "replace_partner"):
        split.X[rows, partner, :-1] = replacement_keys
    if intervention == "replace_partner":
        split.X[rows, partner, -1] = replacement_value
    if intervention != "drop_cue":
        cued = decoy[rows, side] if intervention == "move_cue" else anchor
        split.X[rows, cued, 0] += CUE
    return split, partner


def cosine_reference(split):
    keys = split.X[..., :-1].copy()
    rows = np.arange(len(keys))
    anchor = keys[..., 0].argmax(axis=1)
    # The cue coordinate is known to this reference and is excluded from the search.
    keys = keys[..., 1:]
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True).clip(min=1e-8)
    affinity = (keys * keys[rows, anchor, None]).sum(axis=-1)
    affinity[rows, anchor] = -np.inf
    partner = affinity.argmax(axis=1)
    logits = split.X[rows, partner, -1]
    return score(torch.from_numpy(logits), split.y), partner


def run(job):
    r, seed, n_train, n_eval, epochs = job
    torch.set_num_threads(1)
    tr, _ = examples(n_train, 17000 + seed, r)
    nets = {}
    for arm, name, cls in ARMS:
        nets[name], _ = base.fit(arm, .003, 0., tr, tr.y, seed, epochs=epochs, model=cls)
    rows = []
    for intervention in INTERVENTIONS:
        dv, partner = examples(n_eval, 18000 + seed, r, intervention)
        values = {name: score(torch.from_numpy(base.predict(net, dv)), dv.y)
                  for name, net in nets.items()}
        reference, retrieved = cosine_reference(dv)
        values["cue_cosine_reference"] = reference
        rows.append({"correlation": r, "seed": seed, "intervention": intervention,
                     "reference_partner_recovery": float((retrieved == partner).mean()),
                     "metrics": values})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--eval", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    jobs = [(r, s, args.train, args.eval, args.epochs) for r, s in product(CORRELATIONS[1:], args.seeds)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for block in pool.map(run, jobs):
            rows.extend(block)
            print(block[0]["correlation"], block[0]["seed"], flush=True)
    config = {"train": args.train, "eval": args.eval, "epochs": args.epochs, "seeds": args.seeds,
              "cue": CUE, "training_seed_offset": 17000, "evaluation_seed_offset": 18000}
    args.out.write_text(json.dumps({"config": config, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
