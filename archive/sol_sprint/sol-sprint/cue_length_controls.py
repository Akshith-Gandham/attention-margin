"""Compare token-local and contextual cue use while doubling sequence length."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from cue_training import CUES, SEEDS, add_cue
from frozen_pooling import CORRELATIONS, OffDiagonalSA2, base, data, score
from pair_decoys import with_decoy
from relational_followup import ContextPool

ARMS = (("M2", "token_local", ContextPool), ("broadcast", "broadcast", ContextPool),
        ("SA2", "contextual", OffDiagonalSA2))


def extended(split, seed):
    rng = np.random.default_rng(seed)
    n, tokens, dim = split.X.shape
    noise = rng.standard_normal((n, tokens, dim), dtype=np.float32)
    noise[..., -1] = rng.choice([-1., 1.], (n, tokens)) + .25 * noise[..., -1]
    split.X = np.concatenate((split.X, noise), axis=1)
    split.mask = torch.cat((split.mask, torch.ones_like(split.mask)), 1)
    split.native = torch.cat((split.native, torch.zeros_like(split.native)), 1)


def run(job):
    r, seed, decoy_train, train_count, eval_count, epochs = job
    torch.set_num_threads(1)
    tr = data(train_count, 5000 + seed, r)
    if decoy_train:
        tr, _ = with_decoy(tr, 11000 + seed)
    add_cue(tr, np.random.default_rng(6300 + seed).choice(CUES, train_count)[:, None])
    models = {}
    for arm, name, cls in ARMS:
        net, _ = base.fit(arm, .003, 0., tr, tr.y, seed, epochs=epochs, model=cls)
        models[name] = net
    rows = []
    for cue, decoy_eval, length in product((0., 1.5, 3.), (False, True), (24, 48)):
        dv = data(eval_count, 12000 + seed, r)
        if decoy_eval:
            dv, _ = with_decoy(dv, 14000 + seed)
        add_cue(dv, cue)
        if length == 48:
            extended(dv, 16000 + seed)
        metrics = {name: score(torch.from_numpy(base.predict(net, dv)), dv.y)
                   for name, net in models.items()}
        rows.append({"correlation": r, "seed": seed, "cue": cue, "tokens": length,
                     "decoy_train": decoy_train, "decoy_eval": decoy_eval, "metrics": metrics})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--eval", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    jobs = [(r, seed, decoy, args.train, args.eval, args.epochs)
            for r, seed, decoy in product(CORRELATIONS[1:], SEEDS, (False, True))]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for block in pool.map(run, jobs):
            rows.extend(block)
            first = block[0]
            print(first["correlation"], first["seed"], first["decoy_train"], flush=True)
    config = {"train": args.train, "eval": args.eval, "epochs": args.epochs, "seeds": SEEDS,
              "training_tokens": 24, "evaluation_tokens": [24, 48],
              "training_seed_offset": 5000, "evaluation_seed_offset": 12000,
              "extension_seed_offset": 16000}
    args.out.write_text(json.dumps({"config": config, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
