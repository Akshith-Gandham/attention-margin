"""Compare extra training and similarity initialization on the one-cued-token task."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import torch
from anchor_interventions import examples
from frozen_pooling import CORRELATIONS, OffDiagonalSA2, base, score

SEEDS = (51, 53, 55, 60, 62, 63)


class SimilarityInit(OffDiagonalSA2):
    def __init__(self, arm, d):
        super().__init__(arm, d)
        with torch.no_grad():
            # The cue and the value do not participate in the initial similarity.
            rank = self.qkv.out_features // 3
            axes = torch.arange(d - 2)
            self.qkv.weight[:2 * rank].zero_()
            self.qkv.weight[axes, axes + 1] = 1.4
            self.qkv.weight[axes + rank, axes + 1] = 1.4


CONDITIONS = (("random_25", OffDiagonalSA2, 25), ("random_75", OffDiagonalSA2, 75),
              ("similarity_25", SimilarityInit, 25))


def run(job):
    correlation, seed, train_count, eval_count = job
    torch.set_num_threads(1)
    tr, _ = examples(train_count, 17000 + seed, correlation)
    interventions = ("intact", "break_partner_key", "move_cue")
    sets = {name: examples(eval_count, 18000 + seed, correlation, name)[0] for name in interventions}
    results = {}
    for name, model, epochs in CONDITIONS:
        net, _ = base.fit("SA2", .003, 0., tr, tr.y, seed, epochs=epochs, model=model)
        results[name] = {k: score(torch.from_numpy(base.predict(net, s)), s.y) for k, s in sets.items()}
    return {"correlation": correlation, "seed": seed, "metrics": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--eval", type=int, default=2048)
    args = parser.parse_args()
    jobs = [(r, seed, args.train, args.eval) for r, seed in product(CORRELATIONS[1:], SEEDS)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(run, jobs):
            rows.append(row)
            print(row["correlation"], row["seed"], flush=True)
    config = {"train": args.train, "eval": args.eval, "seeds": SEEDS,
              "training_seed_offset": 17000, "evaluation_seed_offset": 18000,
              "epochs": {name: epochs for name, _, epochs in CONDITIONS}}
    args.out.write_text(json.dumps({"config": config, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
