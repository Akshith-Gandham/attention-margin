"""Test label-free calibration when covariance comes from a mismatched domain."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from anchor_adaptive import fit_conditions, initialize, whitening
from anchor_distortion import nuisance, route

SEEDS = (82, 83, 84, 85)
CORRELATION = .75


def random_rotation(seed):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    return q.astype(np.float32)


def calibration(seed, transform):
    rng = np.random.default_rng(34000 + seed)
    x = rng.standard_normal((64, 24, 32), dtype=np.float32)
    shifted = transform @ random_rotation(1984)
    return {"identity": np.eye(32, dtype=np.float32), "matched": whitening(x @ transform),
            "mismatched": whitening(x @ shifted),
            "mixed": whitening(np.concatenate([x[:16] @ transform, x[16:] @ shifted]))}


def run(seed):
    torch.set_num_threads(1)
    transform = nuisance(32)
    identity = np.eye(32, dtype=np.float32)
    results = {}
    for name, white in calibration(seed, transform).items():
        prep = route(transform @ white)
        tr, _ = prep(4096, 19000 + seed, CORRELATION)
        result = fit_conditions(CORRELATION, seed, tr, 2048, {name: initialize(1.4 * identity)}, prep)
        results.update(result["metrics"])
    return {"seed": seed, "metrics": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, SEEDS))
    args.out.write_text(json.dumps({"correlation": CORRELATION, "rows": rows}, indent=2)+"\n")


if __name__ == "__main__":
    main()
