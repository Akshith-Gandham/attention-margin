"""Compare covariance shrinkage and small target-domain calibration samples."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from anchor_adaptive import fit_conditions, initialize
from anchor_covariance_shift import CORRELATION, random_rotation
from anchor_distortion import nuisance, route

SEEDS = (86, 87, 88, 89)


def reg_whitener(tokens, shrinkage):
    covariance = np.cov(tokens.reshape(-1, tokens.shape[-1]).T)
    values, vectors = np.linalg.eigh(covariance)
    values = (1 - shrinkage) * values + shrinkage * values.mean()
    return ((vectors * np.maximum(values, 1e-3) ** -.5) @ vectors.T).astype(np.float32)


def run(seed):
    torch.set_num_threads(1)
    transform = nuisance(32)
    identity = np.eye(32, dtype=np.float32)
    rng = np.random.default_rng(35000 + seed)
    x = rng.standard_normal((64, 24, 32), dtype=np.float32)
    source = x @ transform @ random_rotation(1984)
    target = x @ transform
    maps = {"none": identity, "source_shrink": reg_whitener(source, .75),
            "target_4": reg_whitener(target[:4], 0.), "target_4_shrink": reg_whitener(target[:4], .05),
            "target_64": reg_whitener(target, 0.)}
    results = {}
    for name, white in maps.items():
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
