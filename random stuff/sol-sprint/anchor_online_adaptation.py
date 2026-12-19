"""Keep the network frozen and compare covariance adaptation with paired alignment."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from anchor_adaptive import initialize
from anchor_covariance_shift import random_rotation
from anchor_distortion import nuisance, route
from anchor_target_calibration import reg_whitener
from frozen_pooling import CORRELATIONS, base, score

SEEDS = (90, 91, 92, 93)


def run(job):
    r, seed = job
    torch.set_num_threads(1)
    source = nuisance(32)
    u, s, vh = np.linalg.svd(source)
    rescaled = (u * s[::-1]) @ vh
    rotated = rescaled @ random_rotation(1984)
    rng = np.random.default_rng(36000 + seed)
    common = rng.standard_normal((64, 24, 32), dtype=np.float32)
    source_white = reg_whitener(common @ source, 0.)
    src_input = source @ source_white
    source_examples = route(src_input)
    train, _ = source_examples(4096, 19000 + seed, r)
    identity = np.eye(32, dtype=np.float32)
    net, _ = base.fit("SA2", .003, 0., train, train.y, seed, epochs=25,
                      model=initialize(1.4 * identity))
    reports = {}
    for shift, target in (("same", source), ("rescaled", rescaled), ("rotated_rescaled", rotated)):
        target_white = reg_whitener(common[:4] @ target, 0.)
        tgt_input = target @ target_white
        src_anchor = (common[:4] @ src_input).reshape(-1, 32)
        tgt_anchor = (common[:4] @ tgt_input).reshape(-1, 32)
        a, _, b = np.linalg.svd(tgt_anchor.T @ src_anchor)
        alignment = a @ b
        maps = {"unchanged": target @ source_white, "target_whitening": tgt_input,
                "target_whitening_and_alignment": tgt_input @ alignment}
        arms = {}
        for method, mapping in maps.items():
            gen = route(mapping)
            interventions = {}
            for key in ("intact", "break_partner_key", "move_cue"):
                split, _ = gen(2048, 20000 + seed, r, key)
                interventions[key] = score(torch.from_numpy(base.predict(net, split)), split.y)
            arms[method] = interventions
        reports[shift] = arms
    return {"correlation": r, "seed": seed, "metrics": reports}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, product(CORRELATIONS[1:], SEEDS)))
    args.out.write_text(json.dumps({"source_calibration_sequences": 64,
                                    "target_calibration_sequences": 4, "rows": rows}, indent=2)+"\n")


if __name__ == "__main__":
    main()
