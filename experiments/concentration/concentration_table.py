import argparse
import itertools
import time

import numpy as np

from attnmargin.concentration import limit_curves
from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n-mc", type=int, default=100_000)
args = ap.parse_args()
t0 = time.time()
bs = np.linspace(0.0, 12.0, 97)
cells = {}
for T, a_v, kappa in itertools.product((8, 24, 48), (1.0, 2.0), (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)):
    acc, loss = limit_curves(bs, kappa, T, a_v, args.n_mc, seed=11)
    ia, il = int(np.argmax(acc)), int(np.argmin(loss))
    cells[f"T{T}_av{a_v}_k{kappa}"] = {
        "T": T, "a_v": a_v, "kappa": kappa, "b_acc": float(bs[ia]), "acc_max": float(acc[ia]),
        "acc_b0": float(acc[0]), "acc_b1": float(acc[8]), "b_loss": float(bs[il]),
        "loss_min": float(loss[il]), "loss_b0": float(loss[0]), "monotone_down_acc": bool(np.all(np.diff(acc) <= 2e-4)),
    }
cfg = {"n_mc": args.n_mc, "b_grid": [0.0, 12.0, 97], "seed": 11}
write_result(args.out, build_manifest(cfg, [11], time.time() - t0), {"cells": cells})
print("done", round(time.time() - t0, 1))
