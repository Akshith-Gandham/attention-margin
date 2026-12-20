import argparse
import time

import numpy as np

from attnmargin.cgmt import alpha_c
from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--cells", nargs="+", required=True)
ap.add_argument("--n-mc", type=int, default=2_000_000)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--out", required=True)
args = ap.parse_args()
t0 = time.time()
out = {}
for c in args.cells:
    T, rho = c.split(":")
    vals = [alpha_c(float(rho), int(T), N=args.n_mc, seed=s)[0] for s in args.seeds]
    out[c] = {"alpha_c": vals, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
              "rel_sd": float(np.std(vals, ddof=1) / np.mean(vals))}
    print(c, out[c]["mean"], out[c]["rel_sd"], flush=True)
write_result(args.out, build_manifest({"cells": args.cells, "n_mc": args.n_mc}, args.seeds, time.time() - t0), {"cells": out})
