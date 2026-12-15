import argparse
import time

import numpy as np
from scipy.optimize import nnls

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--Ts", type=int, nargs="+", required=True)
ap.add_argument("--samples", type=int, default=400000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()
t0 = time.time()
rng = np.random.default_rng(args.seed)
out = {}
for T in args.Ts:
    B = np.zeros((T, T - 1))
    B[0, :] = -1.0
    B[1:, :] = np.eye(T - 1)
    v = np.empty(args.samples)
    for i in range(args.samples):
        g = rng.standard_normal(T)
        lam, _ = nnls(B, g)
        pr = B @ lam
        v[i] = pr @ pr
    delta = float(v.mean())
    se = float(v.std() / np.sqrt(args.samples))
    out[str(T)] = {"delta": delta, "se": se, "alpha_c": 1.0 / delta,
                   "alpha_c_se": se / delta**2}
    print(T, out[str(T)])
write_result(args.out, build_manifest({"Ts": args.Ts, "samples": args.samples}, [args.seed], time.time() - t0), out)
