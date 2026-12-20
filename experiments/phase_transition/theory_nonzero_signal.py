import argparse
import time

import numpy as np
from scipy.optimize import nnls

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--Ts", type=int, nargs="+", required=True)
ap.add_argument("--rhos", type=float, nargs="+", required=True)
ap.add_argument("--samples", type=int, default=20000)
ap.add_argument("--taus", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()
t0 = time.time()
out = {}
for T in args.Ts:
    Bm = np.zeros((T, T - 1))
    Bm[0, :] = -1.0
    Bm[1:, :] = np.eye(T - 1)
    for rho in args.rhos:
        rng = np.random.default_rng(args.seed)
        g = rng.standard_normal((args.samples, T))
        xi = rng.standard_normal((args.samples, T))
        curve = []
        for tau in args.taus:
            beta = tau * (rho + xi[:, :1] - xi[:, 1:])
            w = g.copy()
            w[:, 1:] -= beta
            v = np.empty(args.samples)
            for i in range(args.samples):
                lam, _ = nnls(Bm, w[i])
                pr = Bm @ lam
                v[i] = pr @ pr
            curve.append(float(v.mean()))
        k = int(np.argmin(curve))
        m = curve[k]
        out[f"{T}/{rho}"] = {"m_star": m, "alpha_c": 1.0 / m, "tau_star": args.taus[k], "curve": curve}
        print(T, rho, "m*", round(m, 4), "alpha_c", round(1.0 / m, 4), "tau*", args.taus[k], flush=True)
write_result(args.out, build_manifest({"Ts": args.Ts, "rhos": args.rhos, "samples": args.samples, "taus": args.taus}, [args.seed], time.time() - t0), {"cells": out})
