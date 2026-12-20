import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import isotonic_regression, linprog, minimize

from attnmargin import cgmt
from attnmargin.data import PlantedSpec, make_planted
from attnmargin.manifest import build_manifest, write_result
from attnmargin.svm import constraint_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--rho", type=float, default=1.0)
ap.add_argument("--ds", type=int, nargs="+", default=[200, 400, 800])
ap.add_argument("--solves", type=int, nargs="+", default=[10000, 20000, 40000])
ap.add_argument("--npts", type=int, default=25)
ap.add_argument("--span", type=float, default=0.12)
ap.add_argument("--boot", type=int, default=200)
ap.add_argument("--workers", type=int, default=18)
ap.add_argument("--out", required=True)
args = ap.parse_args()
T = 2


def run(job):
    d, a_v, n, seed = job
    spec = PlantedSpec(n=n, T=T, d=d, a_value=a_v, a_key=args.rho)
    data = make_planted(spec, seed)
    D = constraint_matrix(data.X, data.q)
    res = linprog(np.zeros(d), A_ub=-D, b_ub=-np.ones(len(D)), bounds=[(None, None)] * d, method="highs-ipm")
    return {0: 1.0, 2: 0.0}.get(int(res.status), -1.0)


def fit_n50(ns, ys):
    x = (ns - ns.mean()) / ns.std()

    def nll(b):
        z = b[0] + b[1] * x
        return float(np.sum(np.logaddexp(0, z) - ys * z))

    res = minimize(nll, [0.0, -1.0], method="BFGS")
    b0, b1 = res.x
    return float(ns.mean() - ns.std() * b0 / b1) if b1 < 0 else float("nan")


def iso_n50(ns, ys):
    u = np.unique(ns)
    m = np.array([ys[ns == x].mean() for x in u])
    fit = isotonic_regression(-m).x * -1.0
    k = np.where(fit < 0.5)[0]
    if len(k) == 0 or k[0] == 0:
        return float("nan")
    i = k[0]
    x0, x1, y0, y1 = u[i - 1], u[i], fit[i - 1], fit[i]
    return float(x0 + (y0 - 0.5) / (y0 - y1) * (x1 - x0)) if y0 > y1 else float(0.5 * (x0 + x1))


if __name__ == "__main__":
    t0 = time.time()
    ac = cgmt.alpha_c_t2(args.rho)
    out = {"alpha_c": ac, "cells": {}}
    seed = 5_000_000
    with Pool(args.workers) as pool:
        for d, total in zip(args.ds, args.solves):
            nc = ac * d
            grid = np.unique(np.round(np.linspace((1 - args.span) * nc, (1 + args.span) * nc, args.npts)).astype(int))
            per = total // len(grid)
            for tag, a_v in (("av_rho", args.rho), ("av_0", 0.0)):
                jobs = []
                for n in grid:
                    for _ in range(per):
                        jobs.append((d, a_v, int(n), seed))
                        seed += 1
                raw = np.array(pool.map(run, jobs, chunksize=32), dtype=float)
                n_err = int((raw < 0).sum())
                keep = raw >= 0
                jobs = [j for j, k in zip(jobs, keep) if k]
                res = raw[keep]
                ns = np.array([j[2] for j in jobs], dtype=float)
                n50 = fit_n50(ns, res)
                rng = np.random.default_rng(1)
                boots = []
                for _ in range(args.boot):
                    ii = rng.integers(0, len(ns), len(ns))
                    boots.append(fit_n50(ns[ii], res[ii]))
                iso = iso_n50(ns, res)
                e = n50 / nc - 1.0
                se = float(np.std(boots) / nc)
                out["cells"][f"d{d}_{tag}"] = {"d": d, "a_v": a_v, "n_c": nc, "n50": n50, "rel_err": e,
                                                "rel_err_se": se, "d_times_err": e * d,
                                                "d_times_err_se": se * d, "iso_n50": iso, "iso_d_times_err": (iso / nc - 1.0) * d, "solves": len(jobs), "lp_errors": n_err,
                                                "feasible_frac": float(res.mean())}
                print(d, tag, "n50", round(n50, 2), "n_c", round(nc, 2), "d*err", round(e * d, 3), "iso", round((iso / nc - 1.0) * d, 3),
                      "+-", round(se * d, 3), round(time.time() - t0), "s", flush=True)
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    write_result(args.out, build_manifest(cfg, [5_000_000], time.time() - t0), out)
    print("done", round(time.time() - t0, 1), "s")
