import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import time
from multiprocessing import Pool

import numpy as np

from attnmargin import cgmt
from attnmargin.data import PlantedSpec, head_and_query, make_planted
from attnmargin.manifest import build_manifest, write_result
from attnmargin.metrics import readout_accuracy, selection_rate
from attnmargin.svm import solve_att_svm

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=400)
ap.add_argument("--Ts", type=int, nargs="+", default=[4, 8])
ap.add_argument("--rhos", type=float, nargs="+", default=[0.5, 1.0, 2.0])
ap.add_argument("--fracs", type=float, nargs="+", default=[0.4, 0.7])
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(2000, 2030)))
ap.add_argument("--ntest", type=int, default=2000)
ap.add_argument("--workers", type=int, default=18)
ap.add_argument("--out", required=True)
args = ap.parse_args()
BETAS = [1.0, 4.0, float("inf")]


def key(T, rho, frac):
    return f"T{T}_rho{rho:g}_f{frac:g}"


def predict(cell):
    T, rho, frac = cell
    ac, _ = cgmt.alpha_c(rho, T, 400_000, 0)
    alpha = frac * ac
    pr = cgmt.hard_program(alpha, rho, T, 400_000, 1)
    pr2 = cgmt.hard_program(alpha, rho, T, 400_000, 11)
    out = {"alpha_c": ac, "alpha": alpha, "n": int(round(alpha * args.d)), "norm": pr.norm,
           "norm_seed2": pr2.norm, "cos": pr.cos, "cos_seed2": pr2.cos,
           "F_test": cgmt.selection_pred(rho, pr.cos, T)}
    for b in BETAS:
        out[f"acc_beta{b:g}"] = cgmt.accuracy_pred(rho, pr.norm, pr.cos, T, b)
    return key(*cell), out


def run(job):
    T, rho, n, seed = job
    spec = PlantedSpec.with_rho(n, T, args.d, rho)
    data = make_planted(spec, seed)
    test = make_planted(PlantedSpec.with_rho(args.ntest, T, args.d, rho), 20_000_000 + seed)
    v, z = head_and_query(args.d)
    res = solve_att_svm(data.X, z, data.q)
    if not res.feasible or res.p is None or res.norm_p is None:
        return job, None
    p = res.p
    nrm = res.norm_p
    row = {"norm": nrm, "cos": float(p[1] / nrm), "pval_over_norm": float(abs(p[0]) / nrm),
           "F_test": selection_rate(test.X, p, test.q)}
    for b in BETAS:
        row[f"acc_beta{b:g}"] = readout_accuracy(test.X, test.y, v, p, b)
    return job, row


if __name__ == "__main__":
    t0 = time.time()
    cells = [(T, r, f) for T in args.Ts for r in args.rhos for f in args.fracs]
    with Pool(min(len(cells), args.workers)) as pool:
        preds = dict(pool.map(predict, cells))
    print("predictions done", round(time.time() - t0, 1), flush=True)
    jobs = [(T, r, preds[key(T, r, f)]["n"], s) for (T, r, f) in cells for s in args.seeds]
    with Pool(args.workers) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    out = {}
    for T, r, f in cells:
        k = key(T, r, f)
        n = preds[k]["n"]
        sel = [row for (jb, row) in rows if jb[:3] == (T, r, n) and row is not None]
        cell = {"pred": preds[k], "n_seeds_ok": len(sel), "n_seeds": len(args.seeds)}
        for m in ("norm", "cos", "pval_over_norm", "F_test", *[f"acc_beta{b:g}" for b in BETAS]):
            vals = np.array([s[m] for s in sel])
            if len(vals):
                rng = np.random.default_rng(0)
                boots = np.median(vals[rng.integers(0, len(vals), (2000, len(vals)))], axis=1)
                cell[m] = {"median": float(np.median(vals)), "mean": float(vals.mean()),
                           "sd": float(vals.std()), "med_ci95": [float(np.percentile(boots, 2.5)),
                                                                 float(np.percentile(boots, 97.5))]}
        out[k] = cell
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    write_result(args.out, build_manifest(cfg, args.seeds, time.time() - t0), {"cells": out})
    print("done", round(time.time() - t0, 1), "s")
