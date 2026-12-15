import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import time
from multiprocessing import Pool

import numpy as np
import torch

from attnmargin import cgmt
from attnmargin.data import PlantedSpec, head_and_query, make_planted
from attnmargin.manifest import build_manifest, write_result
from attnmargin.metrics import attention_stats, cosine, readout_accuracy, selection_rate
from attnmargin.model import TrainConfig, train_gd
from attnmargin.svm import solve_soft_svm

ap = argparse.ArgumentParser()
ap.add_argument("--part", choices=["a", "b"], required=True)
ap.add_argument("--workers", type=int, default=18)
ap.add_argument("--ntest", type=int, default=2000)
ap.add_argument("--out", required=True)
args = ap.parse_args()
A = dict(d=200, T=8, alpha=2.0, rhos=[0.5, 1.0, 2.0, 4.0], ctils=[0.5, 2.0, 8.0], seeds=list(range(3000, 3020)))
B = dict(n=512, T=32, d=8, lr=8.0, steps=1_000_000, rhos=[0.5, 1.0, 2.0, 4.0],
         ctils=[0.5, 2.0, 8.0, 32.0], seeds=list(range(1000, 1020)))


def predict(cell):
    rho, c = cell
    pr = cgmt.soft_program(A["alpha"], rho, A["T"], c, 4000, 1)
    pr2 = cgmt.soft_program(A["alpha"], rho, A["T"], c, 4000, 2)
    collapsed = bool(pr.c**2 + pr.r**2 < 1e-6)
    out = {"c": pr.c, "r": pr.r, "norm": pr.norm, "cos": 0.0 if collapsed else pr.cos,
           "norm_seed2": pr2.norm, "cos_seed2": pr2.cos, "collapse": collapsed}
    out["F_test"] = 1.0 / A["T"] if collapsed else cgmt.selection_pred(rho, pr.cos, A["T"])
    out["acc_beta1"] = cgmt.accuracy_pred(rho, 0.0 if collapsed else pr.norm,
                                          0.0 if collapsed else pr.cos, A["T"], 1.0)
    return f"rho{rho:g}_C{c:g}", out


def run_a(job):
    rho, c, seed = job
    n = int(round(A["alpha"] * A["d"]))
    data = make_planted(PlantedSpec.with_rho(n, A["T"], A["d"], rho), seed)
    test = make_planted(PlantedSpec.with_rho(args.ntest, A["T"], A["d"], rho), 30_000_000 + seed)
    v, _ = head_and_query(A["d"])
    p = solve_soft_svm(data.X, data.q, c)
    if p is None:
        return job, None
    nrm = float(np.linalg.norm(p))
    if nrm < 1e-6:
        p_eff = np.zeros_like(p)
        return job, {"norm": nrm, "cos": 0.0, "F_test": 1.0 / A["T"],
                     "acc_beta1": readout_accuracy(test.X, test.y, v, p_eff, 1.0)}
    return job, {"norm": nrm, "cos": float(p[1] / nrm),
                 "F_test": selection_rate(test.X, p, test.q),
                 "acc_beta1": readout_accuracy(test.X, test.y, v, p, 1.0)}


def run_b(job):
    rho, seed = job
    torch.set_num_threads(1)
    data = make_planted(PlantedSpec.with_rho(B["n"], B["T"], B["d"], rho), seed)
    test = make_planted(PlantedSpec.with_rho(args.ntest, B["T"], B["d"], rho), 31_000_000 + seed)
    v, _ = head_and_query(B["d"])
    pe = train_gd(data.X, data.y, v, TrainConfig(steps=B["steps"], lr=B["lr"])).p

    def stats(p):
        st = attention_stats(test.X, p, test.q, test.y, v)
        return {"norm": float(np.linalg.norm(p)), "M_test": st["M"], "F_test": selection_rate(test.X, p, test.q),
                "acc": readout_accuracy(test.X, test.y, v, p, 1.0)}

    row = {"rho": rho, "seed": seed, "erm": stats(pe), "soft": {}}
    for c in B["ctils"]:
        ps = solve_soft_svm(data.X, data.q, c)
        if ps is None:
            continue
        s = stats(ps)
        s["cos_erm_soft"] = cosine(pe, ps)
        s["norm_ratio_erm_over_soft"] = row["erm"]["norm"] / s["norm"] if s["norm"] > 0 else float("nan")
        row["soft"][f"{c:g}"] = s
    return row


if __name__ == "__main__":
    t0 = time.time()
    if args.part == "a":
        cells = [(r, c) for r in A["rhos"] for c in A["ctils"]]
        with Pool(min(len(cells), args.workers)) as pool:
            preds = dict(pool.map(predict, cells))
        print("predictions done", round(time.time() - t0, 1), flush=True)
        jobs = [(r, c, s) for r, c in cells for s in A["seeds"]]
        with Pool(args.workers) as pool:
            res = pool.map(run_a, jobs, chunksize=1)
        out = {}
        for r, c in cells:
            k = f"rho{r:g}_C{c:g}"
            sel = [row for (jb, row) in res if jb[:2] == (r, c) and row is not None]
            cell = {"pred": preds[k], "n_seeds_ok": len(sel)}
            for m in ("norm", "cos", "F_test", "acc_beta1"):
                vals = np.array([s[m] for s in sel])
                if len(vals):
                    cell[m] = {"median": float(np.median(vals)), "mean": float(vals.mean()), "sd": float(vals.std())}
            out[k] = cell
        metrics = {"cells": out}
        seeds = A["seeds"]
        cfg = dict(A)
    else:
        jobs = [(r, s) for r in B["rhos"] for s in B["seeds"]]
        with Pool(min(len(jobs), args.workers)) as pool:
            rows = pool.map(run_b, jobs, chunksize=1)
        agg = {}
        for r in B["rhos"]:
            rr = [x for x in rows if x["rho"] == r]
            cell = {"erm": {m: float(np.median([x["erm"][m] for x in rr])) for m in ("norm", "M_test", "F_test", "acc")}}
            for c in B["ctils"]:
                ss = [x["soft"][f"{c:g}"] for x in rr if f"{c:g}" in x["soft"]]
                cell[f"soft_C{c:g}"] = {m: float(np.median([s[m] for s in ss]))
                                        for m in ("norm", "M_test", "F_test", "acc", "cos_erm_soft",
                                                  "norm_ratio_erm_over_soft")} if ss else None
            agg[f"rho{r:g}"] = cell
        metrics = {"rows": rows, "summary": agg}
        seeds = B["seeds"]
        cfg = dict(B)
    write_result(args.out, build_manifest({**cfg, "part": args.part}, seeds, time.time() - t0), metrics)
    print("done", round(time.time() - t0, 1), "s")
