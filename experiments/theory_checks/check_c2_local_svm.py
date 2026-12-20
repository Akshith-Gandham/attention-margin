import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import torch

from attnmargin.data import PlantedSpec, head_and_query, make_planted
from attnmargin.manifest import build_manifest, write_result
from attnmargin.metrics import cosine
from attnmargin.model import TrainConfig, train_gd
from attnmargin.svm import constraint_matrix, is_feasible, solve_att_svm

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--T", type=int, default=24)
ap.add_argument("--d", type=int, default=96)
ap.add_argument("--rhos", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0, 2.0])
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1000, 1020)))
ap.add_argument("--lr", type=float, default=2.0)
ap.add_argument("--steps", type=int, default=1_000_000)
ap.add_argument("--stored", default="results/test_over_b4_rho{rho:g}.json")
ap.add_argument("--workers", type=int, default=18)
ap.add_argument("--out", required=True)
args = ap.parse_args()
GRID = [m * 10**e for e in range(0, 7) for m in (1, 2, 5)]
SNAPS = tuple(s for s in GRID if s <= args.steps)


def run(job):
    rho, seed = job
    torch.set_num_threads(1)
    data = make_planted(PlantedSpec.with_rho(args.n, args.T, args.d, rho), seed)
    v, z = head_and_query(args.d)
    res = train_gd(data.X, data.y, v, TrainConfig(steps=args.steps, lr=args.lr, snapshots=SNAPS))
    pf = res.snapshots[args.steps]
    opt = np.argmax(data.X @ pf, axis=1).astype(np.int64)
    feas = is_feasible(constraint_matrix(data.X, opt))
    row = {"rho": rho, "seed": seed, "local_feasible": bool(feas),
           "opt_equals_planted": float((opt == data.q).mean()), "norm_final": float(np.linalg.norm(pf))}
    mm = solve_att_svm(data.X, z, opt) if feas else None
    row["mm_ok"] = bool(mm is not None and mm.feasible)
    if mm is not None and mm.feasible and mm.p is not None:
        row["cos_final"] = cosine(pf, mm.p)
        row["norm_mm"] = mm.norm_p
        row["traj"] = {str(t): {"cos": cosine(p, mm.p), "norm": float(np.linalg.norm(p))}
                       for t, p in res.snapshots.items()}
    return row


def fit_rate(traj):
    ts = np.array([int(t) for t in traj if int(t) >= 1000], dtype=float)
    ts.sort()
    y = np.array([1.0 - traj[str(int(t))]["cos"] for t in ts])
    out = {}
    for name, x in (("inv_log", 1.0 / np.log(ts)), ("inv_sqrt", ts**-0.5)):
        a = float((x * y).sum() / (x * x).sum())
        sse = float(((y - a * x) ** 2).sum())
        sst = float(((y - y.mean()) ** 2).sum())
        out[name] = {"a": a, "r2": 1.0 - sse / sst if sst > 0 else float("nan"), "sse": sse}
    return out


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(r, s) for r in args.rhos for s in args.seeds]
    with Pool(min(len(jobs), args.workers)) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    summary = {}
    for r in args.rhos:
        rr = [x for x in rows if x["rho"] == r]
        ok = [x for x in rr if "cos_final" in x]
        stored = json.load(open(args.stored.format(rho=r)))["metrics"]["rows"]
        summary[f"{r:g}"] = {
            "n_local_feasible": int(sum(x["local_feasible"] for x in rr)),
            "n": len(rr),
            "median_cos_final": float(np.median([x["cos_final"] for x in ok])) if ok else None,
            "median_opt_equals_planted": float(np.median([x["opt_equals_planted"] for x in rr])),
            "median_norm_final": float(np.median([x["norm_final"] for x in rr])),
            "rate_fits": [fit_rate(x["traj"]) for x in ok],
            "median_r2_inv_log": float(np.median([fit_rate(x["traj"])["inv_log"]["r2"] for x in ok])) if ok else None,
            "median_r2_inv_sqrt": float(np.median([fit_rate(x["traj"])["inv_sqrt"]["r2"] for x in ok])) if ok else None,
            "replay_max_abs_dnorm": float(max(abs(x["norm_final"] - next(
                s["snaps"][str(args.steps)]["norm_p"] for s in stored if s["seed"] == x["seed"])) for x in rr)),
        }
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    write_result(args.out, build_manifest(cfg, args.seeds, time.time() - t0), {"rows": rows, "summary": summary})
    print("done", round(time.time() - t0, 1), "s")
    for k, v in summary.items():
        print(k, {a: b for a, b in v.items() if a != "rate_fits"})
