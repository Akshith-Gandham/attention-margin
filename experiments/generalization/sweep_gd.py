import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import math
import time
from multiprocessing import Pool

import numpy as np
import torch

from attnmargin.data import PlantedSpec, head_and_query, make_planted, score_argmax
from attnmargin.manifest import build_manifest, write_result
from attnmargin.metrics import attention_stats, cosine, margin_ratio
from attnmargin.model import TrainConfig, attention_probs, train_gd
from attnmargin.svm import solve_att_svm

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--T", type=int, required=True)
ap.add_argument("--d", type=int, required=True)
ap.add_argument("--rhos", type=float, nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--steps", type=int, required=True)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--device", default="cpu")
ap.add_argument("--dtype", default="float64")
ap.add_argument("--ntest", type=int, default=2000)
ap.add_argument("--out", required=True)
args = ap.parse_args()
GRID = [m * 10 ** e for e in range(0, 7) for m in (1, 2, 5)]
SNAPS = tuple(s for s in GRID if s <= args.steps)
DT = {"float64": torch.float64, "float32": torch.float32}[args.dtype]


def bayes(rho):
    return 0.5 * (1 + math.erf(rho / math.sqrt(2)))


def acc(X, p, y, v):
    s = attention_probs(X, p)
    return float((np.sign((s * (X @ v)).sum(axis=1)) == y).mean())


def run(job):
    rho, seed = job
    torch.set_num_threads(1)
    spec = PlantedSpec.with_rho(args.n, args.T, args.d, rho)
    data = make_planted(spec, seed)
    test = make_planted(PlantedSpec.with_rho(args.ntest, args.T, args.d, rho), 10_000_000 + seed)
    v, z = head_and_query(args.d)
    opt_s = score_argmax(data.X, data.y, v)
    svm_p = solve_att_svm(data.X, z, data.q)
    svm_s = solve_att_svm(data.X, z, opt_s)
    cfg = TrainConfig(steps=args.steps, lr=args.lr, snapshots=SNAPS, trace_every=1)
    res = train_gd(data.X, data.y, v, cfg, device=args.device, dtype=DT)
    tr = np.array(res.trace)
    row = {"rho": rho, "seed": seed, "svm_plant_feasible": svm_p.feasible,
           "svm_score_feasible": svm_s.feasible,
           "svm_plant_norm": svm_p.norm_p, "svm_score_norm": svm_s.norm_p,
           "same_target": bool((opt_s == data.q).all()),
           "frac_same_target": float((opt_s == data.q).mean()),
           "loss_monotone": bool(np.all(np.diff(tr) <= 1e-12)),
           "max_loss_increase": float(max(0.0, np.max(np.diff(tr)))) if len(tr) > 1 else 0.0,
           "final_loss": float(tr[-1]), "finite": bool(np.isfinite(res.p).all()),
           "bayes_acc": bayes(rho), "snaps": {}}
    for t, p in res.snapshots.items():
        st = attention_stats(data.X, p, data.q, data.y, v)
        te = attention_stats(test.X, p, test.q, test.y, v)
        st.update({"F_test": te["F"], "M_test": te["M"], "H_test": te["H"],
                   "F_score_test": te["F_score"],
                   "acc_train": acc(data.X, p, data.y, v), "acc_test": acc(test.X, p, test.y, v),
                   "loss": res.losses[t]})
        st["cos_plant"] = cosine(p, svm_p.p) if svm_p.p is not None else float("nan")
        st["cos_score"] = cosine(p, svm_s.p) if svm_s.p is not None else float("nan")
        st["cos_true"] = cosine(p, z)
        st["norm_p"] = float(np.linalg.norm(p))
        st["mr_plant"] = (margin_ratio(data.X, data.q, p, svm_p.norm_p)
                          if svm_p.norm_p else float("nan"))
        row["snaps"][str(t)] = st
    return row


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(r, s) for r in args.rhos for s in args.seeds]
    with Pool(min(len(jobs), args.workers)) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    man = build_manifest(cfg, args.seeds, time.time() - t0, device=args.device)
    man["dtype"] = args.dtype
    write_result(args.out, man, {"rows": rows})
    print("done", len(rows), "runs", round(time.time() - t0, 1), "s")
