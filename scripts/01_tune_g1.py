import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import torch

from attnmargin.data import PlantedSpec, head_and_query, make_planted, score_argmax
from attnmargin.manifest import build_manifest, write_result
from attnmargin.metrics import attention_stats, cosine, margin_ratio
from attnmargin.model import TrainConfig, train_gd
from attnmargin.svm import solve_att_svm

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=32)
ap.add_argument("--T", type=int, default=16)
ap.add_argument("--d", type=int, default=64)
ap.add_argument("--rho", type=float, default=4.0)
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
ap.add_argument("--lrs", type=float, nargs="+", default=[0.1, 0.5, 2.0, 8.0])
ap.add_argument("--steps", type=int, default=100000)
ap.add_argument("--trace_every", type=int, default=100)
ap.add_argument("--out", required=True)
args = ap.parse_args()
SNAPS = tuple(s for s in (10, 100, 1000, 10000, 100000, 1000000) if s <= args.steps)


def run(job):
    seed, lr = job
    torch.set_num_threads(1)
    spec = PlantedSpec.with_rho(args.n, args.T, args.d, args.rho)
    data = make_planted(spec, seed)
    v, z = head_and_query(args.d)
    opt_s = score_argmax(data.X, data.y, v)
    svm_p = solve_att_svm(data.X, z, data.q)
    svm_s = solve_att_svm(data.X, z, opt_s)
    cfg = TrainConfig(steps=args.steps, lr=lr, snapshots=SNAPS, trace_every=args.trace_every)
    res = train_gd(data.X, data.y, v, cfg)
    tr = np.array(res.trace)
    row = {"seed": seed, "lr": lr, "svm_plant_feasible": svm_p.feasible,
           "svm_score_feasible": svm_s.feasible,
           "same_target": bool((opt_s == data.q).all()),
           "loss_monotone": bool(np.all(np.diff(tr) <= 1e-12)), "final_loss": float(tr[-1]),
           "finite": bool(np.isfinite(res.p).all()), "snaps": {}}
    for t, p in res.snapshots.items():
        st = attention_stats(data.X, p, data.q, data.y, v)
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
    jobs = [(s, lr) for lr in args.lrs for s in args.seeds]
    with Pool(min(len(jobs), 10)) as pool:
        rows = pool.map(run, jobs)
    summary = {}
    for lr in args.lrs:
        rs = [r for r in rows if r["lr"] == lr]
        e = {"monotone_all": all(r["loss_monotone"] for r in rs),
             "finite_all": all(r["finite"] for r in rs)}
        for t in SNAPS:
            for k in ("F", "M", "cos_score", "cos_plant", "cos_true", "mr_plant", "norm_p"):
                vals = [r["snaps"][str(t)][k] for r in rs]
                e[f"{k}@{t}"] = float(np.nanmedian(vals))
        summary[str(lr)] = e
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    man = build_manifest(cfg, args.seeds, time.time() - t0)
    write_result(args.out, man, {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))
