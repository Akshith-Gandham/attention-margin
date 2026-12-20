import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import time
from multiprocessing import Pool

import numpy as np
import torch

from attnmargin.concentration import exact_curves, limit_curves
from attnmargin.data import PlantedSpec, head_and_query, make_planted
from attnmargin.manifest import build_manifest, write_result
from attnmargin.model import TrainConfig, train_gd

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--T", type=int, default=24)
ap.add_argument("--d", type=int, default=96)
ap.add_argument("--rhos", type=float, nargs="+", default=[2.0])
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--lr", type=float, default=2.0)
ap.add_argument("--early", type=int, default=5)
ap.add_argument("--late", type=int, default=1000)
ap.add_argument("--b0", type=float, default=0.94)
ap.add_argument("--ntest", type=int, default=10000)
ap.add_argument("--nval", type=int, default=4000)
ap.add_argument("--n-mc", type=int, default=100000)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--out", required=True)
args = ap.parse_args()
KS = list(range(-16, 5))
MULT = [2.0 ** (k / 2) for k in KS]


def evaluate(X, y, v, P):
    vals = X @ v
    acc, loss = [], []
    for i in range(0, len(P), 8):
        lg = X @ P[i:i + 8].T
        lg = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        s = e / e.sum(axis=1, keepdims=True)
        f = (s * vals[:, :, None]).sum(axis=1)
        acc.append((np.sign(f) == y[:, None]).mean(axis=0))
        loss.append(np.logaddexp(0.0, -y[:, None] * f).mean(axis=0))
    return np.concatenate(acc), np.concatenate(loss)


def run(job):
    rho, seed = job
    torch.set_num_threads(1)
    spec = PlantedSpec(args.n, args.T, args.d, rho, rho)
    data = make_planted(spec, seed)
    te = make_planted(PlantedSpec(args.ntest, args.T, args.d, rho, rho), 10_000_000 + seed)
    va = make_planted(PlantedSpec(args.nval, args.T, args.d, rho, rho), 20_000_000 + seed)
    v, z = head_and_query(args.d)
    snaps = tuple(sorted({args.early, args.late}))
    res = train_gd(data.X, data.y, v, TrainConfig(steps=args.late, lr=args.lr, snapshots=snaps))
    row = {"rho": rho, "seed": seed, "ckpt": {}}
    for name, step in (("late", args.late), ("early", args.early)):
        p = res.snapshots[step]
        nrm = float(np.linalg.norm(p))
        pk, pv = float(p[1]), float(p[0])
        betas = np.array(MULT)
        P = np.stack([m * p for m in betas] + [np.zeros_like(p), p / nrm * args.b0])
        ta, tl = evaluate(te.X, te.y, v, P)
        va_a, va_l = evaluate(va.X, va.y, v, P)
        ex_a, ex_l = exact_curves(betas, nrm, pk, pv, rho, rho, args.T, args.n_mc, seed=seed)
        li_a, li_l = limit_curves(betas * nrm, rho * pk / nrm, args.T, rho, args.n_mc, seed=seed)
        g = len(betas)
        i1 = KS.index(0)
        i_ex = int(np.argmax(ex_a))
        i_li = int(np.argmax(li_a))
        i_val = int(np.argmax(va_a[:g]))
        row["ckpt"][name] = {
            "norm": nrm, "p_key": pk, "p_val": pv, "cos_key": pk / nrm,
            "test_acc": ta[:g].tolist(), "test_loss": tl[:g].tolist(),
            "ex_acc": ex_a.tolist(), "ex_loss": ex_l.tolist(), "li_acc": li_a.tolist(), "li_loss": li_l.tolist(),
            "mae_acc_exact": float(np.abs(ex_a - ta[:g]).mean()), "mae_acc_limit": float(np.abs(li_a - ta[:g]).mean()),
            "mae_loss_exact": float(np.abs(ex_l - tl[:g]).mean()), "mae_loss_limit": float(np.abs(li_l - tl[:g]).mean()),
            "acc_late_beta1": float(ta[i1]), "loss_beta1": float(tl[i1]),
            "acc_uniform": float(ta[g]), "loss_uniform": float(tl[g]),
            "acc_rule": float(ta[g + 1]), "loss_rule": float(tl[g + 1]),
            "acc_pred_exact": float(ta[i_ex]), "acc_pred_limit": float(ta[i_li]), "acc_val_beta": float(ta[i_val]),
            "acc_test_best": float(ta[:g].max()), "k_pred_exact": KS[i_ex], "k_pred_limit": KS[i_li],
            "k_test_best": KS[int(np.argmax(ta[:g]))], "k_val": KS[i_val],
        }
    return row


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(r, s) for r in args.rhos for s in args.seeds]
    with Pool(min(len(jobs), args.workers)) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    write_result(args.out, build_manifest(cfg, args.seeds, time.time() - t0), {"rows": rows, "ks": KS})
    print("done", len(rows), round(time.time() - t0, 1))
