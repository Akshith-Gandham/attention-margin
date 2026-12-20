import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import math
import time
from multiprocessing import Pool

import numpy as np
import torch

from attnmargin.data import PlantedSpec, head_and_query, make_planted
from attnmargin.manifest import build_manifest, write_result
from attnmargin.model import TrainConfig, attention_probs, train_gd
from attnmargin.svm import solve_att_svm

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--T", type=int, default=24)
ap.add_argument("--d", type=int, default=96)
ap.add_argument("--rhos", type=float, nargs="+", default=[1.0, 2.0, 4.0])
ap.add_argument("--a-key", type=float, default=None)
ap.add_argument("--a-value", type=float, default=None)
ap.add_argument("--seeds", type=int, nargs="+", default=[])
ap.add_argument("--lr", type=float, default=2.0)
ap.add_argument("--steps", type=int, default=100000)
ap.add_argument("--early", type=int, default=5)
ap.add_argument("--late", type=int, default=1000)
ap.add_argument("--ntest", type=int, default=10000)
ap.add_argument("--nval", type=int, default=4000)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--out", default="")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()

GRID = [m * 10 ** e for e in range(0, 7) for m in (1, 2, 5)]
SNAPS = tuple(sorted(set([s for s in GRID if s <= args.steps] + [args.early, args.late])))
BETAS = [2.0 ** k for k in range(-8, 3)]
RIDGES = [1e-3, 1e-2, 1e-1, 1.0]
RIDGE_STEPS = 5000


def evaluate(X, y, v, P):
    vals = X @ v
    out_acc, out_loss, out_m = [], [], []
    for i in range(0, len(P), 16):
        lg = X @ P[i:i + 16].T
        lg = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        s = e / e.sum(axis=1, keepdims=True)
        f = (s * vals[:, :, None]).sum(axis=1)
        z = -y[:, None] * f
        out_acc.append((np.sign(f) == y[:, None]).mean(axis=0))
        out_loss.append(np.logaddexp(0.0, z).mean(axis=0))
        out_m.append(s.max(axis=1).mean(axis=0))
    return np.concatenate(out_acc), np.concatenate(out_loss), np.concatenate(out_m)


def unit(p):
    n = np.linalg.norm(p)
    return p / n if n > 0 else p


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def fixed_norm_gd(X, y, v, p0, radius, steps, lr):
    Xt, yt, vt = (torch.from_numpy(a) for a in (X, y, v))
    p = torch.from_numpy(p0.copy()).requires_grad_(True)
    for _ in range(steps):
        s = torch.softmax(Xt @ p, dim=1)
        f = (s * (Xt @ vt)).sum(dim=1)
        loss = torch.nn.functional.softplus(-yt * f).mean()
        (g,) = torch.autograd.grad(loss, p)
        with torch.no_grad():
            p -= lr * g
            p *= radius / p.norm()
    return p.detach().numpy().copy()


def run(job):
    rho, seed = job
    torch.set_num_threads(1)
    ak = rho if args.a_key is None else args.a_key
    av = rho if args.a_value is None else args.a_value
    spec = PlantedSpec(n=args.n, T=args.T, d=args.d, a_value=av, a_key=ak)
    data = make_planted(spec, seed)
    te = make_planted(PlantedSpec(args.ntest, args.T, args.d, av, ak), 10_000_000 + seed)
    va = make_planted(PlantedSpec(args.nval, args.T, args.d, av, ak), 20_000_000 + seed)
    v, z = head_and_query(args.d)
    res = train_gd(data.X, data.y, v, TrainConfig(steps=args.steps, lr=args.lr, snapshots=SNAPS))
    pe, pl = res.snapshots[args.early], res.snapshots[args.late]
    ne, nl = float(np.linalg.norm(pe)), float(np.linalg.norm(pl))
    svm = solve_att_svm(data.X, z, data.q)
    arms: dict[str, np.ndarray] = {
        "ed_em": pe, "ed_lm": unit(pe) * nl, "ld_em": unit(pl) * ne, "ld_lm": pl,
        "uniform": np.zeros(args.d),
        "orc_em": z * ne, "orc_lm": z * nl,
    }
    if svm.feasible and svm.p is not None:
        arms["svm_em"] = unit(svm.p) * ne
        arms["svm_lm"] = unit(svm.p) * nl
    for s in SNAPS:
        arms[f"gd_{s}"] = res.snapshots[s]
    for b in BETAS:
        arms[f"temp_{b}"] = res.snapshots[args.late] * b
    for k in (1e-3, 1e-2, 1e-1, 1.0):
        pr = train_gd(data.X, data.y, v, TrainConfig(steps=RIDGE_STEPS, lr=args.lr, ridge=k)).p
        arms[f"ridge_{k}"] = pr
    arms["fixednorm"] = fixed_norm_gd(data.X, data.y, v, pe, ne, args.late - args.early, args.lr)
    names = list(arms)
    P = np.stack([arms[k] for k in names])
    ta, tl, tm = evaluate(te.X, te.y, v, P)
    va_a, va_l, _ = evaluate(va.X, va.y, v, P)
    tra, trl, _ = evaluate(data.X, data.y, v, P)
    idx = {k: i for i, k in enumerate(names)}

    def pick(prefix, crit):
        c = [k for k in names if k.startswith(prefix)]
        sc = [va_l[idx[k]] if crit == "loss" else -va_a[idx[k]] for k in c]
        return c[int(np.argmin(sc))]

    sel = {"stop_loss": pick("gd_", "loss"), "stop_acc": pick("gd_", "acc"),
           "temp_loss": pick("temp_", "loss"), "temp_acc": pick("temp_", "acc"),
           "ridge_loss": pick("ridge_", "loss"), "ridge_acc": pick("ridge_", "acc")}
    row = {"rho": rho, "seed": seed, "svm_feasible": bool(svm.feasible), "norm_early": ne,
           "norm_late": nl, "sel": sel, "arms": {}}
    for k in names:
        i = idx[k]
        p = arms[k]
        row["arms"][k] = {"test_acc": float(ta[i]), "test_loss": float(tl[i]),
                          "test_top": float(tm[i]), "val_acc": float(va_a[i]),
                          "val_loss": float(va_l[i]), "train_acc": float(tra[i]),
                          "train_loss": float(trl[i]), "norm": float(np.linalg.norm(p)),
                          "cos_key": cos(p, z)}
    pf = attention_probs(te.X[:2000], pl)
    row["late_F_test"] = float((pf.argmax(axis=1) == te.q[:2000]).mean())
    return row


def selftest():
    spec = PlantedSpec(48, 24, 96, 2.0, 2.0)
    d = make_planted(spec, 7)
    v, _ = head_and_query(96)
    r = train_gd(d.X, d.y, v, TrainConfig(steps=5, lr=2.0, snapshots=(5,)))
    p = np.zeros(96)
    for _ in range(5):
        s = attention_probs(d.X, p)
        vals = d.X @ v
        f = (s * vals).sum(axis=1)
        w = -d.y / (1 + np.exp(d.y * f)) / len(d.y)
        c = s * (vals - f[:, None])
        g = np.einsum("it,itd->d", w[:, None] * c, d.X)
        p = p - 2.0 * g
    print("gd step-5 max abs diff", float(np.abs(p - r.snapshots[5]).max()))
    te = make_planted(PlantedSpec(500, 24, 96, 2.0, 2.0), 8)
    a, l, _ = evaluate(te.X, te.y, v, np.stack([p, np.zeros(96)]))
    s0 = attention_probs(te.X, p)
    f0 = (s0 * (te.X @ v)).sum(axis=1)
    print("eval diff", float(abs(l[0] - np.logaddexp(0, -te.y * f0).mean())),
          float(abs(a[0] - (np.sign(f0) == te.y).mean())))
    print("uniform acc", float(a[1]))


if __name__ == "__main__":
    if args.selftest:
        selftest()
        raise SystemExit(0)
    t0 = time.time()
    jobs = [(r, s) for r in args.rhos for s in args.seeds]
    with Pool(min(len(jobs), args.workers)) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "selftest")}
    write_result(args.out, build_manifest(cfg, args.seeds, time.time() - t0),
                 {"rows": rows, "bayes": {str(r): 0.5 * (1 + math.erf(r / math.sqrt(2))) for r in args.rhos}})
    print("done", len(rows), round(time.time() - t0, 1))
