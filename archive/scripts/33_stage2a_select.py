import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import math
import time
from multiprocessing import Pool

from _progress import imap_log
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--emb", default="cache/stage2a/emb")
ap.add_argument("--encoders", nargs="+", default=["E1", "E2", "E0"])
ap.add_argument("--datasets", nargs="+", default=["sst2", "fpb", "tfn"])
ap.add_argument("--nbs", type=int, nargs="+", default=[16, 32, 64, 128, 256])
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--chunk", type=int, default=5)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()
CONDS = ["real", "perm", "g_iso", "g_cov"]
_C = {}
SOLVER_THREADS = 1
SOLVER_METHOD = "highs-ds"


def feasible(A):
    m, d = A.shape
    r = linprog(np.zeros(d), A_ub=-A, b_ub=-np.ones(m), bounds=[(None, None)] * d,
                method=SOLVER_METHOD, options={"threads": SOLVER_THREADS})
    return 1 if r.status == 0 else (0 if r.status == 2 else -1)


def prep(enc, ds):
    if (enc, ds) in _C:
        return _C[(enc, ds)]
    tr = np.load(Path(args.emb) / f"{enc}_{ds}_train.npz")
    te = np.load(Path(args.emb) / f"{enc}_{ds}_test.npz")
    Xtr, Mtr, ytr = tr["X"].astype(np.float32), tr["M"], tr["y"].astype(np.float64)
    tok = Xtr[Mtr]
    mu, sd = tok.mean(0), tok.std(0) + 1e-6
    Ztr = (Xtr - mu) / sd
    mean = (Ztr * Mtr[..., None]).sum(1) / Mtr.sum(1, keepdims=True)
    d = mean.shape[1]
    w = np.linalg.solve(mean.T @ mean + 1.0 * np.eye(d), mean.T @ ytr)
    w = (w / np.linalg.norm(w)).astype(np.float32)
    Xte = ((te["X"].astype(np.float32) - mu) / sd)
    Mte, yte = te["M"], te["y"].astype(np.float64)
    ztok = ((tok - mu) / sd)
    sub = ztok[np.random.default_rng(0).choice(len(ztok), min(60000, len(ztok)), replace=False)]
    cov = np.cov(sub.T)
    ev, U = np.linalg.eigh(cov)
    L = (U * np.sqrt(np.maximum(ev, 1e-6))).astype(np.float32)
    out = {"w": w, "X": Xte, "M": Mte, "y": yte, "L": L, "d": d}
    _C[(enc, ds)] = out
    return out


def rows_from(tokens_list, y, w):
    rows = []
    for tk, yy in zip(tokens_list, y):
        s = yy * (tk @ w)
        o = int(np.argmax(s))
        diff = tk[o][None, :] - np.delete(tk, o, axis=0)
        rows.append(diff)
    return np.concatenate(rows).astype(np.float64)


def job(j):
    enc, ds, cond, nb, seed = j
    P = prep(enc, ds)
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(args.chunk):
        ii = rng.choice(len(P["y"]), nb, replace=False)
        lens = P["M"][ii].sum(1)
        y = P["y"][ii]
        if cond == "real":
            toks = [P["X"][i][P["M"][i]] for i in ii]
        elif cond == "perm":
            toks = [P["X"][i][P["M"][i]] for i in ii]
            y = rng.permutation(P["y"])[:nb]
        elif cond == "g_iso":
            toks = [rng.standard_normal((int(n), P["d"])).astype(np.float32) for n in lens]
        else:
            toks = [(rng.standard_normal((int(n), P["d"])).astype(np.float32) @ P["L"].T) for n in lens]
        if cond in ("g_iso", "g_cov"):
            y = rng.choice([-1.0, 1.0], nb)
        res.append(feasible(rows_from(toks, y, P["w"])))
    return j[:4], res


def wilson(c, n, z=2.576):
    p = c / n
    den = 1 + z * z / n
    ce = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return ce - hw, ce + hw


if __name__ == "__main__":
    t0 = time.time()
    jobs = []
    for enc in args.encoders:
        for ds in args.datasets:
            for nb in args.nbs + ([384] if enc == "E2" else []):
                for cond in CONDS:
                    if cond in ("g_iso", "g_cov") and enc == "E0":
                        continue
                    for c in range(args.batches // args.chunk):
                        jobs.append((enc, ds, cond, nb, 10_000 * (CONDS.index(cond) + 1) + 100 * nb + c + args.seed))
    with Pool(args.workers) as pool:
        res = imap_log(pool, job, jobs, "select")
    agg = {}
    for key, r in res:
        agg.setdefault(key, []).extend(r)
    out = {}
    for (enc, ds, cond, nb), r in agg.items():
        ok = [x for x in r if x >= 0]
        c = sum(ok)
        lo, hi = wilson(c, len(ok))
        out.setdefault(f"{enc}|{ds}", {}).setdefault(str(nb), {})[cond] = {"frac": c / len(ok), "wilson99_low": lo, "wilson99_high": hi, "n": len(ok), "lp_errors": len(r) - len(ok)}
    for k in out:
        for nb in out[k]:
            print(k, nb, {c: round(v["frac"], 2) for c, v in out[k][nb].items()}, flush=True)
    cfg = {"encoders": args.encoders, "datasets": args.datasets, "nbs": args.nbs,
           "batches": args.batches, "chunk": args.chunk, "workers": args.workers,
           "solver_threads": SOLVER_THREADS, "solver_method": SOLVER_METHOD}
    write_result(args.out, build_manifest(cfg, [args.seed], time.time() - t0), out)
    print("done", round(time.time() - t0, 1), "s")
