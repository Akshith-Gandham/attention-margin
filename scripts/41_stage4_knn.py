import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--emb", default="cache/stage2a/npy")
ap.add_argument("--encoders", nargs="+", default=["E1", "E2", "E0"])
ap.add_argument("--datasets", nargs="+", default=["sst2", "fpb", "tfn"])
ap.add_argument("--k", type=int, default=64)
ap.add_argument("--m", type=int, default=6)
ap.add_argument("--keep", type=int, default=32)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--no_gate", action="store_true")
ap.add_argument("--out", required=True)
args = ap.parse_args()
torch.set_num_threads(2)
LRS, WDS = (1e-3, 3e-3, 1e-2), (0.0, 1e-3)


def load(enc, ds, sp):
    return [np.load(Path(args.emb) / f"{enc}_{ds}_{sp}_{n}.npy", mmap_mode="r") for n in ("X", "M", "y", "pool")]


def moments(enc, ds):
    pool = load(enc, ds, "train")[3]
    t = np.asarray(pool[:: max(1, len(pool) // 200000)]).astype(np.float32)
    return t.mean(0), t.std(0) + 1e-6


def build(enc, ds, sp, k, seed, mu, sd, lo, hi):
    X, M, y, pool = load(enc, ds, sp)
    dist = np.random.default_rng(seed).integers(0, len(pool), size=(len(y), k)) if k else None
    ii = np.arange(lo, min(hi, len(y)))
    x = torch.from_numpy(np.asarray(X[ii])).float()
    m = torch.from_numpy(np.asarray(M[ii]))
    if k:
        dx = torch.from_numpy(np.asarray(pool[np.sort(dist[ii], axis=1)])).float()
        x = torch.cat([x, dx], 1)
        m = torch.cat([m, torch.ones(len(ii), k, dtype=torch.bool)], 1)
    x = (x - torch.from_numpy(mu)) / torch.from_numpy(sd)
    return x * m.unsqueeze(2), m, np.asarray(y[ii], dtype=np.float32)


def affinity(x, m, mm):
    xn = nn.functional.normalize(x, dim=2)
    s = xn @ xn.transpose(1, 2)
    eye = torch.eye(s.shape[1], dtype=torch.bool).unsqueeze(0)
    s = s.masked_fill(eye | ~m.unsqueeze(1), -2.0)
    kk = min(mm, s.shape[1] - 1)
    return s.topk(kk, dim=2).values.mean(2)


def auc_rows(a, m, k):
    T = a.shape[1]
    nat = m.clone()
    nat[:, T - k :] = False
    forn = torch.zeros_like(m)
    forn[:, T - k :] = True
    d = a.unsqueeze(2) - a.unsqueeze(1)
    w = nat.unsqueeze(2) & forn.unsqueeze(1)
    gt = ((d > 0) & w).sum((1, 2)).float() + 0.5 * ((d == 0) & w).sum((1, 2)).float()
    return (gt / w.sum((1, 2)).clamp(min=1)).numpy()


def pooled(enc, ds, sp, k, seed, mu, sd, gate):
    outs, ys, aucs = [], [], []
    n = len(load(enc, ds, sp)[2])
    for lo in range(0, n, 256):
        x, m, y = build(enc, ds, sp, k, seed, mu, sd, lo, lo + 256)
        if k:
            a = affinity(x, m, args.m)
            aucs.append(auc_rows(a, m, k))
        if gate and k:
            keep = torch.zeros_like(m)
            a2 = a.masked_fill(~m, -9.0)
            idx = a2.topk(min(args.keep, a2.shape[1]), dim=1).indices
            keep.scatter_(1, idx, True)
            m = m & keep
        x = x * m.unsqueeze(2)
        outs.append((x.sum(1) / m.sum(1, keepdim=True).clamp(min=1)).numpy())
        ys.append(y)
    return np.concatenate(outs), np.concatenate(ys), (np.concatenate(aucs) if aucs else None)


def fit_m1(Xt, yt, Xv, yv, lr, wd, seed):
    torch.manual_seed(seed)
    net = nn.Linear(Xt.shape[1], 1)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    Xt_, yt_, Xv_ = torch.from_numpy(Xt), torch.from_numpy(yt), torch.from_numpy(Xv)
    g = torch.Generator().manual_seed(seed)
    best, bep = np.inf, 0
    for ep in range(1, 41):
        perm = torch.randperm(len(yt_), generator=g)
        for i in range(0, len(perm), 256):
            b = perm[i : i + 256]
            loss = nn.functional.softplus(-yt_[b] * net(Xt_[b]).squeeze(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            vl = float(np.logaddexp(0.0, -yv * net(Xv_).squeeze(1).numpy()).mean())
        if vl < best:
            best, bep = vl, ep
        elif ep - bep >= 5:
            break
    return best


def tuned(Xt, yt, Xv, yv):
    res = {}
    for lr, wd in itertools.product(LRS, WDS):
        res[(lr, wd)] = float(np.mean([fit_m1(Xt, yt, Xv, yv, lr, wd, s) for s in range(3)]))
    b = min(res.values())
    pick = min((c for c in res if res[c] <= b + 1e-4), key=lambda c: c[0])
    return res[pick], {str(c): v for c, v in res.items()}


t0 = time.time()
rng = np.random.default_rng(0)
out = {}
for enc in args.encoders:
    for ds in args.datasets:
        mu, sd = moments(enc, ds)
        _, _, a = pooled(enc, ds, "dev", args.k, 2, mu, sd, False)
        bs = rng.integers(0, len(a), size=(args.boot, len(a)))
        bm = a[bs].mean(1)
        cell = {"auc_mean": float(a.mean()), "ci_low": float(np.quantile(bm, 0.005)), "ci_high": float(np.quantile(bm, 0.995)), "n": int(len(a))}
        if enc != "E0" and not args.no_gate:
            Xg, yg, _ = pooled(enc, ds, "train", args.k, 1, mu, sd, True)
            Xgv, ygv, _ = pooled(enc, ds, "dev", args.k, 2, mu, sd, True)
            Xu, yu, _ = pooled(enc, ds, "train", args.k, 1, mu, sd, False)
            Xuv, yuv, _ = pooled(enc, ds, "dev", args.k, 2, mu, sd, False)
            X0, y0, _ = pooled(enc, ds, "train", 0, 1, mu, sd, False)
            X0v, y0v, _ = pooled(enc, ds, "dev", 0, 2, mu, sd, False)
            g, _ = tuned(Xg, yg, Xgv, ygv)
            u, _ = tuned(Xu, yu, Xuv, yuv)
            z, _ = tuned(X0, y0, X0v, y0v)
            cell.update({"dev_ll_gated_k64": g, "dev_ll_ungated_k64": u, "dev_ll_ungated_k0": z, "gated_minus_k0": g - z})
        out[f"{enc}|{ds}"] = cell
        print(enc, ds, {k: round(v, 4) if isinstance(v, float) else v for k, v in cell.items()}, flush=True)
write_result(args.out, build_manifest(vars(args), [0], time.time() - t0), {"cells": out})
