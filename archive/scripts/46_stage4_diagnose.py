import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import copy
import itertools
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

from _progress import imap_log
from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--emb", default="cache/stage2a/npy")
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--only", default="")
ap.add_argument("--out", required=True)
args = ap.parse_args()
LRS, WDS = (1e-3, 3e-3, 1e-2), (0.0, 1e-3)
BS, CAP, PAT = 256, 40, 5
GP = 20000


def load(enc, ds, sp):
    return [np.load(Path(args.emb) / f"{enc}_{ds}_{sp}_{n}.npy", mmap_mode="r") for n in ("X", "M", "y", "pool")]


def moments(enc, ds):
    pool = load(enc, ds, "train")[3]
    t = np.asarray(pool[:: max(1, len(pool) // 200000)]).astype(np.float32)
    return t.mean(0), t.std(0) + 1e-6


def gauss_pool(enc, ds, mu, sd):
    pool = load(enc, ds, "train")[3]
    t = (np.asarray(pool[:: max(1, len(pool) // 60000)]).astype(np.float32) - mu) / sd
    ev, U = np.linalg.eigh(np.cov(t.T))
    L = (U * np.sqrt(np.maximum(ev, 1e-6))).astype(np.float32)
    g = np.random.default_rng(7).standard_normal((GP, t.shape[1])).astype(np.float32) @ L.T
    return g


class Split:
    def __init__(self, enc, ds, sp, k, kind, mu, sd, gpool, seed, nsub=0):
        self.X, self.M, y, self.pool = load(enc, ds, sp)
        n = len(y)
        self.sel = np.sort(np.random.default_rng(99).choice(n, nsub, replace=False)) if nsub and nsub < n else np.arange(n)
        self.y = np.asarray(y, dtype=np.float32)[self.sel]
        self.k, self.kind = k, kind
        self.mu, self.sd = torch.from_numpy(mu), torch.from_numpy(sd)
        self.gpool = gpool
        npool = GP if kind == "gcov" else len(self.pool)
        self.dist = np.random.default_rng(seed).integers(0, npool, size=(len(self.y), k)) if k else None

    def batch(self, idx):
        ii = np.sort(np.asarray(idx))
        src = self.sel[ii]
        X = torch.from_numpy(np.asarray(self.X[src])).float()
        M = torch.from_numpy(np.asarray(self.M[src]))
        X = ((X - self.mu) / self.sd) * M.unsqueeze(2)
        if self.k:
            di = np.sort(self.dist[ii], axis=1)
            Dx = torch.from_numpy(self.gpool[di]) if self.kind == "gcov" else (torch.from_numpy(np.asarray(self.pool[di])).float() - self.mu) / self.sd
            X = torch.cat([X, Dx], 1)
            M = torch.cat([M, torch.ones(len(ii), self.k, dtype=torch.bool)], 1)
        return X, M, ii


class Net(nn.Module):
    def __init__(self, arm, d):
        super().__init__()
        self.arm = arm
        self.w = nn.Linear(d, 1)
        if arm == "M2":
            self.p = nn.Parameter(torch.zeros(d))

    def forward(self, X, M):
        if self.arm == "M2":
            a = torch.softmax((X @ self.p).masked_fill(~M, -1e9), dim=1)
            return self.w((a.unsqueeze(2) * X).sum(1)).squeeze(1)
        return self.w(X.sum(1) / M.sum(1, keepdim=True).clamp(min=1)).squeeze(1)


def predict(net, sp):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(sp.y), 512):
            X, M, _ = sp.batch(np.arange(i, min(i + 512, len(sp.y))))
            out.append(net(X, M).numpy().astype(np.float64))
    return np.concatenate(out)


def fit(arm, lr, wd, tr, va, seed):
    torch.manual_seed(seed)
    net = Net(arm, tr.mu.shape[0])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    yt = torch.from_numpy(tr.y)
    g = torch.Generator().manual_seed(seed)
    best, bep, bstate = np.inf, 0, None
    for ep in range(1, CAP + 1):
        net.train()
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), BS):
            X, M, b = tr.batch(perm[i : i + BS].numpy())
            loss = nn.functional.softplus(-yt[b] * net(X, M)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        vl = float(np.logaddexp(0.0, -va.y * predict(net, va)).mean())
        if vl < best:
            best, bep, bstate = vl, ep, copy.deepcopy(net.state_dict())
        elif ep - bep >= PAT:
            break
    net.load_state_dict(bstate)
    return net, best


def run_arm(arm, tr, va):
    res = {}
    for lr, wd in itertools.product(LRS, WDS):
        nets = [fit(arm, lr, wd, tr, va, s) for s in range(3)]
        ll = np.mean([np.logaddexp(0.0, -va.y * predict(n, va)) for n, _ in nets], axis=0)
        res[(lr, wd)] = (float(np.mean([b for _, b in nets])), ll)
    b = min(v[0] for v in res.values())
    pick = min((c for c in res if res[c][0] <= b + 1e-4), key=lambda c: c[0])
    return pick, res[pick][0], res[pick][1]


def foreign_frac(enc, ds, k, kind, mu, sd, gpool):
    tr = Split(enc, ds, "train", k, kind, mu, sd, gpool, 1)
    n = len(tr.y)
    ws = []
    Xm = []
    for lo in range(0, n, 512):
        X, M, _ = tr.batch(np.arange(lo, min(lo + 512, n)))
        nat = X[:, : X.shape[1] - k] if k else X
        mn = M[:, : M.shape[1] - k] if k else M
        Xm.append(((nat * mn.unsqueeze(2)).sum(1) / mn.sum(1, keepdim=True).clamp(min=1)).numpy())
    Xm = np.concatenate(Xm)
    d = Xm.shape[1]
    w = np.linalg.solve(Xm.T @ Xm + np.eye(d), Xm.T @ tr.y.astype(np.float64))
    w = torch.from_numpy((w / np.linalg.norm(w)).astype(np.float32))
    cnt = 0
    for lo in range(0, n, 512):
        X, M, ii = tr.batch(np.arange(lo, min(lo + 512, n)))
        s = (X @ w) * torch.from_numpy(tr.y[ii]).unsqueeze(1)
        s = s.masked_fill(~M, -1e9)
        cnt += int((s.argmax(1) >= (X.shape[1] - k)).sum())
    return cnt / n


def job(j):
    torch.set_num_threads(2)
    tag, enc, ds, k, kind, nsub = j
    mu, sd = moments(enc, ds)
    gp = gauss_pool(enc, ds, mu, sd) if kind == "gcov" else None
    tr = Split(enc, ds, "train", k, kind, mu, sd, gp, 1, nsub)
    va = Split(enc, ds, "dev", k, kind, mu, sd, gp, 2)
    p1, l1, v1 = run_arm("M1", tr, va)
    p2, l2, v2 = run_arm("M2", tr, va)
    gap = v1 - v2
    rng = np.random.default_rng(0)
    bm = gap[rng.integers(0, len(gap), size=(args.boot, len(gap)))].mean(1)
    out = {"ll_M1": l1, "ll_M2": l2, "cfg_M1": list(p1), "cfg_M2": list(p2), "gap": float(gap.mean()),
           "ci_low": float(np.quantile(bm, 0.005)), "ci_high": float(np.quantile(bm, 0.995)), "ntrain": int(len(tr.y)), "ndev": int(len(va.y))}
    if tag == "D1" and k:
        out["foreign_frac"] = foreign_frac(enc, ds, k, kind, mu, sd, gp)
    return j, out


if __name__ == "__main__":
    t0 = time.time()
    jobs = []
    cells = [(e, d) for e in ("E1", "E2") for d in ("sst2", "fpb", "tfn")]
    for e, d in cells:
        for k, kind in ((0, "pool"), (64, "pool"), (64, "gcov")):
            jobs.append(("D1", e, d, k, kind, 2692 if d == "sst2" else 0))
    for e in ("E1", "E2"):
        jobs.append(("D2", e, "sst2", 64, "pool", 1180))
    for e in ("E1", "E2"):
        for d in ("fpb", "tfn"):
            for k in (4, 16, 128):
                jobs.append(("D3", e, d, k, "pool", 0))
    if args.only:
        jobs = [j for j in jobs if j[0] in args.only.split(",")]
    jobs.sort(key=lambda j: -(j[2] == "sst2"))
    with Pool(args.workers) as pool:
        res = imap_log(pool, job, jobs, "diagnose")
    out = {}
    for j, r in res:
        key = "|".join(str(x) for x in j)
        out[key] = {a: b for a, b in r.items() if not a.startswith("ll_")}
        print(key, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in out[key].items() if a in ("gap", "ci_low", "ci_high", "foreign_frac")}, flush=True)
    write_result(args.out, build_manifest({"jobs": [list(j) for j in jobs], "boot": args.boot}, [0], time.time() - t0), {"cells": out})
