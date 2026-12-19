import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import itertools
import json
import time
from multiprocessing import Pool

from _progress import imap_log
from pathlib import Path

import numpy as np
import torch
from torch import nn

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["dev", "test"], required=True)
ap.add_argument("--emb", default="cache/stage2a/npy")
ap.add_argument("--chosen", default="")
ap.add_argument("--encoders", nargs="+", default=["E1", "E2"])
ap.add_argument("--datasets", nargs="+", default=["sst2", "fpb", "tfn"])
ap.add_argument("--qs", type=float, nargs="+", default=[0.0, 0.2, 0.4])
ap.add_argument("--ks", type=int, nargs="+", default=[0, 64])
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--control_seeds", type=int, default=5)
ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--loss_out", default="")
ARMS = ["M1", "M2", "M3", "M4"]
LRS, WDS, CAPS = (1e-3, 3e-3, 1e-2), (0.0, 1e-3), (5, 15, 40)
BS = 256
T0 = 32
_C = {}


def load(enc, ds, sp, emb=None):
    base = Path(emb if emb is not None else args.emb) / f"{enc}_{ds}_{sp}"
    return [np.load(f"{base}_{n}.npy", mmap_mode="r") for n in ("X", "M", "y", "pool")]


def flip(y, q, seed):
    if q == 0:
        return y
    r = np.random.default_rng(seed).random(len(y)) < q
    return np.where(r, -y, y).astype(np.float32)


class Split:
    def __init__(self, enc, ds, sp, k, mu, sd, seed, emb=None):
        self.X, self.M, y, self.pool = load(enc, ds, sp, emb)
        self.y = np.asarray(y, dtype=np.float32)
        self.k = k
        self.mu = torch.from_numpy(mu)
        self.sd = torch.from_numpy(sd)
        rng = np.random.default_rng(seed)
        self.dist = rng.integers(0, len(self.pool), size=(len(self.y), k)) if k else None

    def batch(self, idx):
        ii = np.sort(np.asarray(idx))
        X = torch.from_numpy(np.asarray(self.X[ii])).float()
        M = torch.from_numpy(np.asarray(self.M[ii]))
        if self.k:
            Dx = torch.from_numpy(np.asarray(self.pool[np.sort(self.dist[ii], axis=1)])).float()
            X = torch.cat([X, Dx], 1)
            M = torch.cat([M, torch.ones(len(ii), self.k, dtype=torch.bool)], 1)
        X = (X - self.mu) / self.sd
        return X * M.unsqueeze(2), M, ii


class Net(nn.Module):
    def __init__(self, arm, d, hidden=64):
        super().__init__()
        self.arm = arm
        if arm == "M2":
            self.p = nn.Parameter(torch.zeros(d))
            self.w = nn.Linear(d, 1)
        elif arm in ("M1", "M4"):
            self.m = nn.Linear(d, 1)
        else:
            self.m = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def weights(self, X, M):
        s = (X @ self.p).masked_fill(~M, -1e9)
        return torch.softmax(s, dim=1)

    def forward(self, X, M):
        if self.arm == "M2":
            return self.w((self.weights(X, M).unsqueeze(2) * X).sum(1)).squeeze(1)
        if self.arm == "M4":
            return self.m(X.masked_fill(~M.unsqueeze(2), -1e9).max(1).values).squeeze(1)
        mean = X.sum(1) / M.sum(1, keepdim=True).clamp(min=1)
        return self.m(mean).squeeze(1)


def logloss_vec(z, y):
    return np.logaddexp(0.0, -y * z)


def predict(net, sp, with_mass=False):
    net.eval()
    device = next(net.parameters()).device
    out, mass = [], []
    with torch.no_grad():
        for i in range(0, len(sp.y), 512):
            idx = np.arange(i, min(i + 512, len(sp.y)))
            X, M, _ = sp.batch(idx)
            X, M = X.to(device), M.to(device)
            out.append(net(X, M).cpu().numpy().astype(np.float64))
            if with_mass:
                mass.append(net.weights(X, M).max(1).values.cpu().numpy())
    z = np.concatenate(out)
    return (z, np.concatenate(mass)) if with_mass else z


def fit(arm, lr, wd, tr, ytr, seed, epochs=None, va=None, patience=5, cap=40,
        model=Net, device="cpu"):
    torch.manual_seed(seed)
    net = model(arm, tr.X.shape[2]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    yt = torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    hist, best = [], (np.inf, 0)
    for ep in range(1, (epochs or cap) + 1):
        net.train()
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), BS):
            X, M, b = tr.batch(perm[i:i + BS].numpy())
            loss = nn.functional.softplus(-yt[b].to(device) * net(X.to(device), M.to(device))).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if va is not None:
            vl = float(logloss_vec(predict(net, va), va.y).mean())
            hist.append(vl)
            if vl < best[0]:
                best = (vl, ep)
            elif ep - best[1] >= patience:
                break
    return net, hist


_MOM = {}


def moments(enc, ds, emb=None):
    if (enc, ds, emb) not in _MOM:
        pool = load(enc, ds, "train", emb)[3]
        t = np.asarray(pool[::max(1, len(pool) // 200000)]).astype(np.float32)
        _MOM[(enc, ds, emb)] = (t.mean(0), t.std(0) + 1e-6)
    return _MOM[(enc, ds, emb)]


_CELL = {}


def cell_data(cell):
    if cell in _CELL:
        return _CELL[cell]
    _CELL.clear()
    enc, ds, q, k = cell
    mu, sd = moments(enc, ds)
    tr = Split(enc, ds, "train", k, mu, sd, 1)
    dv = Split(enc, ds, "dev", k, mu, sd, 2)
    te = Split(enc, ds, "test", k, mu, sd, 3)
    td = Split(enc, ds, "traindev", k, mu, sd, 5)
    ytr, yva = flip(tr.y, q, 11), flip(dv.y, q, 12)
    _CELL[cell] = (tr, dv, te, td, ytr, yva)
    return _CELL[cell]


def job_dev(j):
    cell, arm, lr, wd, s = j
    tr, dv, _, _, ytr, yva = cell_data(cell)
    dv.y = yva
    net, hist = fit(arm, lr, wd, tr, ytr, s, va=dv)
    return j, hist


def pick(cells):
    best = min(c["val_logloss"] for c in cells)
    ties = sorted([c for c in cells if c["val_logloss"] <= best + 1e-4], key=lambda c: (c["cfg"][0], c["cfg"][2]))
    return ties[0]


def job_test(j):
    cell, arm, s = j
    c = json.load(open(args.chosen))["metrics"]["arms"]["|".join(map(str, cell))][arm]["chosen"]
    tr, dv, te, td, ytr, yva = cell_data(cell)
    lr, wd, _ = c["cfg"]
    y2 = np.concatenate([ytr, yva])
    net, _ = fit(arm, lr, wd, td, y2, s, epochs=c["epochs"])
    z = predict(net, te)
    ctl = None
    if arm == "M2" and s < args.control_seeds:
        yperm = np.random.default_rng(100 + s).permutation(y2)
        net2, _ = fit(arm, lr, wd, td, yperm, s, epochs=c["epochs"])
        ctl = predict(net2, te, True)[1]
    mass = predict(net, te, True)[1] if arm == "M2" else None
    return cell, arm, s, z.astype(np.float32), mass, ctl


def init_worker():
    torch.set_num_threads(1)


if __name__ in {"__main__", "__mp_main__"}:
    args = ap.parse_args()

if __name__ == "__main__":
    t0 = time.time()
    cells = [(e, d, q, k) for e in args.encoders for d in args.datasets for q in args.qs for k in args.ks]
    out = {}
    if args.stage == "dev":
        jobs = [(c, a, lr, wd, s) for c in cells for a in ARMS for lr in LRS for wd in WDS for s in range(3)]
        with Pool(args.workers, initializer=init_worker) as pool:
            res = dict(imap_log(pool, job_dev, jobs, "dev"))
        out["arms"] = {}
        for c in cells:
            key = "|".join(map(str, c))
            out["arms"][key] = {}
            for a in ARMS:
                grid = []
                for lr, wd, cap in itertools.product(LRS, WDS, CAPS):
                    vals = []
                    for s in range(3):
                        h = res[(c, a, lr, wd, s)][:cap]
                        kk = int(np.argmin(h))
                        vals.append((h[kk], kk + 1))
                    grid.append({"cfg": [lr, wd, cap], "val_logloss": float(np.mean([v[0] for v in vals])), "epochs": int(np.median([v[1] for v in vals]))})
                out["arms"][key][a] = {"chosen": pick(grid), "grid": grid}
            print(key, {a: out["arms"][key][a]["chosen"]["cfg"] for a in ARMS}, flush=True)
    else:
        jobs = [(c, a, s) for c in cells for a in ARMS for s in range(args.seeds)]
        with Pool(args.workers, initializer=init_worker) as pool:
            res = imap_log(pool, job_test, jobs, "test")
        losses = {}
        out["cells"] = {}
        for c in cells:
            key = "|".join(map(str, c))
            y = np.asarray(load(c[0], c[1], "test")[2], dtype=np.float32)
            r = {"n_test": int(len(y)), "arms": {}}
            for a in ARMS:
                zs = np.stack([z for (cc, aa, s, z, m, ct) in res if cc == c and aa == a])
                loss = np.mean([logloss_vec(z, y) for z in zs], axis=0)
                zbar = zs.mean(0)
                r["arms"][a] = {"logloss": float(loss.mean()), "acc": float((np.sign(zbar) == y).mean()),
                                "seed_sd_logloss": float(np.std([logloss_vec(z, y).mean() for z in zs]))}
                losses[f"{key}|{a}"] = loss.astype(np.float32)
            masses = [m for (cc, aa, s, z, m, ct) in res if cc == c and aa == "M2"]
            ctls = [ct for (cc, aa, s, z, m, ct) in res if cc == c and aa == "M2" and ct is not None]
            r["top_mass_M2"] = float(np.mean([np.median(m) for m in masses]))
            r["top_mass_permuted_control"] = float(np.mean([np.median(m) for m in ctls]))
            out["cells"][key] = r
            print(key, {a: round(r["arms"][a]["logloss"], 4) for a in ARMS}, round(r["top_mass_M2"], 3), round(r["top_mass_permuted_control"], 3), flush=True)
        if args.loss_out:
            np.savez(args.loss_out, **losses)
    cfg = {"stage": args.stage, "cells": len(cells), "seeds": args.seeds, "chosen": args.chosen}
    write_result(args.out, build_manifest(cfg, [args.seed], time.time() - t0), out)
    print("done", round(time.time() - t0, 1), "s")
