import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "4"

import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from attnmargin.manifest import build_manifest, write_result
from attnmargin.model import TrainConfig, attention_probs, train_gd
from attnmargin.returns import load_split
from attnmargin.svm import constraint_matrix, is_feasible

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["dev", "test"], required=True)
ap.add_argument("--data", default="data/prices")
ap.add_argument("--T", type=int, default=20)
ap.add_argument("--chosen", default="")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()
t0 = time.time()
torch.set_num_threads(4)
man_data = json.load(open("data/MANIFEST.json"))
DEV, TEST = man_data["dev"], man_data["test"]
data_sha = hashlib.sha256(open("data/MANIFEST.json", "rb").read()).hexdigest()
D = 5
T = args.T
V = np.zeros(D)
V[0] = 1.0


def split(tickers, lo, hi):
    X, y, d = load_split(tickers, Path(args.data), T)
    m = (d >= pd.Timestamp(lo)) & (d <= pd.Timestamp(hi))
    return X[m], y[m], d[m]


def standardise(Xtr, *others):
    mu = Xtr.reshape(-1, D).mean(0)
    sd = Xtr.reshape(-1, D).std(0)
    return [(x - mu) / sd for x in (Xtr, *others)]


class AttFixed:
    name = "A1"

    def __init__(self, lr, ridge):
        self.lr, self.ridge = lr, ridge

    def fit(self, X, y, seed):
        res = train_gd(X, y, V, TrainConfig(steps=3000, lr=self.lr, ridge=self.ridge))
        self.p = res.p
        return self

    def logit(self, X):
        s = attention_probs(X, self.p)
        return (s * (X @ V)).sum(axis=1)

    def mass(self, X):
        return attention_probs(X, self.p).max(axis=1)


class TorchArm:
    def __init__(self, name, lr, wd, hidden=64):
        self.name, self.lr, self.wd, self.hidden = name, lr, wd, hidden

    def build(self):
        n, h = self.name, self.hidden
        if n == "A2":
            self.p = nn.Parameter(torch.zeros(D))
            self.w = nn.Linear(D, 1)
            return list(self.w.parameters()) + [self.p]
        if n == "B1":
            self.m = nn.Linear(D, 1)
        elif n == "B2":
            self.m = nn.Linear(T * D, 1)
        else:
            self.m = nn.Sequential(nn.Linear(T * D, h), nn.ReLU(), nn.Linear(h, 1))
        return list(self.m.parameters())

    def forward(self, X):
        if self.name == "A2":
            s = torch.softmax(X @ self.p, dim=1)
            return self.w((s.unsqueeze(2) * X).sum(1)).squeeze(1)
        if self.name == "B1":
            return self.m(X.mean(1)).squeeze(1)
        return self.m(X.reshape(len(X), -1)).squeeze(1)

    def fit(self, X, y, seed):
        torch.manual_seed(seed)
        params = self.build()
        opt = torch.optim.Adam(params, lr=self.lr, weight_decay=self.wd)
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        g = torch.Generator().manual_seed(seed)
        for _ in range(15):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), 512):
                b = perm[i:i + 512]
                loss = nn.functional.softplus(-yt[b] * self.forward(Xt[b])).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def logit(self, X):
        with torch.no_grad():
            return self.forward(torch.tensor(X, dtype=torch.float32)).numpy().astype(np.float64)

    def mass(self, X):
        with torch.no_grad():
            return torch.softmax(torch.tensor(X, dtype=torch.float32) @ self.p, dim=1).max(1).values.numpy()


def make(name, cfg):
    return AttFixed(*cfg) if name == "A1" else TorchArm(name, *cfg)


GRIDS = {"A1": list(itertools.product([0.5, 2.0, 8.0], [0.0, 1e-2])),
         **{n: list(itertools.product([1e-3, 3e-3, 1e-2], [0.0, 1e-3])) for n in ("A2", "B1", "B2", "B3")}}
ARMS = ["A1", "A2", "B1", "B2", "B3"]


def logloss(z, y):
    return float(np.mean(np.logaddexp(0, -y * z)))


out = {}
if args.stage == "dev":
    Xtr, ytr, _ = split(DEV, "2010-01-01", "2015-12-31")
    Xva, yva, _ = split(DEV, "2016-01-01", "2018-12-31")
    Xtr, Xva = standardise(Xtr, Xva)
    out["n_train"], out["n_val"] = int(len(ytr)), int(len(yva))
    out["val_majority_acc"] = float(max((yva > 0).mean(), (yva < 0).mean()))
    for a in ARMS:
        res = []
        for cfg in GRIDS[a]:
            m = make(a, cfg).fit(Xtr, ytr, args.seed)
            z = m.logit(Xva)
            res.append({"cfg": list(cfg), "val_logloss": logloss(z, yva), "val_acc": float((np.sign(z) == yva).mean())})
            print(a, cfg, round(res[-1]["val_logloss"], 5), round(res[-1]["val_acc"], 4), flush=True)
        best = min(range(len(res)), key=lambda i: res[i]["val_logloss"])
        out[a] = {"grid": res, "chosen": res[best]["cfg"]}
else:
    chosen = json.load(open(args.chosen))["metrics"]
    Xtr, ytr, _ = split(TEST, "2010-01-01", "2018-12-31")
    Xte, yte, dte = split(TEST, "2019-01-01", "2024-12-30")
    Xtr, Xte = standardise(Xtr, Xte)
    out["n_train"], out["n_test"] = int(len(ytr)), int(len(yte))
    maj = 1.0 if (ytr > 0).mean() >= 0.5 else -1.0
    base_correct = (yte == maj).astype(float)
    out["majority_class"] = maj
    out["majority_acc"] = float(base_correct.mean())
    months = np.asarray(dte.to_period("M").astype(str))
    um, inv = np.unique(months, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    rng = np.random.default_rng(args.seed)
    mi = rng.integers(0, len(um), size=(10000, len(um)))
    base_m = np.bincount(inv, weights=base_correct)
    preds = {}
    for a in ARMS:
        m = make(a, tuple(chosen[a]["chosen"])).fit(Xtr, ytr, args.seed)
        z = m.logit(Xte)
        corr = (np.sign(z) == yte).astype(float)
        cm = np.bincount(inv, weights=corr)
        diff = (cm[mi].sum(1) - base_m[mi].sum(1)) / cnt[mi].sum(1)
        a_acc = float(corr.mean())
        out[a] = {"cfg": chosen[a]["chosen"], "acc": a_acc, "acc_minus_majority": a_acc - out["majority_acc"],
                  "ci99_low": float(np.percentile(diff, 0.5)), "ci99_high": float(np.percentile(diff, 99.5)),
                  "test_logloss": logloss(z, yte)}
        preds[a] = m
        print(a, round(a_acc, 4), "vs majority", round(out["majority_acc"], 4), flush=True)
    best_b = max(out[b]["acc"] for b in ("B1", "B2", "B3"))
    out["R4"] = {"A1_minus_best_B": out["A1"]["acc"] - best_b, "A2_minus_best_B": out["A2"]["acc"] - best_b}
    m1 = preds["A1"]
    ctrl = make("A1", tuple(chosen["A1"]["chosen"])).fit(Xtr, rng.permutation(ytr), args.seed)
    out["R3"] = {"median_top_mass_A1": float(np.median(m1.mass(Xte))),
                 "median_top_mass_permuted_label_control": float(np.median(ctrl.mass(Xte)))}
    nulls = np.random.default_rng(1)
    yperm = rng.permutation(yte)
    r2 = {}
    for nb in (1, 2, 3, 4, 6):
        fr = {"real": 0, "perm": 0, "gauss": 0}
        B = 400
        for _ in range(B):
            ii = rng.choice(len(yte), nb, replace=False)
            Xb = Xte[ii]
            for key, yy in (("real", yte[ii]), ("perm", yperm[ii])):
                opt = np.argmax((yy[:, None] * (Xb @ V)), axis=1)
                fr[key] += is_feasible(constraint_matrix(Xb, opt))
            Xg = nulls.standard_normal((nb, T, D))
            yg = nulls.choice([-1.0, 1.0], nb)
            optg = np.argmax(yg[:, None] * (Xg @ V), axis=1)
            fr["gauss"] += is_feasible(constraint_matrix(Xg, optg))
        z = 2.576
        e = {}
        for key, c in fr.items():
            ph = c / B
            den = 1 + z * z / B
            ce = (ph + z * z / (2 * B)) / den
            hw = z * math.sqrt(ph * (1 - ph) / B + z * z / (4 * B * B)) / den
            e[key] = {"frac": ph, "wilson99_low": ce - hw, "wilson99_high": ce + hw}
        e["real_minus_gauss"] = e["real"]["frac"] - e["gauss"]["frac"]
        e["real_minus_perm"] = e["real"]["frac"] - e["perm"]["frac"]
        r2[str(nb)] = e
        print("n_b", nb, {k: round(v["frac"], 3) for k, v in e.items() if isinstance(v, dict)}, flush=True)
    out["R2"] = r2
cfg = {"stage": args.stage, "T": T, "seed": args.seed, "chosen": args.chosen}
write_result(args.out, build_manifest(cfg, [args.seed], time.time() - t0, data_sha256=data_sha), out)
print("done", round(time.time() - t0, 1), "s")
