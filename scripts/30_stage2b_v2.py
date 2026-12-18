import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse
import hashlib
import itertools
import json
import time
from multiprocessing import Pool

from _progress import imap_log
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch import nn

from attnmargin.manifest import build_manifest, write_result
from attnmargin.returns import load_split

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["dev", "control", "test"], required=True)
ap.add_argument("--data", default="data/prices_v2")
ap.add_argument("--manifest", default="data/MANIFEST_v2.json")
ap.add_argument("--chosen", default="")
ap.add_argument("--T", type=int, default=20)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--draws", type=int, default=20)
ap.add_argument("--out", required=True)
args = ap.parse_args()
D = 5
T = args.T
V = torch.zeros(D, dtype=torch.float64)
V[0] = 1.0
ADAM = ["A2", "B1", "B2", "B3"]
GD = ["A1", "A1b"]
ARMS = GD + ADAM
CAPS = (5, 15, 40)
LRS_ADAM = (1e-3, 3e-3, 1e-2)
WDS = (0.0, 1e-3)
LRS_GD = (0.5, 2.0, 8.0)
RIDGES = (0.0, 1e-2)
STEPS = (300, 1000, 3000)
_G = {}


def split(tickers, lo, hi):
    X, y, d = load_split(tickers, Path(args.data), T)
    m = (d >= pd.Timestamp(lo)) & (d <= pd.Timestamp(hi))
    return X[m], y[m], d[m]


def standardise(Xtr, *others):
    mu = Xtr.reshape(-1, D).mean(0)
    sd = Xtr.reshape(-1, D).std(0)
    return [(x - mu) / sd for x in (Xtr, *others)]


def logloss_vec(z, y):
    return np.logaddexp(0.0, -y * z)


def c0_logit(ytr):
    f = float((ytr > 0).mean())
    return float(np.log(f / (1 - f)))


def gd_fit(X, y, intercept, lr, ridge, steps_list):
    Xt = torch.from_numpy(X).double()
    yt = torch.from_numpy(y).double()
    p = torch.zeros(D, dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    out = {}
    for step in range(1, max(steps_list) + 1):
        s = torch.softmax(Xt @ p, dim=1)
        f = (s * (Xt @ V)).sum(1) + (b if intercept else 0.0)
        loss = nn.functional.softplus(-yt * f).mean() + 0.5 * ridge * (p @ p)
        gp, gb = torch.autograd.grad(loss, (p, b), allow_unused=True)
        with torch.no_grad():
            p -= lr * gp
            if intercept:
                b -= lr * gb
        if step in steps_list:
            out[step] = (p.detach().numpy().copy(), float(b.detach()))
    return out


def gd_logit(X, pb):
    p, b = pb
    Xt = torch.from_numpy(X).double()
    s = torch.softmax(Xt @ torch.from_numpy(p), dim=1)
    return ((s * (Xt @ V)).sum(1)).numpy() + b


class Net(nn.Module):
    def __init__(self, arm, hidden=64):
        super().__init__()
        self.arm = arm
        if arm == "A2":
            self.p = nn.Parameter(torch.zeros(D))
            self.w = nn.Linear(D, 1)
        elif arm == "B1":
            self.m = nn.Linear(D, 1)
        elif arm == "B2":
            self.m = nn.Linear(T * D, 1)
        else:
            self.m = nn.Sequential(nn.Linear(T * D, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, X):
        if self.arm == "A2":
            s = torch.softmax(X @ self.p, dim=1)
            return self.w((s.unsqueeze(2) * X).sum(1)).squeeze(1)
        if self.arm == "B1":
            return self.m(X.mean(1)).squeeze(1)
        return self.m(X.reshape(len(X), -1)).squeeze(1)


def adam_fit(arm, lr, wd, Xtr, ytr, seed, epochs=None, Xva=None, yva=None, cap=40, patience=5):
    torch.manual_seed(seed)
    net = Net(arm)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    hist = []
    best = (np.inf, 0)
    n_ep = epochs if epochs is not None else cap
    for ep in range(1, n_ep + 1):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), 512):
            b = perm[i:i + 512]
            loss = nn.functional.softplus(-yt[b] * net(Xt[b])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if Xva is not None:
            vl = float(logloss_vec(adam_logit(net, Xva), yva).mean())
            hist.append(vl)
            if vl < best[0]:
                best = (vl, ep)
            elif ep - best[1] >= patience:
                break
    return net, hist


def adam_logit(net, X):
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(X, dtype=torch.float32)).numpy().astype(np.float64)


def init_worker(path):
    torch.set_num_threads(2)
    z = np.load(path)
    _G.update({k: z[k] for k in z.files})
    if args.chosen:
        _G["chosen"] = {a: v["chosen"] for a, v in json.load(open(args.chosen))["metrics"]["arms"].items()}
    if "dva" in _G:
        _G["dva"] = pd.DatetimeIndex(_G["dva"].astype("datetime64[ns]"))


def job_dev_adam(j):
    arm, lr, wd, seed = j
    net, hist = adam_fit(arm, lr, wd, _G["Xtr"], _G["ytr"], seed, Xva=_G["Xva"], yva=_G["yva"])
    return j, hist


def job_dev_gd(j):
    arm, lr, ridge = j
    sol = gd_fit(_G["Xtr"], _G["ytr"], arm == "A1b", lr, ridge, STEPS)
    return j, {s: float(logloss_vec(gd_logit(_G["Xva"], sol[s]), _G["yva"]).mean()) for s in STEPS}


def best_over(hist, cap):
    h = hist[:cap]
    k = int(np.argmin(h))
    return h[k], k + 1


def tune(Xtr, ytr, Xva, yva, pool):
    out = {}
    adam_jobs = [(a, lr, wd, s) for a in ADAM for lr in LRS_ADAM for wd in WDS for s in range(3)]
    gd_jobs = [(a, lr, r) for a in GD for lr in LRS_GD for r in RIDGES]
    res_a = dict(imap_log(pool, job_dev_adam, adam_jobs, "dev_adam"))
    res_g = dict(imap_log(pool, job_dev_gd, gd_jobs, "dev_gd"))
    for a in ADAM:
        cells = []
        for lr, wd, cap in itertools.product(LRS_ADAM, WDS, CAPS):
            vals = [best_over(res_a[(a, lr, wd, s)], cap) for s in range(3)]
            cells.append({"cfg": [lr, wd, cap], "val_logloss": float(np.mean([v[0] for v in vals])),
                          "epochs": int(np.median([v[1] for v in vals]))})
        out[a] = pick(cells, key_lr=0, key_budget=2)
    for a in GD:
        cells = [{"cfg": [lr, r, st], "val_logloss": res_g[(a, lr, r)][st]} for lr, r, st in itertools.product(LRS_GD, RIDGES, STEPS)]
        out[a] = pick(cells, key_lr=0, key_budget=2)
    return out


def pick(cells, key_lr, key_budget):
    best = min(c["val_logloss"] for c in cells)
    ties = [c for c in cells if c["val_logloss"] <= best + 1e-4]
    ties.sort(key=lambda c: (c["cfg"][key_lr], c["cfg"][key_budget]))
    return {"chosen": ties[0], "grid": cells}


def month_boot(dates, diff, seed, B=10000, level=0.9917):
    months = np.asarray(pd.DatetimeIndex(dates).to_period("M").astype(str))
    um, inv = np.unique(months, return_inverse=True)
    s = np.bincount(inv, weights=diff)
    c = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    mi = rng.integers(0, len(um), size=(B, len(um)))
    est = s[mi].sum(1) / c[mi].sum(1)
    a = (1 - level) / 2
    return float(diff.mean()), float(np.quantile(est, a)), float(np.quantile(est, 1 - a))


def auc(z, y):
    r = rankdata(z)
    n1 = (y > 0).sum()
    n0 = len(y) - n1
    return float((r[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_predict(arm, cfg, Xtr, ytr, Xev, seed, epochs):
    if arm in GD:
        lr, r, st = cfg
        sol = gd_fit(Xtr, ytr, arm == "A1b", lr, r, (st,))
        return gd_logit(Xev, sol[st])
    lr, wd, _cap = cfg
    net, _ = adam_fit(arm, lr, wd, Xtr, ytr, seed, epochs=epochs)
    return adam_logit(net, Xev)


def job_control(j):
    draw, arm, ctype = j
    cfg = _G["chosen"][arm]["cfg"]
    ep = _G["chosen"][arm].get("epochs", 0)
    rng = np.random.default_rng(10_000 + draw)
    kappa = 0.126
    ztr, zva = _G["ztr_" + ctype], _G["zva_" + ctype]
    ytr = np.where(kappa * ztr + rng.standard_normal(len(ztr)) > 0, 1.0, -1.0)
    yva = np.where(kappa * zva + rng.standard_normal(len(zva)) > 0, 1.0, -1.0)
    seeds = range(3) if arm in ADAM else range(1)
    zs = [fit_predict(arm, cfg, _G["Xtr"], ytr, _G["Xva"], s, ep) for s in seeds]
    loss = np.mean([logloss_vec(z, yva) for z in zs], axis=0)
    c0 = logloss_vec(np.full(len(yva), c0_logit(ytr)), yva)
    est, lo, hi = month_boot(_G["dva"], loss - c0, seed=draw)
    return draw, arm, ctype, est, lo, hi


def job_test(j):
    arm, seed = j
    cfg = _G["chosen"][arm]["cfg"]
    ep = _G["chosen"][arm].get("epochs", 0)
    return arm, seed, fit_predict(arm, cfg, _G["Xtr"], _G["ytr"], _G["Xte"], seed, ep)


if __name__ == "__main__":
    t0 = time.time()
    man = json.load(open(args.manifest))
    data_sha = hashlib.sha256(open(args.manifest, "rb").read()).hexdigest()
    cache = Path("cache/stage2b_v2")
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    if args.stage in ("dev", "control"):
        DEV = man["dev"]
        Xtr, ytr, dtr = split(DEV, "2010-01-01", "2015-12-31")
        Xva, yva, dva = split(DEV, "2016-01-01", "2018-12-31")
        mu = Xtr.reshape(-1, D).mean(0)
        sd = Xtr.reshape(-1, D).std(0)
        Xtr_s, Xva_s = standardise(Xtr, Xva)
        out["n_train"], out["n_val"] = int(len(ytr)), int(len(yva))
        out["val_up_fraction"] = float((yva > 0).mean())
        if args.stage == "dev":
            np.savez(cache / "dev.npz", Xtr=Xtr_s, ytr=ytr, Xva=Xva_s, yva=yva)
            with Pool(args.workers, initializer=init_worker, initargs=(cache / "dev.npz",)) as pool:
                out["arms"] = tune(Xtr_s, ytr, Xva_s, yva, pool)
            c0v = float(logloss_vec(np.full(len(yva), c0_logit(ytr)), yva).mean())
            out["val_logloss_c0"] = c0v
            for a in ARMS:
                print(a, out["arms"][a]["chosen"], "C0", round(c0v, 5), flush=True)
        else:
            chosen = {a: v["chosen"] for a, v in json.load(open(args.chosen))["metrics"]["arms"].items()}
            def content(X):
                return X[np.arange(len(X)), X[:, :, 1].argmax(1), 0]

            np.savez(cache / "control.npz", Xtr=Xtr_s, Xva=Xva_s, ztr_last=Xtr_s[:, -1, 0], zva_last=Xva_s[:, -1, 0],
                     ztr_content=content(Xtr_s), zva_content=content(Xva_s),
                     dva=np.asarray(dva.values.astype("datetime64[ns]").astype("int64")))
            with Pool(args.workers, initializer=init_worker, initargs=(cache / "control.npz",)) as pool:
                res = imap_log(pool, job_control, [(d, a, ct) for ct in ("last", "content") for d in range(args.draws) for a in ARMS], "control")
            ctl = {ct: {a: {"detect": 0, "draws": []} for a in ARMS} for ct in ("last", "content")}
            for d, a, ct, est, lo, hi in res:
                ctl[ct][a]["draws"].append({"draw": d, "diff": est, "ci_low": lo, "ci_high": hi})
                ctl[ct][a]["detect"] += int(hi < 0)
            out["control"] = ctl
            out["chosen"] = chosen
            for ct in ctl:
                for a in ARMS:
                    print(ct, a, "detected", ctl[ct][a]["detect"], "of", args.draws, flush=True)
    else:
        chosen = {a: v["chosen"] for a, v in json.load(open(args.chosen))["metrics"]["arms"].items()}
        new, old_test = man["new"], man["old_test"]
        tickers = old_test + new
        Xtr, ytr, _ = split(tickers, "2010-01-01", "2018-12-31")
        sets = {}
        for name, tk, lo, hi in (("primary_40_2025", tickers, "2025-01-01", "2100-01-01"),
                                 ("new20_2019_2024", new, "2019-01-01", "2024-12-30"),
                                 ("old20_2025", old_test, "2025-01-01", "2100-01-01"),
                                 ("old20_2019_2024", old_test, "2019-01-01", "2024-12-30")):
            sets[name] = split(tk, lo, hi)
        stack = standardise(Xtr, *[sets[k][0] for k in sets])
        Xtr_s = stack[0]
        Xs = dict(zip(sets, stack[1:]))
        Xte_all = np.concatenate([Xs[k] for k in sets])
        np.savez(cache / "test.npz", Xtr=Xtr_s, ytr=ytr, Xte=Xte_all)
        sizes = {k: len(sets[k][1]) for k in sets}
        out["n_train"] = int(len(ytr))
        out["n_test"] = sizes
        c0z = c0_logit(ytr)
        out["train_up_fraction"] = float((ytr > 0).mean())

        jobs = [(a, 0) for a in GD] + [(a, s) for a in ADAM for s in range(20)]
        with Pool(args.workers, initializer=init_worker, initargs=(cache / "test.npz",)) as pool:
            res = imap_log(pool, job_test, jobs, "test")
        preds = {a: [] for a in ARMS}
        for a, s, z in res:
            preds[a].append(z)
        off = 0
        out["sets"] = {}
        for name in sets:
            n = sizes[name]
            sl = slice(off, off + n)
            off += n
            y = sets[name][1]
            d = sets[name][2]
            maj = 1.0 if (ytr > 0).mean() >= 0.5 else -1.0
            c0l = logloss_vec(np.full(n, c0z), y)
            r = {"n": n, "c0_logloss": float(c0l.mean()), "majority_acc": float((y == maj).mean()), "arms": {}}
            for a in ARMS:
                zs = np.stack([z[sl] for z in preds[a]])
                loss = np.mean([logloss_vec(z, y) for z in zs], axis=0)
                est, lo, hi = month_boot(d, loss - c0l, seed=args.seed)
                zbar = zs.mean(0)
                seed_sd = float(np.std([logloss_vec(z, y).mean() for z in zs])) if len(zs) > 1 else 0.0
                r["arms"][a] = {"logloss_minus_c0": est, "ci_low": lo, "ci_high": hi, "logloss": float(loss.mean()),
                                "acc": float((np.sign(zbar) == y).mean()), "acc_minus_majority": float((np.sign(zbar) == y).mean() - r["majority_acc"]),
                                "auc": auc(zbar, y), "seed_sd_logloss": seed_sd, "n_seeds": len(zs)}
                print(name, a, round(est, 5), round(lo, 5), round(hi, 5), flush=True)
            out["sets"][name] = r
        out["chosen"] = chosen
    cfg = {"stage": args.stage, "T": T, "seed": args.seed, "chosen": args.chosen, "draws": args.draws}
    write_result(args.out, build_manifest(cfg, [args.seed], time.time() - t0, data_sha256=data_sha), out)
    print("done", round(time.time() - t0, 1), "s")
