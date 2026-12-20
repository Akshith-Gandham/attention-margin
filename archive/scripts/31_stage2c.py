import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse
import itertools
import json
import time
import warnings
from multiprocessing import Pool

from _progress import imap_log
from pathlib import Path

import numpy as np
import torch
from torch import nn

from attnmargin.manifest import build_manifest, write_result
from attnmargin.svm import constraint_matrix, is_feasible

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["dev", "test"], required=True)
ap.add_argument("--cache", default="cache/stage2c")
ap.add_argument("--chosen", default="")
ap.add_argument("--horizons", type=int, nargs="+", default=[16, 128, 1024, 8192])
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--max_windows", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()
T, D, STRIDE, STEP = 32, 20, 8, 8
DEV_DAYS = ["01302019", "03272019"]
TEST_DAYS = ["07302019", "08302019", "10302019", "12302019", "01302020"]
TICK = ["AAPL", "MSFT", "INTC", "AMZN", "GOOGL"]
TIGHT = {"AAPL", "MSFT", "INTC"}
ARMS = ["B1", "B2", "B3", "B4", "A2", "A2P"]
LRS, WDS, CAPS = (1e-3, 3e-3, 1e-2), (0.0, 1e-3), (5, 15, 40)
BS = 1024
_G = {}


def load_day(day, tk):
    z = np.load(Path(args.cache) / f"{day}_{tk}.npz")
    return z["S"], z["mid"], z["valid"], z["ts"]


def build(days, hs, norm, rng=None):
    Xs, ys, tick, blk = [], [], [], []
    for day in days:
        for ti, tk in enumerate(TICK):
            S, mid, valid, ts = load_day(day, tk)
            mu, sd = norm[tk]
            Sn = ((S - mu) / sd).astype(np.float32)
            n = len(S)
            ends = np.arange(T - 1, n - hs, STEP)
            vc = np.concatenate([[0], np.cumsum(~valid)])
            ok = (vc[ends + 1] - vc[ends + 1 - T] == 0) & valid[ends + hs]
            ends = ends[ok]
            d = mid[ends + hs] - mid[ends]
            nz = d != 0
            ends, d = ends[nz], d[nz]
            if args.max_windows and len(ends) > args.max_windows:
                ends = ends[np.sort(rng.choice(len(ends), args.max_windows, replace=False))]
                d = mid[ends + hs] - mid[ends]
            idx = ends[:, None] + np.arange(-T + 1, 1)[None, :]
            Xs.append(Sn[idx])
            ys.append(np.sign(d).astype(np.float32))
            tick.append(np.full(len(ends), ti, dtype=np.int8))
            bucket = (ts[ends] // 300_000_000_000).astype(np.int64)
            blk.append(bucket + 100_000 * (DEV_DAYS + TEST_DAYS).index(day) + 10_000_000 * ti)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(tick), np.concatenate(blk)


def norms():
    out = {}
    for tk in TICK:
        rows = []
        for day in DEV_DAYS:
            S, _, valid, _ = load_day(day, tk)
            rows.append(S[valid])
        r = np.concatenate(rows)
        out[tk] = (r.mean(0), r.std(0) + 1e-6)
    return out


class Net(nn.Module):
    def __init__(self, arm, hidden=64):
        super().__init__()
        self.arm = arm
        if arm in ("A2", "A2P"):
            dd = D + 1 if arm == "A2P" else D
            self.p = nn.Parameter(torch.zeros(dd))
            self.w = nn.Linear(dd, 1)
        elif arm in ("B1", "B3"):
            self.m = nn.Linear(D, 1)
        elif arm == "B2":
            self.m = nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        else:
            self.m = nn.Sequential(nn.Linear(T * D, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def prep(self, X):
        if self.arm == "A2P":
            pos = torch.linspace(-1.0, 1.0, T).view(1, T, 1).expand(len(X), T, 1)
            return torch.cat([X, pos], 2)
        return X

    def weights(self, X):
        return torch.softmax(self.prep(X) @ self.p, dim=1)

    def forward(self, X):
        if self.arm in ("A2", "A2P"):
            return self.w((self.weights(X).unsqueeze(2) * self.prep(X)).sum(1)).squeeze(1)
        if self.arm == "B3":
            return self.m(X.mean(1)).squeeze(1)
        if self.arm in ("B1", "B2"):
            return self.m(X[:, -1]).squeeze(1)
        return self.m(X.reshape(len(X), -1)).squeeze(1)


def logloss_vec(z, y):
    return np.logaddexp(0.0, -y * z)


def predict(net, X):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out.append(net(torch.from_numpy(np.ascontiguousarray(X[i:i + 8192]))).numpy().astype(np.float64))
    return np.concatenate(out)


def fit(arm, lr, wd, Xtr, ytr, seed, epochs=None, Xva=None, yva=None, patience=5, cap=40):
    torch.manual_seed(seed)
    net = Net(arm)
    Xt, yt = torch.from_numpy(np.ascontiguousarray(Xtr)), torch.from_numpy(np.ascontiguousarray(ytr))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    hist, best = [], (np.inf, 0)
    for ep in range(1, (epochs or cap) + 1):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), BS):
            b = perm[i:i + BS]
            loss = nn.functional.softplus(-yt[b] * net(Xt[b])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if Xva is not None:
            vl = float(logloss_vec(predict(net, Xva), yva).mean())
            hist.append(vl)
            if vl < best[0]:
                best = (vl, ep)
            elif ep - best[1] >= patience:
                break
    return net, hist


def init_worker(path):
    torch.set_num_threads(2)
    warnings.filterwarnings("ignore")
    for f in Path(path).glob("*.npy"):
        _G[f.stem] = np.load(f, mmap_mode="r")
    if args.chosen:
        _G["chosen"] = json.load(open(args.chosen))["metrics"]["arms"]


def job_dev(j):
    h, arm, lr, wd, s = j
    net, hist = fit(arm, lr, wd, _G[f"Xtr{h}"], _G[f"ytr{h}"], s, Xva=_G[f"Xva{h}"], yva=_G[f"yva{h}"])
    return j, hist


def job_test(j):
    h, arm, s = j
    c = _G["chosen"][str(h)][arm]["chosen"]
    lr, wd, _cap = c["cfg"]
    net, _ = fit(arm, lr, wd, _G[f"Xtr{h}"], _G[f"ytr{h}"], s, epochs=c["epochs"])
    z = predict(net, _G[f"Xte{h}"])
    mass = float(np.median(net.weights(torch.from_numpy(np.ascontiguousarray(_G[f"Xte{h}"][:20000]))).detach().numpy()[:, -4:].sum(1))) if arm in ("A2", "A2P") else None
    w = net.m.weight.detach().numpy().ravel().copy() if arm == "B1" else None
    return h, arm, s, z.astype(np.float32), mass, w


def block_boot(blk, diff, seed, B=10000, level=0.99):
    u, inv = np.unique(blk, return_inverse=True)
    s = np.bincount(inv, weights=diff)
    c = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    mi = rng.integers(0, len(u), size=(B, len(u)))
    est = s[mi].sum(1) / c[mi].sum(1)
    a = (1 - level) / 2
    return float(diff.mean()), float(np.quantile(est, a)), float(np.quantile(est, 1 - a))


def selectability(X, y, w, seed, nbs=(1, 2, 4, 8), B=200):
    rng = np.random.default_rng(seed)
    pool = X.reshape(-1, D)
    mu, cov = pool.mean(0), np.cov(pool.T) + 1e-6 * np.eye(D)
    res = {}
    for nb in nbs:
        c = {"real": 0, "pool_iid": 0, "gauss_cov": 0}
        for _ in range(B):
            ii = rng.choice(len(X), nb, replace=False)
            yy = y[ii]
            for name in c:
                if name == "real":
                    Xb = X[ii]
                elif name == "pool_iid":
                    Xb = pool[rng.integers(0, len(pool), size=(nb, T))]
                else:
                    Xb = rng.multivariate_normal(mu, cov, size=(nb, T)).astype(np.float32)
                opt = np.argmax(yy[:, None] * (Xb @ w), axis=1)
                c[name] += int(is_feasible(constraint_matrix(Xb.astype(np.float64), opt)))
        res[str(nb)] = {k: v / B for k, v in c.items()}
    return res


if __name__ == "__main__":
    t0 = time.time()
    rng0 = np.random.default_rng(args.seed)
    norm = norms()
    cache = Path("cache/stage2c_work")
    cache.mkdir(exist_ok=True, parents=True)
    out = {"horizons": {}}
    data = {}
    for h in args.horizons:
        hs = h // STRIDE
        if args.stage == "dev":
            X1, y1, _, _ = build(DEV_DAYS[:1], hs, norm, rng0)
            X2, y2, _, _ = build(DEV_DAYS[1:], hs, norm, rng0)
            data.update({f"Xtr{h}": X1, f"ytr{h}": y1, f"Xva{h}": X2, f"yva{h}": y2})
            out["horizons"][str(h)] = {"n_train": int(len(y1)), "n_val": int(len(y2)), "train_up": float((y1 > 0).mean())}
        else:
            X1, y1, _, _ = build(DEV_DAYS, hs, norm, rng0)
            Xe, ye, te, be = build(TEST_DAYS, hs, norm, rng0)
            data.update({f"Xtr{h}": X1, f"ytr{h}": y1, f"Xte{h}": Xe})
            data.update({f"yte{h}": ye, f"tte{h}": te, f"bte{h}": be})
            out["horizons"][str(h)] = {"n_train": int(len(y1)), "n_test": int(len(ye)), "train_up": float((y1 > 0).mean()), "test_up": float((ye > 0).mean())}
        print("built", h, {k: v for k, v in out["horizons"][str(h)].items()}, round(time.time() - t0), flush=True)
    wdir = cache / args.stage
    wdir.mkdir(exist_ok=True)
    for f in wdir.glob("*.npy"):
        f.unlink()
    for k, v in data.items():
        np.save(wdir / f"{k}.npy", v)
    for k in list(data):
        if k.startswith("X"):
            data[k] = np.load(wdir / f"{k}.npy", mmap_mode="r")
    if args.stage == "dev":
        jobs = [(h, a, lr, wd, s) for h in args.horizons for a in ARMS for lr in LRS for wd in WDS for s in range(3)]
        with Pool(args.workers, initializer=init_worker, initargs=(cache / "dev",)) as pool:
            res = dict(imap_log(pool, job_dev, jobs, "dev"))
        out["arms"] = {}
        for h in args.horizons:
            yva = data[f"yva{h}"]
            c0 = float(logloss_vec(np.full(len(yva), np.log(max(float((data[f'ytr{h}'] > 0).mean()), 1e-6) / (1 - float((data[f'ytr{h}'] > 0).mean())))), yva).mean())
            out["horizons"][str(h)]["val_c0"] = c0
            out["arms"][str(h)] = {}
            for a in ARMS:
                cells = []
                for lr, wd, cap in itertools.product(LRS, WDS, CAPS):
                    vals = []
                    for s in range(3):
                        hist = res[(h, a, lr, wd, s)][:cap]
                        k = int(np.argmin(hist))
                        vals.append((hist[k], k + 1))
                    cells.append({"cfg": [lr, wd, cap], "val_logloss": float(np.mean([v[0] for v in vals])), "epochs": int(np.median([v[1] for v in vals]))})
                best = min(c["val_logloss"] for c in cells)
                ties = sorted([c for c in cells if c["val_logloss"] <= best + 1e-4], key=lambda c: (c["cfg"][0], c["cfg"][2]))
                out["arms"][str(h)][a] = {"chosen": ties[0], "grid": cells}
                print(h, a, ties[0]["cfg"], ties[0]["epochs"], round(ties[0]["val_logloss"], 5), "C0", round(c0, 5), flush=True)
    else:
        jobs = [(h, a, s) for h in args.horizons for a in ARMS for s in range(args.seeds)]
        with Pool(args.workers, initializer=init_worker, initargs=(cache / "test",)) as pool:
            res = imap_log(pool, job_test, jobs, "test")
        for h in args.horizons:
            yte, te, be = data[f"yte{h}"], data[f"tte{h}"], data[f"bte{h}"]
            pu = float((data[f"ytr{h}"] > 0).mean())
            c0l = logloss_vec(np.full(len(yte), np.log(pu / (1 - pu))), yte)
            maj = 1.0 if pu >= 0.5 else -1.0
            sub = {"all": np.ones(len(yte), bool), "tight": np.isin(te, [TICK.index(t) for t in TIGHT]), "wide": ~np.isin(te, [TICK.index(t) for t in TIGHT])}
            r = {"regimes": {}}
            for rg, m in sub.items():
                rr = {"n": int(m.sum()), "c0_logloss": float(c0l[m].mean()), "majority_acc": float((yte[m] == maj).mean()), "arms": {}}
                for a in ARMS:
                    zs = np.stack([z for (hh, aa, s, z, mass, w) in res if hh == h and aa == a])
                    loss = np.mean([logloss_vec(z[m], yte[m]) for z in zs], axis=0)
                    est, lo, hi = block_boot(be[m], loss - c0l[m], args.seed)
                    zbar = zs.mean(0)[m]
                    acc = float((np.sign(zbar) == yte[m]).mean())
                    rr["arms"][a] = {"logloss_minus_c0": est, "ci_low": lo, "ci_high": hi, "logloss": float(loss.mean()), "acc": acc,
                                     "acc_minus_majority": acc - rr["majority_acc"],
                                     "seed_sd_logloss": float(np.std([logloss_vec(z[m], yte[m]).mean() for z in zs]))}
                for aname in ("A2", "A2P"):
                    rr["att_last4_mass_" + aname] = float(np.mean([mass for (hh, aa, s, z, mass, w) in res if hh == h and aa == aname]))
                r["regimes"][rg] = rr
                print(h, rg, {a: round(rr["arms"][a]["logloss_minus_c0"], 5) for a in ARMS}, flush=True)
            w = np.mean([w for (hh, aa, s, z, mass, w) in res if hh == h and aa == "B1"], axis=0).astype(np.float32)
            r["selectability"] = selectability(data[f"Xte{h}"], yte, w, args.seed)
            out["horizons"][str(h)].update(r)
    cfg = {"stage": args.stage, "horizons": args.horizons, "seeds": args.seeds, "max_windows": args.max_windows, "chosen": args.chosen}
    write_result(args.out, build_manifest(cfg, [args.seed], time.time() - t0), out)
    print("done", round(time.time() - t0, 1), "s")
