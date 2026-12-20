import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["dev", "test"], required=True)
ap.add_argument("--cache", default="cache/stage2c")
ap.add_argument("--chosen", default="")
ap.add_argument("--horizons", type=int, nargs="+", default=[16, 128, 1024, 8192])
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--max-windows", type=int, default=0)
ap.add_argument("--arms", nargs="+", default=[])
ap.add_argument("--out", required=True)
ap.add_argument("--partial", default="")
args = ap.parse_args()
T, STEP, STRIDE = 32, 8, 8
DEV_DAYS = ["01302019", "03272019"]
TEST_DAYS = ["07302019", "08302019", "10302019", "12302019", "01302020"]
TICK = ["AAPL", "MSFT", "INTC", "AMZN", "GOOGL"]
TIGHT = {"AAPL", "MSFT", "INTC"}
ALL_ARMS = ["QI", "MP", "QIS", "OFI", "L1", "L2", "EW", "H2", "F", "AC", "AP", "AB"]
ARMS = args.arms or ALL_ARMS
LRS, WDS, CAP, PAT = (3e-3, 1e-2, 3e-2), (0.0, 1e-3), 25, 3
BETAS = [0.25, 0.5, 1.0, 2.0, 4.0]
BS = 2048
NF = 25
_G = {}


def derive(S, mid, valid):
    n = len(S)
    pb, pa = S[:, 0:5], S[:, 5:10]
    qb, qa = np.expm1(S[:, 10:15]), np.expm1(S[:, 15:20])
    spread = pa[:, 0] - pb[:, 0]
    qi1 = (qb[:, 0] - qa[:, 0]) / (qb[:, 0] + qa[:, 0] + 1e-9)
    qi5 = (qb.sum(1) - qa.sum(1)) / (qb.sum(1) + qa.sum(1) + 1e-9)
    micro = (pa[:, 0] * qb[:, 0] + pb[:, 0] * qa[:, 0]) / (qb[:, 0] + qa[:, 0] + 1e-9)
    ofi = np.zeros(n)
    bid, ask = mid + pb[:, 0], mid + pa[:, 0]
    e = (np.where(bid[1:] >= bid[:-1], qb[1:, 0], 0.0) - np.where(bid[1:] <= bid[:-1], qb[:-1, 0], 0.0)
         - np.where(ask[1:] <= ask[:-1], qa[1:, 0], 0.0) + np.where(ask[1:] >= ask[:-1], qa[:-1, 0], 0.0))
    ofi[1:] = np.sign(e) * np.log1p(np.abs(e))
    out = np.concatenate([S, np.stack([qi1, qi5, spread, micro, ofi], 1)], 1).astype(np.float64)
    out[~valid] = 0.0
    return out


def load_day(day, tk):
    z = np.load(Path(args.cache) / f"{day}_{tk}.npz")
    return z["S"].astype(np.float64), z["mid"], z["valid"], z["ts"]


def norms():
    out = {}
    for tk in TICK:
        rows = []
        for day in DEV_DAYS:
            S, mid, valid, _ = load_day(day, tk)
            rows.append(derive(S, mid, valid)[valid])
        r = np.concatenate(rows)
        out[tk] = (r.mean(0), r.std(0) + 1e-6)
    return out


def build(days, hs, norm, rng=None):
    feats, offs, ends_all, ylab, clus, tick = [], [], [], [], [], []
    off = 0
    cid = {}
    for day in days:
        for ti, tk in enumerate(TICK):
            S, mid, valid, ts = load_day(day, tk)
            F = derive(S, mid, valid)
            mu, sd = norm[tk]
            Fn = ((F - mu) / sd).astype(np.float32)
            n = len(S)
            ends = np.arange(T - 1, n - hs, STEP)
            vc = np.concatenate([[0], np.cumsum(~valid)])
            ok = (vc[ends + 1] - vc[ends + 1 - T] == 0) & valid[ends + hs]
            ends = ends[ok]
            if args.max_windows and len(ends) > args.max_windows:
                ends = np.sort(rng.choice(ends, args.max_windows, replace=False))
            d = mid[ends + hs] - mid[ends]
            y = np.where(np.abs(d) < 1e-9, 1, np.where(d > 0, 2, 0)).astype(np.int64)
            feats.append(Fn)
            ends_all.append(ends + off)
            ylab.append(y)
            key = f"{day}_{tk}"
            cid[key] = len(cid)
            clus.append(np.full(len(ends), cid[key], dtype=np.int16))
            tick.append(np.full(len(ends), ti, dtype=np.int8))
            off += n
    return (np.concatenate(feats), np.concatenate(ends_all), np.concatenate(ylab),
            np.concatenate(clus), np.concatenate(tick), cid)


def windows(F, ends):
    idx = ends[:, None] + np.arange(-T + 1, 1)[None, :]
    return torch.from_numpy(F[idx])


def ew_weights(hl):
    w = 0.5 ** (np.arange(T - 1, -1, -1) / hl)
    return torch.from_numpy((w / w.sum()).astype(np.float32))


W4, W16 = ew_weights(4.0), ew_weights(16.0)
LAST = [20, 21, 23, 22]


class Net(nn.Module):
    def __init__(self, arm, hidden=64):
        super().__init__()
        self.arm = arm
        mlp = lambda i: nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        dims = {"QI": 2, "MP": 2, "QIS": 4, "OFI": 8, "L1": NF, "EW": 3 * NF}
        if arm in dims:
            self.m = nn.Linear(dims[arm], 3)
        elif arm == "L2":
            self.m = mlp(NF)
        elif arm == "H2":
            self.m = mlp(2 * NF)
        elif arm == "F":
            self.m = mlp(T * NF)
        else:
            self.m = mlp(2 * NF)
            self.p = nn.Parameter(torch.zeros(NF)) if arm in ("AC", "AB") else None
            self.r = nn.Parameter(torch.zeros(T)) if arm in ("AP", "AB") else None
        self.beta = 1.0

    def logits_att(self, X):
        lg = torch.zeros(len(X), T)
        if self.p is not None:
            lg = lg + X @ self.p
        if self.r is not None:
            lg = lg + self.r[None, :]
        return lg * self.beta

    def weights(self, X):
        return torch.softmax(self.logits_att(X), dim=1)

    def forward(self, X):
        a, last = self.arm, X[:, -1]
        if a == "QI":
            return self.m(last[:, [20, 22]])
        if a == "MP":
            return self.m(last[:, [23, 22]])
        if a == "QIS":
            return self.m(last[:, LAST])
        if a == "OFI":
            o = X[:, :, 24]
            return self.m(torch.cat([last[:, LAST], o[:, -1:], o[:, -4:].sum(1, keepdim=True),
                                     o[:, -16:].sum(1, keepdim=True), o.sum(1, keepdim=True)], 1))
        if a in ("L1", "L2"):
            return self.m(last)
        if a == "EW":
            return self.m(torch.cat([last, torch.einsum("t,btf->bf", W4, X), torch.einsum("t,btf->bf", W16, X)], 1))
        if a == "H2":
            return self.m(torch.cat([last, X.mean(1)], 1))
        if a == "F":
            return self.m(X.reshape(len(X), -1))
        s = self.weights(X)
        return self.m(torch.cat([last, (s.unsqueeze(2) * X).sum(1)], 1))


def batches_logits(net, F, ends, bs=16384):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ends), bs):
            out.append(net(windows(F, ends[i:i + bs])))
    return torch.cat(out)


def ce(lg, y):
    return nn.functional.cross_entropy(lg, torch.from_numpy(y), reduction="none")


def fit(arm, lr, wd, Ftr, etr, ytr, seed, epochs=None, Fva=None, eva=None, yva=None):
    torch.manual_seed(seed)
    net = Net(arm)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    yt = torch.from_numpy(ytr)
    hist, best = [], (np.inf, 0)
    for ep in range(1, (epochs or CAP) + 1):
        net.train()
        perm = torch.randperm(len(etr), generator=g)
        for i in range(0, len(etr), BS):
            b = perm[i:i + BS]
            loss = nn.functional.cross_entropy(net(windows(Ftr, etr[b.numpy()])), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if Fva is not None:
            vl = float(ce(batches_logits(net, Fva, eva), yva).mean())
            hist.append(vl)
            if vl < best[0]:
                best = (vl, ep)
            elif ep - best[1] >= PAT:
                break
    return net, hist


def init_worker(path):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    z = np.load(path, allow_pickle=True)
    for k in z.files:
        _G[k] = z[k]
    if args.chosen:
        _G["chosen"] = json.load(open(args.chosen))["metrics"]["arms"]


def job_dev(j):
    h, arm, lr, wd, s = j
    net, hist = fit(arm, lr, wd, _G["Ftr"], _G[f"etr{h}"], _G[f"ytr{h}"], s, Fva=_G["Fva"], eva=_G[f"eva{h}"], yva=_G[f"yva{h}"])
    return j, hist


def job_test(j):
    h, arm, s = j
    c = _G["chosen"][str(h)][arm]["chosen"]
    lr, wd = c["cfg"]
    net, _ = fit(arm, lr, wd, _G["Ftr"], _G[f"etr{h}"], _G[f"ytr{h}"], s, epochs=c["epochs"])
    lg = batches_logits(net, _G["Fte"], _G[f"ete{h}"])
    yte = _G[f"yte{h}"]
    cl = _G[f"cte{h}"]
    ncl = int(cl.max()) + 1
    loss = ce(lg, yte).numpy().astype(np.float64)
    pred = lg.argmax(1).numpy()
    pu, pdn = lg[:, 2].numpy(), lg[:, 0].numpy()
    mv = yte != 1
    lp = torch.log_softmax(lg, dim=1).numpy().astype(np.float64)
    pf = np.exp(lp[:, 1])
    move_loss = -np.where(mv, np.log(np.clip(1 - pf, 1e-300, None)), lp[:, 1])
    l2 = lp[:, [0, 2]] - np.logaddexp(lp[:, 0], lp[:, 2])[:, None]
    dir_loss = np.where(mv, -l2[np.arange(len(yte)), (yte == 2).astype(int)], 0.0)
    rec = {"move_loss": np.bincount(cl, weights=move_loss, minlength=ncl).tolist(),
           "dir_loss": np.bincount(cl, weights=dir_loss, minlength=ncl).tolist(),
           "loss": np.bincount(cl, weights=loss, minlength=ncl).tolist(),
           "correct": np.bincount(cl, weights=(pred == yte).astype(float), minlength=ncl).tolist(),
           "dir_correct": np.bincount(cl[mv], weights=((pu > pdn)[mv] == (yte[mv] == 2)).astype(float), minlength=ncl).tolist()}
    if arm in ("AC", "AP", "AB"):
        ent, last4, pos = np.zeros(ncl), np.zeros(ncl), np.zeros((ncl, T))
        net.eval()
        ete = _G[f"ete{h}"]
        for i in range(0, len(ete), 16384):
            X = windows(_G["Fte"], ete[i:i + 16384])
            with torch.no_grad():
                w = net.weights(X).numpy().astype(np.float64)
            ci = cl[i:i + 16384]
            e = -(w * np.log(np.clip(w, 1e-30, None))).sum(1) / np.log(T)
            ent += np.bincount(ci, weights=e, minlength=ncl)
            last4 += np.bincount(ci, weights=w[:, -4:].sum(1), minlength=ncl)
            for t in range(T):
                pos[:, t] += np.bincount(ci, weights=w[:, t], minlength=ncl)
        rec.update({"ent": ent.tolist(), "last4": last4.tolist(), "pos": pos.tolist()})
    return h, arm, s, rec


if __name__ == "__main__":
    t0 = time.time()
    rng0 = np.random.default_rng(0)
    norm = norms()
    work = Path("cache/stage2c_work")
    work.mkdir(exist_ok=True, parents=True)
    out = {"horizons": {}}
    data = {}
    if args.stage == "dev":
        Ftr, _, _, _, _, _ = build(DEV_DAYS[:1], 1, norm, rng0)
        Fva, _, _, _, _, _ = build(DEV_DAYS[1:], 1, norm, rng0)
        data["Ftr"], data["Fva"] = Ftr, Fva
    else:
        Ftr, _, _, _, _, _ = build(DEV_DAYS, 1, norm, rng0)
        Fte, _, _, _, _, cid = build(TEST_DAYS, 1, norm, rng0)
        data["Ftr"], data["Fte"] = Ftr, Fte
    for h in args.horizons:
        hs = h // STRIDE
        if args.stage == "dev":
            F1, e1, y1, _, _, _ = build(DEV_DAYS[:1], hs, norm, rng0)
            F2, e2, y2, _, _, _ = build(DEV_DAYS[1:], hs, norm, rng0)
            assert len(F1) == len(data["Ftr"]) and len(F2) == len(data["Fva"])
            data.update({f"etr{h}": e1, f"ytr{h}": y1, f"eva{h}": e2, f"yva{h}": y2})
            out["horizons"][str(h)] = {"n_train": int(len(y1)), "n_val": int(len(y2)), "train_class": np.bincount(y1, minlength=3).tolist()}
        else:
            F1, e1, y1, _, _, _ = build(DEV_DAYS, hs, norm, rng0)
            F3, e3, y3, c3, t3, cid = build(TEST_DAYS, hs, norm, rng0)
            data.update({f"etr{h}": e1, f"ytr{h}": y1, f"ete{h}": e3, f"yte{h}": y3, f"cte{h}": c3, f"tte{h}": t3})
            out["horizons"][str(h)] = {"n_train": int(len(y1)), "n_test": int(len(y3)), "train_class": np.bincount(y1, minlength=3).tolist(),
                                       "test_class": np.bincount(y3, minlength=3).tolist(),
                                       "retained_move_frac_test": float((y3 != 1).mean())}
        print("built", h, out["horizons"][str(h)], round(time.time() - t0), flush=True)
    path = work / f"{args.stage}.npz"
    np.savez(path, **data)
    if args.stage == "dev":
        jobs = [(h, a, lr, wd, s) for h in args.horizons for a in ARMS for lr in LRS for wd in WDS for s in range(2)]
        res = {}
        with Pool(args.workers, initializer=init_worker, initargs=(path,)) as pool:
            for i, (j, hist) in enumerate(pool.imap_unordered(job_dev, jobs, 1), 1):
                res[j] = hist
                if i % 20 == 0 or i == len(jobs):
                    print(f"[dev] {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
                    if args.partial:
                        json.dump({str(k): v for k, v in res.items()}, open(args.partial, "w"))
        out["arms"] = {}
        for h in args.horizons:
            ytr = data[f"ytr{h}"]
            pri = np.bincount(ytr, minlength=3) / len(ytr)
            yva = data[f"yva{h}"]
            c0 = float(-np.log(pri[yva]).mean())
            out["horizons"][str(h)]["val_c0"] = c0
            out["arms"][str(h)] = {}
            for a in ARMS:
                cells = []
                for lr in LRS:
                    for wd in WDS:
                        vals = []
                        for s in range(2):
                            hist = res[(h, a, lr, wd, s)]
                            k = int(np.argmin(hist))
                            vals.append((hist[k], k + 1))
                        cells.append({"cfg": [lr, wd], "val_ce": float(np.mean([v[0] for v in vals])), "epochs": int(np.median([v[1] for v in vals]))})
                best = min(c["val_ce"] for c in cells)
                ties = sorted([c for c in cells if c["val_ce"] <= best + 1e-4], key=lambda c: (c["cfg"][0], -c["cfg"][1]))
                out["arms"][str(h)][a] = {"chosen": ties[0], "grid": cells}
                print(h, a, ties[0]["cfg"], ties[0]["epochs"], round(ties[0]["val_ce"], 5), "C0", round(c0, 5), flush=True)
    else:
        jobs = [(h, a, s) for h in args.horizons for a in ARMS for s in range(args.seeds)]
        res = []
        with Pool(args.workers, initializer=init_worker, initargs=(path,)) as pool:
            for i, r in enumerate(pool.imap_unordered(job_test, jobs, 1), 1):
                res.append(r)
                if i % 10 == 0 or i == len(jobs):
                    print(f"[test] {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        out["clusters"] = {k: v for k, v in cid.items()}
        out["cluster_tick"] = {}
        for h in args.horizons:
            yte, cl = data[f"yte{h}"], data[f"cte{h}"]
            ncl = len(cid)
            pri = np.bincount(data[f"ytr{h}"], minlength=3) / len(data[f"ytr{h}"])
            c0 = -np.log(pri[yte])
            mv = yte != 1
            pm = 1 - pri[1]
            c0_move = -np.where(mv, np.log(pm), np.log(1 - pm))
            pdir = pri[2] / (pri[0] + pri[2])
            c0_dir = np.where(mv, -np.where(yte == 2, np.log(pdir), np.log(1 - pdir)), 0.0)
            maj = int(np.argmax(pri))
            hh = {"n_by_cluster": np.bincount(cl, minlength=ncl).tolist(), "moves_by_cluster": np.bincount(cl[mv], minlength=ncl).tolist(),
                  "c0_loss": np.bincount(cl, weights=c0, minlength=ncl).tolist(),
                  "c0_move_loss": np.bincount(cl, weights=c0_move, minlength=ncl).tolist(),
                  "c0_dir_loss": np.bincount(cl, weights=c0_dir, minlength=ncl).tolist(),
                  "c0_correct": np.bincount(cl, weights=(yte == maj).astype(float), minlength=ncl).tolist(), "arms": {}}
            for a in ARMS:
                rr = [r[3] for r in res if r[0] == h and r[1] == a]
                hh["arms"][a] = {k: np.mean([x[k] for x in rr], axis=0).tolist() for k in rr[0]}
                hh["arms"][a]["seed_loss_total"] = [float(np.sum(x["loss"])) for x in rr]
            out["horizons"][str(h)].update(hh)
    cfg = {"stage": args.stage, "horizons": args.horizons, "seeds": args.seeds, "max_windows": args.max_windows, "arms": ARMS, "chosen": args.chosen}
    write_result(args.out, build_manifest(cfg, [0], time.time() - t0), out)
    print("done", round(time.time() - t0, 1), "s")
