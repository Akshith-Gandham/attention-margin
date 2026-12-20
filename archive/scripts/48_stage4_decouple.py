import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

_ap = argparse.ArgumentParser()
_ap.add_argument("--out", required=True)
_ap.add_argument("--partial", required=True)
_ap.add_argument("--workers", type=int, default=4)
_ap.add_argument("--boot", type=int, default=2000)
_ap.add_argument("--emb", default="cache/stage2a/npy")
_ap.add_argument("--only", default="")
args = _ap.parse_args()

_saved = sys.argv
sys.argv = ["46", "--emb", args.emb, "--boot", str(args.boot), "--out", "unused"]
_spec = importlib.util.spec_from_file_location("s46", Path(__file__).with_name("46_stage4_diagnose.py"))
s46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s46)
sys.argv = _saved

K = 64


class Split2(s46.Split):
    def __init__(self, enc, ds, sp, cond, w, mu, sd, seed, nsub=0):
        super().__init__(enc, ds, sp, K, "pool", mu, sd, None, seed, nsub)
        self.cond = cond
        self.w = torch.from_numpy(w.astype(np.float32))
        self.dist2 = np.random.default_rng(seed + 1000).integers(0, len(self.pool), size=self.dist.shape)

    def _dx(self, di):
        return (torch.from_numpy(np.asarray(self.pool[di])).float() - self.mu) / self.sd

    def batch(self, idx):
        ii = np.sort(np.asarray(idx))
        src = self.sel[ii]
        X = torch.from_numpy(np.asarray(self.X[src])).float()
        M = torch.from_numpy(np.asarray(self.M[src]))
        X = ((X - self.mu) / self.sd) * M.unsqueeze(2)
        Dx = self._dx(np.sort(self.dist[ii], axis=1))
        a = (Dx @ self.w).unsqueeze(-1)
        Dx = Dx - a * self.w
        if self.cond == "shufw":
            Dx = Dx + (self._dx(np.sort(self.dist2[ii], axis=1)) @ self.w).unsqueeze(-1) * self.w
        X = torch.cat([X, Dx], 1)
        M = torch.cat([M, torch.ones(len(ii), K, dtype=torch.bool)], 1)
        return X, M, ii


def ridge_w(enc, ds, mu, sd, nsub):
    tr = s46.Split(enc, ds, "train", 0, "pool", mu, sd, None, 1, nsub)
    n = len(tr.y)
    Xm = []
    for lo in range(0, n, 512):
        X, M, _ = tr.batch(np.arange(lo, min(lo + 512, n)))
        Xm.append(((X * M.unsqueeze(2)).sum(1) / M.sum(1, keepdim=True).clamp(min=1)).numpy())
    Xm = np.concatenate(Xm)
    w = np.linalg.solve(Xm.T @ Xm + np.eye(Xm.shape[1]), Xm.T @ tr.y.astype(np.float64))
    return w / np.linalg.norm(w)


def foreign_frac(tr):
    n = len(tr.y)
    cnt = 0
    for lo in range(0, n, 512):
        X, M, ii = tr.batch(np.arange(lo, min(lo + 512, n)))
        s = (X @ tr.w) * torch.from_numpy(tr.y[ii]).unsqueeze(1)
        s = s.masked_fill(~M, -1e9)
        cnt += int((s.argmax(1) >= (X.shape[1] - K)).sum())
    return cnt / n


def job(j):
    torch.set_num_threads(2)
    t0 = time.time()
    enc, ds, nsub, cond = j
    mu, sd = s46.moments(enc, ds)
    w = ridge_w(enc, ds, mu, sd, nsub)
    tr = Split2(enc, ds, "train", cond, w, mu, sd, 1, nsub)
    va = Split2(enc, ds, "dev", cond, w, mu, sd, 2)
    p1, l1, v1 = s46.run_arm("M1", tr, va)
    p2, l2, v2 = s46.run_arm("M2", tr, va)
    gap = v1 - v2
    rng = np.random.default_rng(0)
    bm = gap[rng.integers(0, len(gap), size=(args.boot, len(gap)))].mean(1)
    pool = np.asarray(tr.pool[:: max(1, len(tr.pool) // 60000)]).astype(np.float32)
    z = (pool - mu) / sd
    share = float(((z @ w.astype(np.float32)) ** 2).mean() / (z**2).sum(1).mean())
    out = {"ll_M1": l1, "ll_M2": l2, "cfg_M1": list(p1), "cfg_M2": list(p2), "gap": float(gap.mean()),
           "ci_low": float(np.quantile(bm, 0.005)), "ci_high": float(np.quantile(bm, 0.995)), "ntrain": int(len(tr.y)), "ndev": int(len(va.y)),
           "foreign_frac": foreign_frac(tr), "w_var_share": share, "secs": time.time() - t0}
    return "|".join(str(x) for x in ("C", enc, ds, K, cond, nsub)), out


if __name__ == "__main__":
    from attnmargin.manifest import build_manifest, write_result

    t0 = time.time()
    jobs = [(e, d, ns, c) for e, d, ns in (("E1", "sst2", 2692), ("E1", "fpb", 0), ("E1", "tfn", 0), ("E2", "fpb", 0), ("E2", "tfn", 0)) for c in ("orth", "shufw")]
    if args.only:
        jobs = [j for j in jobs if j[1] in args.only.split(",")]
    key = hashlib.sha256(json.dumps({"jobs": jobs, "boot": args.boot, "v": 1}).encode()).hexdigest()[:12]
    part = Path(args.partial)
    done = {}
    if part.exists():
        pj = json.loads(part.read_text())
        if pj.get("key") == key:
            done = pj["units"]
            print(f"resume: {len(done)} jobs already done", flush=True)
    todo = [j for j in jobs if "|".join(str(x) for x in ("C", j[0], j[1], K, j[3], j[2])) not in done]
    tot = len(jobs)
    n0 = len(done)
    with Pool(args.workers) as pool:
        for k, (name, res) in enumerate(pool.imap_unordered(job, todo, 1), 1):
            done[name] = res
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps({"key": key, "units": done}))
            os.replace(tmp, part)
            el = time.time() - t0
            print(f"[decouple] {n0 + k}/{tot} {name} job {res['secs']:.0f}s elapsed {el:.0f}s", {a: round(b, 4) for a, b in res.items() if a in ("gap", "ci_low", "ci_high", "foreign_frac", "w_var_share")}, flush=True)
    if len(done) == tot:
        write_result(args.out, build_manifest({"jobs": [list(j) for j in jobs], "boot": args.boot}, [0], time.time() - t0), {"cells": done})
        print("done", round(time.time() - t0), "s", flush=True)
    else:
        print("incomplete", len(done), tot, flush=True)
