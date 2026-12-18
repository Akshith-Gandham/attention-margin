import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import hashlib
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm as _norm, spearmanr

from attnmargin.manifest import build_manifest, write_result
from attnmargin.returns import load_split
from attnmargin.svm import constraint_matrix, is_feasible

ap = argparse.ArgumentParser(description="Stage 2B R2b vs Section 6 LayerNorm/Pareto reconciliation")
ap.add_argument("--data", default="data/prices")
ap.add_argument("--manifest", default="data/MANIFEST.json")
ap.add_argument("--T", type=int, default=20)
ap.add_argument("--batches", type=int, default=4000)
ap.add_argument("--nbs", type=int, nargs="+", default=[2, 3, 4, 6])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--out", default="results/checks/stage2b_reconcile.json")
args = ap.parse_args()
D = 5
_G: dict = {}


def wilson(c: int, total: int, z: float = 2.576) -> dict:
    ph = c / total
    den = 1 + z * z / total
    ce = (ph + z * z / (2 * total)) / den
    hw = z * math.sqrt(ph * (1 - ph) / total + z * z / (4 * total * total)) / den
    return {"frac": ph, "wilson99_low": ce - hw, "wilson99_high": ce + hw}


def diff_ci(c1: int, c2: int, total: int, z: float = 2.576) -> dict:
    p1, p2 = c1 / total, c2 / total
    se = math.sqrt(p1 * (1 - p1) / total + p2 * (1 - p2) / total)
    return {"diff": p1 - p2, "ci99_low": p1 - p2 - z * se, "ci99_high": p1 - p2 + z * se}


def layernorm(X: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(nrm, 1e-12)


def feas(X: np.ndarray, y: np.ndarray) -> int:
    opt = np.argmax(y[:, None] * X[..., 0], axis=1)
    return int(is_feasible(constraint_matrix(X, opt)))


def measure_opt_geometry(X: np.ndarray, rng: np.random.Generator, T: int, n_win: int = 5000) -> dict:
    idx = rng.choice(len(X), min(n_win, len(X)), replace=False)
    Xs = X[idx]
    ys = rng.choice([-1.0, 1.0], len(Xs))
    opt = np.argmax(ys[:, None] * Xs[..., 0], axis=1)
    rows = np.arange(len(Xs))
    norms = np.linalg.norm(Xs, axis=-1)
    opt_norms = norms[rows, opt]
    med_win_norm = np.median(norms, axis=1)

    flat = Xs.reshape(-1, D)
    U = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    sub = U[rng.choice(len(U), min(2000, len(U)), replace=False)]
    cs = sub @ sub.T
    mean_cos = float(cs[~np.eye(len(sub), dtype=bool)].mean())

    X_ln = layernorm(Xs)
    opt_shift = (Xs[rows, opt] - Xs.mean(axis=1)).mean(axis=0)
    opt_ln_shift = (X_ln[rows, opt] - X_ln.mean(axis=1)).mean(axis=0)
    abs_r = np.abs(flat[:, 0])
    sp = [float(spearmanr(abs_r, flat[:, j]).statistic) for j in range(1, D)]
    return {
        "mean_norm": float(norms.mean()),
        "norm_cv": float(norms.std() / norms.mean()),
        "opt_norm_over_win_med": float(np.median(opt_norms / med_win_norm)),
        "mean_pairwise_cos": mean_cos,
        "opt_shift_cols1_4": [round(float(x), 4) for x in opt_shift[1:]],
        "opt_ln_shift_cols1_4": [round(float(x), 4) for x in opt_ln_shift[1:]],
        "spearman_abs_r_cols1_4": [round(x, 4) for x in sp],
    }


def _shuffle_unsigned(X: np.ndarray, rng: np.random.Generator, T: int) -> np.ndarray:
    Y = X.copy()
    for i in range(len(Y)):
        perm = rng.permutation(T)
        Y[i][:, [1, 4]] = X[i][perm][:, [1, 4]]
    return Y


def _init_worker(Xte, yte, Xrg, cov, rho1, rho4, T):
    _G.update(Xte=Xte, yte=yte, Xrg=Xrg, cov=cov, rho1=rho1, rho4=rho4, T=T)


def _eval_chunk(job):
    nb, start_idx, end_idx, base_seed = job
    Xte, yte, Xrg, cov = _G["Xte"], _G["yte"], _G["Xrg"], _G["cov"]
    rho1, rho4, T = _G["rho1"], _G["rho4"], _G["T"]
    rng = np.random.default_rng(base_seed + start_idx)
    keys = [
        "real_full", "ln_real_full",
        "real_rank_gauss", "ln_real_rank_gauss",
        "real_shuffle_unsigned", "ln_real_shuffle_unsigned",
        "real_matched_cov", "ln_real_matched_cov",
        "iid_gauss", "ln_iid_gauss",
        "pareto2_script20", "ln_pareto2_script20",
        "pareto2_demeaned", "ln_pareto2_demeaned",
        "pareto2_symmetric", "ln_pareto2_symmetric",
        "t_df3", "ln_t_df3",
        "gauss_absr_copula", "ln_gauss_absr_copula",
    ]
    cnt = {k: 0 for k in keys}
    c_zero = math.sqrt(2.0 / math.pi)
    v_zero = math.sqrt(1.0 - 2.0 / math.pi)
    for _ in range(end_idx - start_idx):
        ii = rng.choice(len(yte), nb, replace=False)
        Xb, yb, Xrg_b = Xte[ii], yte[ii], Xrg[ii]
        Xsh_b = _shuffle_unsigned(Xb, rng, T)
        Xmc_b = rng.multivariate_normal(np.zeros(D), cov, size=(nb, T))
        ymc = rng.choice([-1.0, 1.0], nb)
        Xiid = rng.standard_normal((nb, T, D))
        yiid = rng.choice([-1.0, 1.0], nb)

        u = rng.random((nb, T, D))
        p_raw = (1.0 - u) ** (-0.5)
        Xp_s20 = p_raw - math.sqrt(2.0)
        Xp_dm = p_raw - 2.0
        Xp_sym = rng.choice([-1.0, 1.0], size=(nb, T, D)) * p_raw
        yp = rng.choice([-1.0, 1.0], nb)

        Xt3 = rng.standard_normal((nb, T, D)) / np.sqrt(rng.chisquare(3.0, size=(nb, T, D)) / 3.0)
        yt3 = rng.choice([-1.0, 1.0], nb)

        Xc = rng.standard_normal((nb, T, D))
        z_abs = (np.abs(Xc[..., 0]) - c_zero) / v_zero
        Xc[..., 1] = rho1 * z_abs + math.sqrt(max(1.0 - rho1 * rho1, 0.0)) * Xc[..., 1]
        Xc[..., 4] = rho4 * z_abs + math.sqrt(max(1.0 - rho4 * rho4, 0.0)) * Xc[..., 4]
        yc = rng.choice([-1.0, 1.0], nb)

        for name, Xarr, yarr in (
            ("real_full", Xb, yb),
            ("real_rank_gauss", Xrg_b, yb),
            ("real_shuffle_unsigned", Xsh_b, yb),
            ("real_matched_cov", Xmc_b, ymc),
            ("iid_gauss", Xiid, yiid),
            ("pareto2_script20", Xp_s20, yp),
            ("pareto2_demeaned", Xp_dm, yp),
            ("pareto2_symmetric", Xp_sym, yp),
            ("t_df3", Xt3, yt3),
            ("gauss_absr_copula", Xc, yc),
        ):
            cnt[name] += feas(Xarr, yarr)
            cnt[f"ln_{name}"] += feas(layernorm(Xarr), yarr)
    return nb, cnt


if __name__ == "__main__":
    t0 = time.time()
    man = json.load(open(args.manifest))
    data_sha = hashlib.sha256(open(args.manifest, "rb").read()).hexdigest()
    T = args.T
    X_all, y_all, d_all = load_split(man["test"], Path(args.data), T)
    m_tr = (d_all >= pd.Timestamp("2010-01-01")) & (d_all <= pd.Timestamp("2018-12-31"))
    m_te = (d_all >= pd.Timestamp("2019-01-01")) & (d_all <= pd.Timestamp("2024-12-30"))
    mu = X_all[m_tr].reshape(-1, D).mean(0)
    sd = X_all[m_tr].reshape(-1, D).std(0)
    Xte = (X_all[m_te] - mu) / sd
    yte = y_all[m_te]
    flat = Xte.reshape(-1, D)
    cov = np.cov(flat.T)
    ranks = [np.sort(flat[:, j]) for j in range(D)]
    Xrg = np.empty_like(Xte)
    for j in range(D):
        r = np.searchsorted(ranks[j], Xte[..., j], side="left") + 0.5
        Xrg[..., j] = _norm.ppf(r / (len(ranks[j]) + 1))

    rng_g = np.random.default_rng(args.seed + 123)
    geom_real = measure_opt_geometry(Xte, rng_g, T)
    r1 = max(geom_real["spearman_abs_r_cols1_4"][0], 0.0)
    r4 = max(geom_real["spearman_abs_r_cols1_4"][3], 0.0)
    n_s = 5000
    Xc_syn = rng_g.standard_normal((n_s, T, D))
    z_abs = (np.abs(Xc_syn[..., 0]) - math.sqrt(2.0 / math.pi)) / math.sqrt(1.0 - 2.0 / math.pi)
    Xc_syn[..., 1] = r1 * z_abs + math.sqrt(1.0 - r1 * r1) * Xc_syn[..., 1]
    Xc_syn[..., 4] = r4 * z_abs + math.sqrt(1.0 - r4 * r4) * Xc_syn[..., 4]
    geom = {
        "real_full": geom_real,
        "real_rank_gauss": measure_opt_geometry(Xrg, rng_g, T),
        "real_shuffle_unsigned": measure_opt_geometry(_shuffle_unsigned(Xte[:5000].copy(), rng_g, T), rng_g, T),
        "pareto2_script20": measure_opt_geometry((1.0 - rng_g.random((n_s, T, D))) ** (-0.5) - math.sqrt(2.0), rng_g, T),
        "pareto2_demeaned": measure_opt_geometry((1.0 - rng_g.random((n_s, T, D))) ** (-0.5) - 2.0, rng_g, T),
        "pareto2_symmetric": measure_opt_geometry(rng_g.choice([-1.0, 1.0], (n_s, T, D)) * ((1.0 - rng_g.random((n_s, T, D))) ** (-0.5)), rng_g, T),
        "t_df3": measure_opt_geometry(rng_g.standard_normal((n_s, T, D)) / np.sqrt(rng_g.chisquare(3.0, (n_s, T, D)) / 3.0), rng_g, T),
        "gauss_absr_copula": measure_opt_geometry(Xc_syn, rng_g, T),
    }

    jobs = [(nb, s, min(s + 250, args.batches), 100_000 * nb + args.seed)
            for nb in args.nbs for s in range(0, args.batches, 250)]
    with Pool(args.workers, initializer=_init_worker, initargs=(Xte, yte, Xrg, cov, r1, r4, T)) as pool:
        res = pool.map(_eval_chunk, jobs)
    agg = {nb: {} for nb in args.nbs}
    for nb, cnt in res:
        for k, v in cnt.items():
            agg[nb][k] = agg[nb].get(k, 0) + v

    B = args.batches
    metrics = {"n_test_windows": int(len(yte)), "batches": B, "geometry": geom, "by_nb": {}}
    for nb in args.nbs:
        c = agg[nb]
        g_raw, g_ln = c["iid_gauss"], c["ln_iid_gauss"]
        by_cond = {}
        for k, val in c.items():
            ref = g_ln if k.startswith("ln_") else g_raw
            by_cond[k] = {**wilson(val, B), "excess_vs_same_norm_iid": diff_ci(val, ref, B),
                          "excess_vs_raw_iid": diff_ci(val, g_raw, B)}
        metrics["by_nb"][f"nb{nb}"] = by_cond
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    write_result(args.out, build_manifest(cfg, [args.seed], time.time() - t0, data_sha256=data_sha), metrics)
    print(f"done {time.time() - t0:.1f} s")
