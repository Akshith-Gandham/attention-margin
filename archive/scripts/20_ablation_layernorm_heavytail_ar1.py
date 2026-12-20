#!/usr/bin/env python3
"""
LayerNorm / Heavy-tail / AR(1) Universality Ablation
=======================================================
NOTE (2026-12-15): Superseded for Stage 2B mechanism attribution by
`scripts/22_check_r2b.py` (`results/checks/r2b.json`) and
`scripts/25_reconcile_stage2b_layernorm_copula.py` (`results/checks/stage2b_reconcile.json`).
Specifically, `heavy_tail_pareto_tokens` below subtracts the median (`mean = +0.586`)
from one-sided Pareto draws rather than symmetrizing, which produced spurious directional
asymmetry; symmetric Pareto(alpha=2) yields zero excess. See `docs/THEORY_NOTES.md` Sec. 6.

Tests the feasibility of Att-SVM on small batches under:
1. Gaussian null (baseline from AMENDMENT 9 formula)
2. LayerNorm: per-token L2 normalization (x_t <- x_t / ||x_t||)
3. Heavy-tail: Student's t (df=3,5) and Pareto (alpha=2,3) marginals
4. AR(1): autoregressive token structure with rho in {0.3, 0.6, 0.9}
5. Combinations: LayerNorm + heavy-tail, LayerNorm + AR(1), AR(1) + heavy-tail

Uses the same R2 framework as Stage 2B: 400 random batches per n_b,
n_b in {1, 2, 3, 4, 6}, 99% Wilson intervals.

Geometric interpretation:
- Att-SVM feasibility requires a direction p that separates the target token
- LayerNorm projects tokens onto the unit sphere, reducing angular spread
  and making tokens more "similar" -> harder to separate -> LOWER feasibility
- Heavy-tail increases norm variability -> some tokens are outliers in norm ->
  easier to separate by aligning with outlier directions -> HIGHER feasibility
- AR(1) induces token correlation -> reduces effective dimension ->
  but also creates structured outliers depending on rho

Key finding for practitioners: QK-Norm/LayerNorm in attention projects keys
onto the unit sphere, which GEOMETRICALLY REDUCES the selectability of tokens
by making the token cloud more isotropic on the sphere. This is why QK-Norm
helps with heavy-tailed data (like returns): it counteracts the feasibility
excess from heavy tails that would otherwise cause spurious selection.
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import linprog

from attnmargin.manifest import build_manifest, write_result
from attnmargin.svm import constraint_matrix, is_feasible


# ---------------------------------------------------------------------------
# Token generators (vectorized where possible)
# ---------------------------------------------------------------------------

V = np.zeros(5)
V[0] = 1.0  # head on return feature (matches Stage 2B)


def gaussian_tokens(n: int, T: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Standard Gaussian baseline."""
    return rng.standard_normal((n, T, d))


def layernorm_tokens(n: int, T: int, d: int, rng: np.random.Generator,
                     base_gen: Callable) -> np.ndarray:
    """Apply LayerNorm (per-token L2 normalization) to base generator output."""
    X = base_gen(n, T, d, rng)
    norms = np.linalg.norm(X, axis=2, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return X / norms


def heavy_tail_t_tokens(n: int, T: int, d: int, rng: np.random.Generator,
                        df: float = 3.0) -> np.ndarray:
    """Student's t-distribution with given degrees of freedom (vectorized)."""
    Z = rng.standard_normal((n, T, d))
    chi2 = rng.chisquare(df, size=(n, T, d))
    return Z / np.sqrt(chi2 / df)


def heavy_tail_pareto_tokens(n: int, T: int, d: int, rng: np.random.Generator,
                             alpha: float = 2.0) -> np.ndarray:
    """Pareto distribution (power law) with given alpha, centered and scaled."""
    u = rng.random((n, T, d))
    x = (1 - u) ** (-1.0 / alpha)
    if alpha > 2:
        mean = alpha / (alpha - 1)
        var = alpha / ((alpha - 1) ** 2 * (alpha - 2))
        x = (x - mean) / np.sqrt(var)
    else:
        x = x - np.median(x)
    return x


def ar1_tokens(n: int, T: int, d: int, rng: np.random.Generator,
               rho: float = 0.5) -> np.ndarray:
    """AR(1) process along token dimension (vectorized across samples and dims)."""
    X = np.zeros((n, T, d))
    X[:, 0, :] = rng.standard_normal((n, d))
    sqrt_1mr2 = np.sqrt(1 - rho**2)
    for t in range(1, T):
        X[:, t, :] = rho * X[:, t-1, :] + sqrt_1mr2 * rng.standard_normal((n, d))
    return X


def ar1_heavy_tail_tokens(n: int, T: int, d: int, rng: np.random.Generator,
                          rho: float = 0.5, df: float = 3.0) -> np.ndarray:
    """AR(1) with heavy-tailed innovations."""
    X = np.zeros((n, T, d))
    Z = rng.standard_normal((n, T, d))
    chi2 = rng.chisquare(df, size=(n, T, d))
    eps = Z / np.sqrt(chi2 / df)
    X[:, 0, :] = eps[:, 0, :]
    sqrt_1mr2 = np.sqrt(1 - rho**2)
    for t in range(1, T):
        X[:, t, :] = rho * X[:, t-1, :] + sqrt_1mr2 * eps[:, t, :]
    return X


# Registry of all token generators to test
# Ordered by: baseline, single-factor ablations, combinations
GENERATORS = {
    # Baseline
    "gaussian": gaussian_tokens,
    
    # Single factor: LayerNorm
    "layernorm_gaussian": lambda n, T, d, rng: layernorm_tokens(n, T, d, rng, gaussian_tokens),
    
    # Single factor: Heavy-tail
    "t_df3": lambda n, T, d, rng: heavy_tail_t_tokens(n, T, d, rng, df=3.0),
    "t_df5": lambda n, T, d, rng: heavy_tail_t_tokens(n, T, d, rng, df=5.0),
    "pareto_alpha2": lambda n, T, d, rng: heavy_tail_pareto_tokens(n, T, d, rng, alpha=2.0),
    "pareto_alpha3": lambda n, T, d, rng: heavy_tail_pareto_tokens(n, T, d, rng, alpha=3.0),
    
    # Single factor: AR(1)
    "ar1_rho03": lambda n, T, d, rng: ar1_tokens(n, T, d, rng, rho=0.3),
    "ar1_rho06": lambda n, T, d, rng: ar1_tokens(n, T, d, rng, rho=0.6),
    "ar1_rho09": lambda n, T, d, rng: ar1_tokens(n, T, d, rng, rho=0.9),
    
    # Two-factor combinations
    "ar1_rho06_t_df3": lambda n, T, d, rng: ar1_heavy_tail_tokens(n, T, d, rng, rho=0.6, df=3.0),
    "ar1_rho09_t_df3": lambda n, T, d, rng: ar1_heavy_tail_tokens(n, T, d, rng, rho=0.9, df=3.0),
    "layernorm_t_df3": lambda n, T, d, rng: layernorm_tokens(n, T, d, rng,
        lambda n, T, d, rng: heavy_tail_t_tokens(n, T, d, rng, df=3.0)),
    "layernorm_pareto_alpha2": lambda n, T, d, rng: layernorm_tokens(n, T, d, rng,
        lambda n, T, d, rng: heavy_tail_pareto_tokens(n, T, d, rng, alpha=2.0)),
    "layernorm_ar1_rho06": lambda n, T, d, rng: layernorm_tokens(n, T, d, rng,
        lambda n, T, d, rng: ar1_tokens(n, T, d, rng, rho=0.6)),
    "layernorm_ar1_rho09": lambda n, T, d, rng: layernorm_tokens(n, T, d, rng,
        lambda n, T, d, rng: ar1_tokens(n, T, d, rng, rho=0.9)),
    
    # Three-factor combination (matches real data structure most closely)
    "layernorm_ar1_rho06_t_df3": lambda n, T, d, rng: layernorm_tokens(n, T, d, rng,
        lambda n, T, d, rng: ar1_heavy_tail_tokens(n, T, d, rng, rho=0.6, df=3.0)),
}


# ---------------------------------------------------------------------------
# Feasibility evaluation (same as Stage 2B R2)
# ---------------------------------------------------------------------------

def score_argmax(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """opt = argmax_t y_i * (X @ V)_t"""
    scores = y[:, None] * (X @ V)
    return np.argmax(scores, axis=1).astype(np.int64)


def eval_feasibility(generator: Callable, n_b: int, T: int, D: int,
                     rng: np.random.Generator, B: int = 400) -> dict:
    """
    Evaluate Att-SVM feasibility fraction for a generator.
    Returns dict with frac, wilson99_low, wilson99_high.
    """
    fr = 0
    for _ in range(B):
        Xb = generator(n_b, T, D, rng)
        yb = rng.choice([-1.0, 1.0], n_b)
        opt = score_argmax(Xb, yb)
        if is_feasible(constraint_matrix(Xb, opt)):
            fr += 1

    ph = fr / B
    z = 2.576  # 99% Wilson
    den = 1 + z * z / B
    ce = (ph + z * z / (2 * B)) / den
    hw = z * math.sqrt(ph * (1 - ph) / B + z * z / (4 * B * B)) / den
    return {"frac": ph, "wilson99_low": ce - hw, "wilson99_high": ce + hw}


def compute_excess(gen_results: dict, gauss_results: dict, nbs: tuple) -> dict:
    """Compute excess over Gaussian baseline for each n_b."""
    excess = {}
    for n_b in nbs:
        key = str(n_b)
        excess[key] = gen_results[key]["frac"] - gauss_results[key]["frac"]
    return excess


# ---------------------------------------------------------------------------
# Geometric analysis helpers
# ---------------------------------------------------------------------------

def analyze_token_geometry(generator: Callable, n: int, T: int, D: int,
                           rng: np.random.Generator, n_samples: int = 1000) -> dict:
    """
    Analyze geometric properties of token clouds:
    - Mean/median/max token norm
    - Angular spread (mean pairwise cosine similarity)
    - Norm heterogeneity (CV of norms)
    - Effective rank (from covariance spectrum)
    """
    norms_list = []
    cosines_list = []
    all_tokens = []
    
    for _ in range(n_samples):
        X = generator(n, T, D, rng)
        all_tokens.append(X.reshape(-1, D))
        # Token norms
        norms = np.linalg.norm(X, axis=2).ravel()
        norms_list.append(norms)
        # Pairwise cosine similarities (sample subset for speed)
        flat = X.reshape(-1, D)
        if len(flat) > 50:
            idx = rng.choice(len(flat), 50, replace=False)
            flat = flat[idx]
        # Cosine similarity matrix
        norms_flat = np.linalg.norm(flat, axis=1, keepdims=True)
        norms_flat = np.maximum(norms_flat, 1e-12)
        normalized = flat / norms_flat
        cos_sim = normalized @ normalized.T
        # Off-diagonal elements
        mask = ~np.eye(len(flat), dtype=bool)
        cosines_list.append(cos_sim[mask])
    
    all_norms = np.concatenate(norms_list)
    all_cosines = np.concatenate(cosines_list)
    all_tokens = np.concatenate(all_tokens, axis=0)
    
    # Covariance spectrum for effective rank
    cov = all_tokens.T @ all_tokens / len(all_tokens)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0)
    total_var = eigvals.sum()
    effective_rank = (total_var ** 2) / (eigvals ** 2).sum() if total_var > 0 else D
    
    return {
        "mean_norm": float(all_norms.mean()),
        "median_norm": float(np.median(all_norms)),
        "max_norm": float(all_norms.max()),
        "norm_cv": float(all_norms.std() / all_norms.mean()) if all_norms.mean() > 0 else 0,
        "mean_cosine": float(all_cosines.mean()),
        "std_cosine": float(all_cosines.std()),
        "effective_rank": float(effective_rank),
        "condition_number": float(eigvals[-1] / eigvals[0]) if eigvals[0] > 0 else float('inf'),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="LayerNorm/Heavy-tail/AR(1) Universality Ablation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument("--T", type=int, default=20, help="Context length (Stage 2B default)")
    ap.add_argument("--D", type=int, default=5, help="Token dimension (Stage 2B default)")
    ap.add_argument("--B", type=int, default=400, help="Batches per n_b")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="Random seeds for replication")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--generators", nargs="+", default=list(GENERATORS.keys()),
                    help="Generators to test (default: all)")
    ap.add_argument("--analyze-geometry", action="store_true",
                    help="Compute geometric properties of token clouds")
    ap.add_argument("--quick", action="store_true",
                    help="Quick mode: fewer seeds, fewer generators")
    args = ap.parse_args()

    if args.quick:
        args.seeds = [0]
        args.generators = ["gaussian", "layernorm_gaussian", "pareto_alpha2", 
                           "ar1_rho09", "ar1_rho06_t_df3", "layernorm_ar1_rho06_t_df3"]
        args.B = 100

    t0 = time.time()
    nbs = (1, 2, 3, 4, 6)

    all_results = {"config": vars(args), "seeds": {}}
    all_geometry = {}

    for seed in args.seeds:
        print(f"\n{'='*60}")
        print(f"SEED {seed}")
        print(f"{'='*60}")
        rng = np.random.default_rng(seed)
        seed_results = {}
        seed_geometry = {}

        for gen_name in args.generators:
            if gen_name not in GENERATORS:
                print(f"WARNING: Unknown generator '{gen_name}', skipping")
                continue

            generator = GENERATORS[gen_name]
            print(f"\n--- {gen_name} ---")
            gen_results = {}

            for n_b in nbs:
                res = eval_feasibility(generator, n_b, args.T, args.D, rng, args.B)
                gen_results[str(n_b)] = res
                print(f"  n_b={n_b}: frac={res['frac']:.4f} "
                      f"[{res['wilson99_low']:.4f}, {res['wilson99_high']:.4f}]")

            seed_results[gen_name] = gen_results

            # Geometry analysis
            if args.analyze_geometry:
                print(f"  Analyzing geometry...")
                geom = analyze_token_geometry(generator, 100, args.T, args.D, rng)
                seed_geometry[gen_name] = geom
                print(f"    mean_norm={geom['mean_norm']:.3f}, cv={geom['norm_cv']:.3f}, "
                      f"mean_cos={geom['mean_cosine']:.3f}, eff_rank={geom['effective_rank']:.1f}")

        # Compute excess over Gaussian for this seed
        if "gaussian" in seed_results:
            gauss = seed_results["gaussian"]
            print(f"\n--- Excess over Gaussian (seed {seed}) ---")
            for gen_name in args.generators:
                if gen_name == "gaussian" or gen_name not in seed_results:
                    continue
                excess = compute_excess(seed_results[gen_name], gauss, nbs)
                seed_results[gen_name]["excess_over_gaussian"] = excess
                # Print key n_b values
                for n_b in (3, 4, 6):
                    key = str(n_b)
                    if key in excess:
                        print(f"  {gen_name} n_b={n_b}: {excess[key]:+.4f}")

        all_results["seeds"][str(seed)] = seed_results
        if args.analyze_geometry:
            all_geometry[str(seed)] = seed_geometry

    # Aggregate across seeds
    print(f"\n{'='*60}")
    print("AGGREGATED RESULTS (median across seeds)")
    print(f"{'='*60}")

    aggregated = {}
    for gen_name in args.generators:
        if gen_name not in GENERATORS:
            continue
        gen_agg = {}
        for n_b in nbs:
            key = str(n_b)
            fracs = [all_results["seeds"][str(s)][gen_name][key]["frac"] 
                     for s in args.seeds if gen_name in all_results["seeds"][str(s)]]
            if not fracs:
                continue
            gen_agg[key] = {
                "frac_median": float(np.median(fracs)),
                "frac_mean": float(np.mean(fracs)),
                "frac_std": float(np.std(fracs)),
                "frac_min": float(np.min(fracs)),
                "frac_max": float(np.max(fracs)),
            }
        aggregated[gen_name] = gen_agg

    # Aggregate excess over Gaussian
    if "gaussian" in aggregated:
        print("\n--- Median Excess over Gaussian ---")
        for gen_name in args.generators:
            if gen_name == "gaussian" or gen_name not in aggregated:
                continue
            gauss_median = {k: v["frac_median"] for k, v in aggregated["gaussian"].items()}
            print(f"\n{gen_name}:")
            for n_b in (3, 4, 6):
                key = str(n_b)
                if key in aggregated[gen_name] and key in gauss_median:
                    excess = aggregated[gen_name][key]["frac_median"] - gauss_median[key]
                    print(f"  n_b={n_b}: {excess:+.4f}")

    # Aggregate geometry
    aggregated_geometry = {}
    if args.analyze_geometry:
        for gen_name in args.generators:
            if gen_name not in GENERATORS:
                continue
            geom_keys = all_geometry[str(args.seeds[0])][gen_name].keys()
            geom_agg = {}
            for key in geom_keys:
                vals = [all_geometry[str(s)][gen_name][key] for s in args.seeds 
                        if gen_name in all_geometry[str(s)]]
                geom_agg[key] = {
                    "median": float(np.median(vals)),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
            aggregated_geometry[gen_name] = geom_agg

    # Prepare final output
    out = {
        "config": vars(args),
        "stage2b_reference": {
            "real_minus_gaussian": {"3": 0.070, "4": 0.093, "6": 0.037},
            "real_minus_permuted": {"3": -0.003, "4": 0.005, "6": 0.005},
            "note": "From HYPOTHESES.md RESULTS 4: real=[0.395,0.245,0.077], gauss=[0.325,0.152,0.040], perm=[0.398,0.240,0.072]"
        },
        "seeds": all_results["seeds"],
        "aggregated": aggregated,
    }
    if args.analyze_geometry:
        out["geometry"] = aggregated_geometry

    # Manifest and save
    config_sha = hashlib.sha256(json.dumps(vars(args), sort_keys=True).encode()).hexdigest()
    manifest = build_manifest(vars(args), args.seeds, time.time() - t0, data_sha256=config_sha)
    write_result(args.out, manifest, out)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {args.out}")

    # Print summary table for paper/readme
    print("\n" + "="*70)
    print("SUMMARY TABLE: Median excess over Gaussian at n_b=3,4,6")
    print("="*70)
    print(f"{'Generator':<30} {'n_b=3':>8} {'n_b=4':>8} {'n_b=6':>8} {'Matches Stage 2B?'}")
    print("-"*70)
    if "gaussian" in aggregated:
        gauss_median = {k: v["frac_median"] for k, v in aggregated["gaussian"].items()}
        for gen_name in args.generators:
            if gen_name == "gaussian" or gen_name not in aggregated:
                continue
            row = f"{gen_name:<30}"
            match = "No"
            for n_b in (3, 4, 6):
                key = str(n_b)
                if key in aggregated[gen_name] and key in gauss_median:
                    excess = aggregated[gen_name][key]["frac_median"] - gauss_median[key]
                    row += f" {excess:+.4f}"
                    # Check if close to Stage 2B (+0.07, +0.093, +0.037)
                    if abs(excess - 0.07) < 0.03 and n_b == 3:
                        match = "Yes (n_b=3)"
                    elif abs(excess - 0.093) < 0.03 and n_b == 4:
                        match = "Yes (n_b=4)"
                    elif abs(excess - 0.037) < 0.03 and n_b == 6:
                        match = "Yes (n_b=6)"
            print(f"{row}  {match}")


if __name__ == "__main__":
    main()