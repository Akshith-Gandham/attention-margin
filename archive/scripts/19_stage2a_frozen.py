#!/usr/bin/env python3
"""Stage 2A: Frozen-embedding tasks, selectability test with permutation null.

This script runs the Stage 2A experimental pipeline:
- Token extraction from contextual encoders (last-layer frozen embeddings)
- Geometry transforms (raw, l2_norm, abtt)
- Three-tier nulls (gaussian, perm_tok, perm_y)
- Non-vacuous metrics (normalized margin, phase-matched feasibility, fresh-data selection)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from attnmargin.manifest import build_manifest, write_result
from attnmargin.legacy.stage2a import (
    T_MAX,
    load_sst2,
    load_financial_phrasebank,
    load_static_random_384,
    run_stage2a_pipeline,
)

# Set environment variables for reproducibility
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", type=str, required=True,
                    choices=["sentence-transformers/all-MiniLM-L6-v2", "ProsusAI/finbert", "static_random_384"])
    ap.add_argument("--dataset", type=str, required=True,
                    choices=["sst2", "financial_phrasebank"])
    ap.add_argument("--transform", type=str, required=True,
                    choices=["raw", "l2_norm", "abtt"])
    ap.add_argument("--null_type", type=str, required=True,
                    choices=["gaussian", "perm_tok", "perm_y"])
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_dir", default="cache/stage2a")
    args = ap.parse_args()

    t0 = time.time()

    # Create cache directory
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    if args.dataset == "sst2":
        texts, labels = load_sst2()
    elif args.dataset == "financial_phrasebank":
        texts, labels = load_financial_phrasebank()
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    print(f"Loaded {len(texts)} texts from {args.dataset}")

    # Run experiments
    seeds = list(range(args.seed0, args.seed0 + args.n_seeds))
    jobs = [(texts, labels, args.encoder, args.transform, args.null_type, seed, cache_dir)
            for seed in seeds]

    results = []
    with Pool(args.workers) as pool:
        for result in pool.starmap(run_stage2a_pipeline, jobs):
            results.append(result)

    # Compute bootstrap CIs
    gamma_real = [r["null_result"]["gamma"] for r in results if r["null_result"]["name"] == "perm_y"]
    gamma_perm_y = [r["null_result"]["gamma"] for r in results if r["null_result"]["name"] == "perm_y"]
    gamma_perm_tok = [r["null_result"]["gamma"] for r in results if r["null_result"]["name"] == "perm_tok"]
    gamma_gaussian = [r["null_result"]["gamma"] for r in results if r["null_result"]["name"] == "gaussian"]

    F_test_real = [r["test_result"]["F_test"] for r in results if r["null_result"]["name"] == "perm_y"]
    F_test_perm_y = [r["test_result"]["F_test"] for r in results if r["null_result"]["name"] == "perm_y"]
    F_test_perm_tok = [r["test_result"]["F_test"] for r in results if r["null_result"]["name"] == "perm_tok"]
    F_test_gaussian = [r["test_result"]["F_test"] for r in results if r["null_result"]["name"] == "gaussian"]

    # Bootstrap function
    def bootstrap_ci(values, n_resamples=1000, alpha=0.05):
        if len(values) == 0:
            return float("nan"), float("nan")
        rng = np.random.default_rng(0)
        boot_means = []
        for _ in range(n_resamples):
            sample = rng.choice(values, size=len(values), replace=True)
            boot_means.append(np.mean(sample))
        boot_means = np.array(boot_means)
        low = np.percentile(boot_means, 100 * alpha / 2)
        high = np.percentile(boot_means, 100 * (1 - alpha / 2))
        return float(low), float(high)

    # Compute paired differences
    def paired_diff_ci(x, y, n_resamples=1000, alpha=0.05):
        if len(x) != len(y) or len(x) == 0:
            return float("nan"), float("nan")
        diffs = np.array(x) - np.array(y)
        rng = np.random.default_rng(0)
        boot_means = []
        for _ in range(n_resamples):
            sample = rng.choice(diffs, size=len(diffs), replace=True)
            boot_means.append(np.mean(sample))
        boot_means = np.array(boot_means)
        low = np.percentile(boot_means, 100 * alpha / 2)
        high = np.percentile(boot_means, 100 * (1 - alpha / 2))
        return float(low), float(high)

    # Compute CIs for real - perm_y
    F_test_real_minus_perm_y_low, F_test_real_minus_perm_y_high = paired_diff_ci(F_test_real, F_test_perm_y)
    gamma_real_minus_perm_y_low, gamma_real_minus_perm_y_high = paired_diff_ci(gamma_real, gamma_perm_y)

    # Compute CIs for perm_y - perm_tok
    F_test_perm_y_minus_perm_tok_low, F_test_perm_y_minus_perm_tok_high = paired_diff_ci(F_test_perm_y, F_test_perm_tok)
    gamma_perm_y_minus_perm_tok_low, gamma_perm_y_minus_perm_tok_high = paired_diff_ci(gamma_perm_y, gamma_perm_tok)

    # Compute CIs for perm_tok - gaussian
    F_test_perm_tok_minus_gaussian_low, F_test_perm_tok_minus_gaussian_high = paired_diff_ci(F_test_perm_tok, F_test_gaussian)
    gamma_perm_tok_minus_gaussian_low, gamma_perm_tok_minus_gaussian_high = paired_diff_ci(gamma_perm_tok, gamma_gaussian)

    # Build output
    out = {
        "config": {
            "encoder": args.encoder,
            "dataset": args.dataset,
            "transform": args.transform,
            "null_type": args.null_type,
            "seed0": args.seed0,
            "n_seeds": args.n_seeds,
        },
        "results": results,
        "bootstrap_cis": {
            "F_test_real_minus_perm_y": [F_test_real_minus_perm_y_low, F_test_real_minus_perm_y_high],
            "gamma_real_minus_perm_y": [gamma_real_minus_perm_y_low, gamma_real_minus_perm_y_high],
            "F_test_perm_y_minus_perm_tok": [F_test_perm_y_minus_perm_tok_low, F_test_perm_y_minus_perm_tok_high],
            "gamma_perm_y_minus_perm_tok": [gamma_perm_y_minus_perm_tok_low, gamma_perm_y_minus_perm_tok_high],
            "F_test_perm_tok_minus_gaussian": [F_test_perm_tok_minus_gaussian_low, F_test_perm_tok_minus_gaussian_high],
            "gamma_perm_tok_minus_gaussian": [gamma_perm_tok_minus_gaussian_low, gamma_perm_tok_minus_gaussian_high],
        },
        "summary": {
            "F_test_real": float(np.mean(F_test_real)) if F_test_real else None,
            "F_test_perm_y": float(np.mean(F_test_perm_y)) if F_test_perm_y else None,
            "F_test_perm_tok": float(np.mean(F_test_perm_tok)) if F_test_perm_tok else None,
            "F_test_gaussian": float(np.mean(F_test_gaussian)) if F_test_gaussian else None,
            "gamma_real": float(np.mean(gamma_real)) if gamma_real else None,
            "gamma_perm_y": float(np.mean(gamma_perm_y)) if gamma_perm_y else None,
            "gamma_perm_tok": float(np.mean(gamma_perm_tok)) if gamma_perm_tok else None,
            "gamma_gaussian": float(np.mean(gamma_gaussian)) if gamma_gaussian else None,
        },
    }

    # Write results
    man = build_manifest(vars(args), seeds, time.time() - t0)
    write_result(args.out, man, out)

    # Print summary
    print(f"\nStage 2A Results ({args.encoder}, {args.dataset}, {args.transform}, {args.null_type})")
    print(f"Seeds: {seeds}")
    print(f"\nF_test (fresh-data selection):")
    print(f"  real:      {out['summary']['F_test_real']:.4f}")
    print(f"  perm_y:    {out['summary']['F_test_perm_y']:.4f}")
    print(f"  perm_tok:  {out['summary']['F_test_perm_tok']:.4f}")
    print(f"  gaussian:  {out['summary']['F_test_gaussian']:.4f}")
    print(f"\ngamma (normalized margin):")
    print(f"  real:      {out['summary']['gamma_real']:.4f}")
    print(f"  perm_y:    {out['summary']['gamma_perm_y']:.4f}")
    print(f"  perm_tok:  {out['summary']['gamma_perm_tok']:.4f}")
    print(f"  gaussian:  {out['summary']['gamma_gaussian']:.4f}")
    print(f"\nPaired bootstrap 95% CIs (real - perm_y):")
    print(f"  F_test:    [{F_test_real_minus_perm_y_low:.4f}, {F_test_real_minus_perm_y_high:.4f}]")
    print(f"  gamma:     [{gamma_real_minus_perm_y_low:.4f}, {gamma_real_minus_perm_y_high:.4f}]")
    print(f"\nPaired bootstrap 95% CIs (perm_y - perm_tok):")
    print(f"  F_test:    [{F_test_perm_y_minus_perm_tok_low:.4f}, {F_test_perm_y_minus_perm_tok_high:.4f}]")
    print(f"  gamma:     [{gamma_perm_y_minus_perm_tok_low:.4f}, {gamma_perm_y_minus_perm_tok_high:.4f}]")
    print(f"\nPaired bootstrap 95% CIs (perm_tok - gaussian):")
    print(f"  F_test:    [{F_test_perm_tok_minus_gaussian_low:.4f}, {F_test_perm_tok_minus_gaussian_high:.4f}]")
    print(f"  gamma:     [{gamma_perm_tok_minus_gaussian_low:.4f}, {gamma_perm_tok_minus_gaussian_high:.4f}]")
    print(f"\nCompleted in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
