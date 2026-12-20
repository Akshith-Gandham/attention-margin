"""Aggregate paired Stage 4a refits and summarize development diagnostics."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import time

import numpy as np

from attnmargin.manifest import build_manifest, write_result

runner = import_module("42_stage4a")


def gap(a, b, rng):
    d = a.astype(np.float64) - b
    draws = 10000
    items = rng.integers(d.shape[1], size=(draws, d.shape[1]))
    sentence = d.mean(axis=0)[items].mean(axis=1)
    seeds = rng.integers(d.shape[0], size=(draws, d.shape[0]))
    weights = np.stack([(seeds == i).mean(axis=1) for i in range(d.shape[0])], axis=1)
    crossed = np.sum(np.stack([row[items].mean(axis=1) for row in d], axis=1) * weights, axis=1)
    return {"mean": float(d.mean()), "sentence_ci99": np.quantile(sentence, [.005, .995]).tolist(),
            "crossed_sentence_seed_ci99": np.quantile(crossed, [.005, .995]).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("test", "diagnostic"))
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    start = time.monotonic()
    rng = np.random.default_rng(0)
    out = {}
    counts = dict.fromkeys(("P-4a1", "P-4a2", "P-4a3"), 0)
    for enc, ds in runner.CELLS:
        for k in runner.KS:
            cells = {}
            for arm in runner.ARMS:
                prefix = args.runs / f"{enc}-{ds}-k{k}-{arm}"
                meta = json.loads(prefix.with_suffix(f".{args.stage}.json").read_text())["manifest"]
                expected_seed_count = 10 if args.stage == "test" else 3
                expected_config = {"encoder": enc, "dataset": ds, "k": k, "arm": arm,
                                   "stage": args.stage, "pilot": False}
                if meta["seeds"] != list(range(expected_seed_count)) or any(
                    meta["config"][key] != val for key, val in expected_config.items()
                ):
                    raise ValueError(f"Unexpected shard metadata: {prefix}")
                with np.load(prefix.with_suffix(f".{args.stage}.npz")) as data:
                    cells[arm] = dict(data)
                if any(v.ndim != 2 or v.shape[0] != expected_seed_count or not np.isfinite(v).all()
                       for v in cells[arm].values()):
                    raise ValueError(f"Invalid per-seed array: {prefix}")
            if args.stage == "diagnostic":
                out[f"{enc}|{ds}|{k}"] = {
                    arm: {key: float(v.mean()) for key, v in cell.items()}
                    for arm, cell in cells.items()
                }
                continue
            a = {arm: cell["loss"] for arm, cell in cells.items()}
            if len({v.shape for v in a.values()}) != 1:
                raise ValueError("Paired refit arrays have different shapes")
            results = {f"{arm}_minus_SA2": gap(a[arm], a["SA2"], rng)
                       for arm in ("M1", "M2", "broadcast")}
            out[f"{enc}|{ds}|{k}"] = results
            if k:
                counts["P-4a1"] += int(results["M2_minus_SA2"]["sentence_ci99"][0] > 0)
                counts["P-4a2"] += int(results["M1_minus_SA2"]["mean"] >= -0.02)
            else:
                counts["P-4a3"] += int(results["M2_minus_SA2"]["mean"] >= -0.02)
    if args.stage == "test":
        out["predictions"] = {k: {"cells": v, "needed": 2, "holds": v >= 2} for k, v in counts.items()}
    write_result(args.out, build_manifest({"stage": args.stage}, [0], time.monotonic()-start), out)


if __name__ == "__main__":
    main()
