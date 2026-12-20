"""Score preregistered P-S1–S3 using the original Stage 2A LP shards."""
import argparse
import json
from pathlib import Path
import time

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
start = time.monotonic()
datasets = ("sst2", "fpb", "tfn")
rows = {}
for enc in ("E1", "E2", "E0"):
    for ds in datasets:
        data = json.loads((args.runs / f"{enc}-{ds}.json").read_text())
        rows[f"{enc}|{ds}"] = data["metrics"][f"{enc}|{ds}"]
        for size, conditions in rows[f"{enc}|{ds}"].items():
            required = {"real", "perm"} | ({"g_iso", "g_cov"} if enc != "E0" else set())
            if conditions.keys() != required or any(v["n"] + v["lp_errors"] != 100 for v in conditions.values()):
                raise ValueError(f"Incomplete LP shard: {enc}/{ds}/{size}")
tests = {}
for enc in ("E1", "E2"):
    for ds in datasets:
        c = rows[f"{enc}|{ds}"]
        primary = [n for n in c if int(n) <= 256]
        nearest = min(primary, key=lambda n: (round(abs(c[n]["g_iso"]["frac"] - 0.5), 12), int(n)))
        r = c[nearest]
        excess = r["real"]["frac"] - r["g_iso"]["frac"]
        cov = r["g_cov"]["frac"] - r["g_iso"]["frac"]
        shuffle = {n: vals["real"]["frac"]-vals["perm"]["frac"] for n, vals in c.items()}
        result = {"nearest_batch": int(nearest), "real_minus_iso": excess,
                  "covariance_recovery_fraction": cov / excess if excess > 0 else None,
                  "real_minus_permuted": shuffle,
                  "P-S1": excess >= .10 - 1e-12,
                  "P-S2": excess > 0 and cov >= .7*excess - 1e-12,
                  "P-S3": all(abs(shuffle[n]) <= .05 + 1e-12 for n in primary)}
        if enc == "E1":
            result["E0_minus_iso"] = rows[f"E0|{ds}"][nearest]["real"]["frac"] - r["g_iso"]["frac"]
            result["P-S1_static_less"] = result["E0_minus_iso"] < excess
        tests[f"{enc}|{ds}"] = result
verdicts = {key: all(row[key] for row in tests.values()) for key in ("P-S1", "P-S2", "P-S3")}
verdicts["P-S1_static_less"] = all(row["P-S1_static_less"] for key, row in tests.items() if key.startswith("E1|"))
write_result(args.out, build_manifest({"batches": 100}, [0], time.monotonic()-start),
             {"predictions": verdicts, "comparisons": tests, "lp": rows})
