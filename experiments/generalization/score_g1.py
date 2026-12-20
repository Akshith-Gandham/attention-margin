import argparse
import json
import time

import numpy as np

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
t0 = time.time()
d = json.load(open(args.inp))
rows = d["metrics"]["rows"]
rng = np.random.default_rng(0)
lo_q, hi_q = 100 * 0.05 / 6 / 2, 100 - 100 * 0.05 / 6 / 2
out = {}
for t in ("1000", "10000", "100000"):
    for k in ("F", "M", "cos_score", "cos_plant", "cos_true", "mr_plant"):
        v = np.array([r["snaps"][t][k] for r in rows])
        b = [np.median(rng.choice(v, len(v))) for _ in range(args.boot)]
        out[f"{k}@{t}"] = {"median": float(np.median(v)), "ci_low": float(np.percentile(b, lo_q)),
                           "ci_high": float(np.percentile(b, hi_q)), "min": float(v.min())}
out["n_seeds"] = len(rows)
out["same_target_seeds"] = int(sum(r["same_target"] for r in rows))
out["plant_feasible"] = int(sum(r["svm_plant_feasible"] for r in rows))
out["score_feasible"] = int(sum(r["svm_score_feasible"] for r in rows))
out["gate_F"] = bool(out["F@100000"]["median"] >= 0.95)
out["gate_cos_score"] = bool(out["cos_score@100000"]["median"] >= 0.8
                             and out["cos_score@100000"]["ci_low"] >= 0.7)
out["gate_G1"] = bool(out["gate_F"] and out["gate_cos_score"])
cfg = {"input": args.inp, "boot": args.boot, "ci_level": 1 - 0.05 / 6, "source_manifest": d["manifest"]}
write_result(args.out, build_manifest(cfg, d["manifest"]["seeds"], time.time() - t0), out)
print(json.dumps({k: v for k, v in out.items() if k.startswith("gate") or k.endswith("@100000")}, indent=1))
