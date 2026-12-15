import argparse
import glob
import json
import time

import numpy as np

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/phase_f3")
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
t0 = time.time()
rng = np.random.default_rng(0)
A = 0.05 / 3
LO, HI = 100 * A / 2, 100 - 100 * A / 2
pred = {}
for f in glob.glob("results/f3_theory_T*_rho*.json"):
    for k, v in json.load(open(f))["metrics"]["cells"].items():
        pred[k] = v["alpha_c"]


def a50(al, fr):
    for i in range(1, len(al)):
        if fr[i - 1] >= 0.5 > fr[i]:
            return al[i - 1] + (fr[i - 1] - 0.5) / (fr[i - 1] - fr[i]) * (al[i] - al[i - 1])
    return float("nan")


cells, files = {}, []
for f in sorted(glob.glob(f"{args.dir}/T*_rho*_d400.json")):
    d = json.load(open(f))
    c = d["manifest"]["config"]
    key = f"{c['T']}/{c['rho']:g}".replace("/1", "/1.0") if False else f"{c['T']}/{float(c['rho'])}"
    key = key if key in pred else f"{c['T']}/{int(c['rho']) if float(c['rho']).is_integer() else c['rho']}"
    al = d["metrics"]["alphas"]
    flags = np.array([d["metrics"]["flags"][str(i)] for i in range(len(al))], dtype=float)
    est = a50(al, flags.mean(axis=1))
    bs = np.array([a50(al, np.array([rng.choice(r, len(r)).mean() for r in flags])) for _ in range(args.boot)])
    bs = bs[np.isfinite(bs)]
    p = pred[key]
    cells[key] = {"T": c["T"], "rho": float(c["rho"]), "alpha50": est, "ci_low": float(np.percentile(bs, LO)),
                  "ci_high": float(np.percentile(bs, HI)), "predicted": p, "rel_error": (est - p) / p,
                  "within_5pct": bool(abs(est - p) <= 0.05 * p), "host": d["manifest"]["host"], "reps": int(flags.shape[1])}
    files.append({"file": f, "host": d["manifest"]["host"], "git_sha": d["manifest"]["git_sha"], "dirty": d["manifest"]["dirty"]})
out = {"cells": cells, "files": files}
out["F3a"] = {"n_cells": len(cells), "n_within_5pct": int(sum(c["within_5pct"] for c in cells.values())),
              "all_within_5pct": bool(all(c["within_5pct"] for c in cells.values())),
              "misses_allowed_before_kill": 2}
mono = {}
for T in sorted({c["T"] for c in cells.values()}):
    r = sorted((c["rho"], c["alpha50"]) for c in cells.values() if c["T"] == T)
    mono[str(T)] = bool(len(r) >= 2 and all(np.diff([x[1] for x in r]) > 0))
out["F3b_increasing_in_rho"] = mono
write_result(args.out, build_manifest({"dir": args.dir, "boot": args.boot}, [], time.time() - t0), out)
print("cell predicted measured [98.3% CI] relerr% host")
for k, c in sorted(cells.items(), key=lambda kv: (kv[1]["T"], kv[1]["rho"])):
    print(k, round(c["predicted"], 4), round(c["alpha50"], 4), [round(c["ci_low"], 4), round(c["ci_high"], 4)],
          round(100 * c["rel_error"], 2), c["host"], c["within_5pct"])
print("F3a", out["F3a"]); print("F3b", mono)
