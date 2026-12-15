import argparse
import json
import time

import numpy as np

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--d", type=int, required=True)
ap.add_argument("--Ts", type=int, nargs="+", required=True)
ap.add_argument("--theory", default="results/phase_theory_a0.json")
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
t0 = time.time()
rng = np.random.default_rng(0)
A = 0.05 / 3
LO, HI = 100 * A / 2, 100 - 100 * A / 2
theory = json.load(open(args.theory))["metrics"]


def a50(al, fr):
    for i in range(1, len(al)):
        if fr[i - 1] >= 0.5 > fr[i]:
            return al[i - 1] + (fr[i - 1] - 0.5) / (fr[i - 1] - fr[i]) * (al[i] - al[i - 1])
    return float("nan")


out = {"per_T": {}}
files = []
for T in args.Ts:
    path = f"{args.dir}/a0_T{T}_d{args.d}.json"
    d = json.load(open(path))
    files.append({"file": path, "host": d["manifest"]["host"], "git_sha": d["manifest"]["git_sha"],
                  "dirty": d["manifest"]["dirty"]})
    al = d["metrics"]["alphas"]
    flags = np.array([d["metrics"]["flags"][str(i)] for i in range(len(al))], dtype=float)
    fr = flags.mean(axis=1)
    est = a50(al, fr)
    bs = []
    for _ in range(args.boot):
        f = np.array([rng.choice(row, len(row)).mean() for row in flags])
        bs.append(a50(al, f))
    bs = np.array([x for x in bs if np.isfinite(x)])
    pred = theory[str(T)]["alpha_c"]
    out["per_T"][str(T)] = {"alpha50": est, "ci_low": float(np.percentile(bs, LO)),
                            "ci_high": float(np.percentile(bs, HI)), "boot_valid": int(len(bs)),
                            "predicted": pred, "rel_error": (est - pred) / pred,
                            "within_4pct": bool(abs(est - pred) <= 0.04 * pred),
                            "reps": int(flags.shape[1]), "alphas": al, "frac": fr.tolist()}
P = out["per_T"]
out["F1"] = {"alpha50_T2": P["2"]["alpha50"], "pass": bool(abs(P["2"]["alpha50"] - 2.0) <= 0.1)} if "2" in P else None
dec = [P[str(T)]["alpha50"] for T in (4, 8, 16) if str(T) in P]
allT = [P[str(T)]["alpha50"] for T in sorted(args.Ts)]
out["F2"] = {"alpha50_T4_T8_T16": dec, "strictly_decreasing_4_8_16": bool(all(np.diff(dec) < 0)),
             "strictly_decreasing_all": bool(all(np.diff(allT) < 0))}
out["L2"] = {"all_within_4pct": bool(all(P[str(T)]["within_4pct"] for T in args.Ts))}
out["files"] = files
write_result(args.out, build_manifest({"dir": args.dir, "d": args.d, "Ts": args.Ts, "boot": args.boot}, [], time.time() - t0), out)
print("T alpha50 [98.3% CI] predicted relerr within4%")
for T in args.Ts:
    e = P[str(T)]
    print(T, round(e["alpha50"], 4), [round(e["ci_low"], 4), round(e["ci_high"], 4)], round(e["predicted"], 4),
          round(100 * e["rel_error"], 2), e["within_4pct"])
print("F1", out["F1"]); print("F2", out["F2"]); print("L2", out["L2"])
