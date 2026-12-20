import argparse
import glob
import json
import time

import numpy as np
from scipy.stats import spearmanr

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--pattern", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
t0 = time.time()
rng = np.random.default_rng(0)
A = 0.05 / 6
LO, HI = 100 * A / 2, 100 - 100 * A / 2
by_rho = {}
mans = []
for f in sorted(glob.glob(args.pattern)):
    d = json.load(open(f))
    mans.append({"file": f, "git_sha": d["manifest"]["git_sha"], "dirty": d["manifest"]["dirty"]})
    for r in d["metrics"]["rows"]:
        by_rho.setdefault(r["rho"], []).append(r)
rhos = sorted(by_rho)


def med_ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"median": None, "ci_low": None, "ci_high": None, "n": 0}
    b = [np.median(rng.choice(v, len(v))) for _ in range(args.boot)]
    return {"median": float(np.median(v)), "ci_low": float(np.percentile(b, LO)),
            "ci_high": float(np.percentile(b, HI)), "n": int(len(v))}


def t90(r):
    for s in sorted(int(k) for k in r["snaps"]):
        if r["snaps"][str(s)]["M"] >= 0.9:
            return s
    return 1_000_000


def rho50(fr):
    for i in range(1, len(rhos)):
        if fr[i - 1] < 0.5 <= fr[i]:
            a, b = np.log(rhos[i - 1]), np.log(rhos[i])
            w = (0.5 - fr[i - 1]) / (fr[i] - fr[i - 1])
            return float(np.exp(a + w * (b - a)))
    return float("nan")


P = {}
for rho in rhos:
    rows = by_rho[rho]
    e = {"n_seeds": len(rows), "plant_feasible": int(sum(r["svm_plant_feasible"] for r in rows)),
         "score_feasible": int(sum(r["svm_score_feasible"] for r in rows)),
         "bayes_acc": rows[0]["bayes_acc"], "loss_monotone": int(sum(r["loss_monotone"] for r in rows))}
    for step in (1000, 100000, 1000000):
        for k in ("M", "F", "F_test", "acc_test", "cos_score", "cos_plant", "cos_true", "mr_plant"):
            e[f"{k}@{step}"] = med_ci([r["snaps"][str(step)][k] for r in rows])
    e["t90"] = med_ci([t90(r) for r in rows])
    P[str(rho)] = e
fp = np.array([by_rho[r][0] and np.mean([x["svm_plant_feasible"] for x in by_rho[r]]) for r in rhos])
fs = np.array([np.mean([x["svm_score_feasible"] for x in by_rho[r]]) for r in rhos])
r50 = rho50(fp)
bs = []
for _ in range(args.boot):
    f = np.array([np.mean(rng.choice([x["svm_plant_feasible"] for x in by_rho[r]], len(by_rho[r]))) for r in rhos])
    bs.append(rho50(f))
bs = np.array([x for x in bs if np.isfinite(x)])
out = {"per_rho": P, "files": mans}
out["T4"] = {"rhos": rhos, "plant_frac": fp.tolist(), "score_frac": fs.tolist(), "rho50": r50,
             "rho50_ci": [float(np.percentile(bs, LO)), float(np.percentile(bs, HI))] if len(bs) else None,
             "boot_valid": int(len(bs)), "pass": bool(np.isfinite(r50) and 4.1 <= r50 <= 9.3), "predicted": 6.2}
lows = [r for r in rhos if np.isfinite(r50) and r <= r50 / 2]
highs = [r for r in rhos if np.isfinite(r50) and r >= 2 * r50]
t5l = {str(r): P[str(r)]["M@100000"] for r in lows}
t5h = {str(r): P[str(r)]["M@100000"] for r in highs}
out["T5"] = {"low_rhos": lows, "high_rhos": highs, "low_M_B3": t5l, "high_M_B3": t5h,
             "low_ok": bool(lows) and all(v["ci_high"] <= 0.7 for v in t5l.values()),
             "high_ok": bool(highs) and all(v["ci_low"] >= 0.9 for v in t5h.values())}
out["T5"]["pass"] = bool(out["T5"]["low_ok"] and out["T5"]["high_ok"])
meds = [P[str(r)]["t90"]["median"] for r in rhos]
rs = spearmanr(rhos, meds)
out["T6_under"] = {"rhos": rhos, "median_t90": meds, "spearman": float(rs.statistic),
                   "pass": bool(rs.statistic <= -0.8)}
write_result(args.out, build_manifest({"pattern": args.pattern, "boot": args.boot}, [], time.time() - t0), out)
for rho in rhos:
    e = P[str(rho)]
    print(rho, "M3", round(e["M@100000"]["median"], 3), "M4", round(e["M@1000000"]["median"], 3),
          "Ft4", round(e["F_test@1000000"]["median"], 3), "acc", round(e["acc_test@1000000"]["median"], 3),
          "feas p/s", e["plant_feasible"], e["score_feasible"], "t90", e["t90"]["median"])
for k in ("T4", "T5", "T6_under"):
    print(k, json.dumps(out[k], default=str)[:1200])
