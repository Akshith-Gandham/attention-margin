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
ap.add_argument("--T", type=int, required=True)
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
t0 = time.time()
rng = np.random.default_rng(0)
A = 0.05 / 6
LO, HI = 100 * A / 2, 100 - 100 * A / 2
files = sorted(glob.glob(args.pattern))
by_rho = {}
mans = []
for f in files:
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


def snap(rows, step, key):
    return [r["snaps"][str(step)][key] for r in rows]


def t90(r):
    for s in sorted(int(k) for k in r["snaps"]):
        if r["snaps"][str(s)]["M"] >= 0.9:
            return s
    return 1_000_000


out = {"per_rho": {}}
for rho in rhos:
    rows = by_rho[rho]
    e = {"n_seeds": len(rows),
         "plant_feasible": int(sum(r["svm_plant_feasible"] for r in rows)),
         "score_feasible": int(sum(r["svm_score_feasible"] for r in rows)),
         "bayes_acc": rows[0]["bayes_acc"], "loss_monotone": int(sum(r["loss_monotone"] for r in rows))}
    for step in (1000, 100000, 1000000):
        for k in ("M", "F", "F_test", "M_test", "acc_test", "cos_score", "cos_plant", "cos_true", "mr_plant"):
            e[f"{k}@{step}"] = med_ci(snap(rows, step, k))
    e["t90"] = med_ci([t90(r) for r in rows])
    out["per_rho"][str(rho)] = e
T = args.T
P = out["per_rho"]
lo = P["0.25"]
hi = P["4.0"]
m4 = lo["M@1000000"]
out["T1"] = {"M_0.25_B4": m4, "M_4_B3": hi["M@100000"],
             "reject_H_A": bool(m4["ci_low"] > 0.5), "reject_H_R1": bool(m4["ci_high"] < 0.9),
             "H_R1_prediction_holds": bool(m4["ci_low"] >= 0.9)}
out["T2"] = {"F_test_4_B3": hi["F_test@100000"], "F_test_0.25_B3": lo["F_test@100000"],
             "F_test_4_B4": hi["F_test@1000000"], "F_test_0.25_B4": lo["F_test@1000000"],
             "bound_low": 3 / T,
             "pass_B3": bool(hi["F_test@100000"]["ci_low"] >= 0.9 and lo["F_test@100000"]["ci_high"] <= 3 / T),
             "pass_B4": bool(hi["F_test@1000000"]["ci_low"] >= 0.9 and lo["F_test@1000000"]["ci_high"] <= 3 / T)}
applic = lo["score_feasible"] >= 10
cs, cp = lo["cos_score@1000000"], lo["cos_plant@1000000"]
out["T3"] = {"applicable": bool(applic), "score_feasible_0.25": lo["score_feasible"],
             "plant_feasible_0.25": lo["plant_feasible"], "cos_score_B4": cs, "cos_plant_B4": cp,
             "cos_true_B4": lo["cos_true@1000000"]}
if applic and cs["n"] and cp["n"]:
    out["T3"]["H_R1_holds"] = bool(cs["ci_low"] >= 0.7 and cp["ci_high"] <= 0.3)
    out["T3"]["H_A_holds"] = bool(cs["ci_high"] <= 0.5 and cp["ci_high"] <= 0.5)
meds = [P[str(r)]["t90"]["median"] for r in rhos]
rs = spearmanr(rhos, meds)
out["T6_over"] = {"rhos": rhos, "median_t90": meds, "spearman": float(rs.statistic),
                  "pass": bool(rs.statistic <= -0.8),
                  "note": "t90 on snapshot grid 1-2-5; censored at 1e6; UNDER-test part pending"}
out["files"] = mans
cfg = {"pattern": args.pattern, "boot": args.boot, "ci_level": 1 - A}
write_result(args.out, build_manifest(cfg, [], time.time() - t0), out)
for rho in rhos:
    e = P[str(rho)]
    print(rho, "M4", round(e["M@1000000"]["median"], 3), "F", round(e["F@1000000"]["median"], 3),
          "Ft3", round(e["F_test@100000"]["median"], 3), "Ft4", round(e["F_test@1000000"]["median"], 3),
          "acc", round(e["acc_test@1000000"]["median"], 3), "feas p/s", e["plant_feasible"], e["score_feasible"],
          "t90", e["t90"]["median"])
for k in ("T1", "T2", "T3", "T6_over"):
    print(k, json.dumps(out[k], default=str)[:900])
