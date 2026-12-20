import argparse
import glob
import json
import os

import numpy as np

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
rng = np.random.default_rng(0)


def load(name):
    return json.load(open(os.path.join(args.dir, name)))


def arm(rs, a, k):
    return np.array([r["arms"][a][k] for r in rs])


def selarm(rs, nm, k):
    return np.array([r["arms"][r["sel"][nm]][k] for r in rs])


def med_ci(x, boot=10000):
    x = np.asarray(x, dtype=float)
    b = [np.median(rng.choice(x, len(x))) for _ in range(boot)]
    return {"median": float(np.median(x)), "ci_low": float(np.percentile(b, 0.5)),
            "ci_high": float(np.percentile(b, 99.5)), "n": int(len(x))}


def cell(rs):
    mag = arm(rs, "ld_em", "test_acc") - arm(rs, "ld_lm", "test_acc")
    dirn = arm(rs, "ld_em", "test_acc") - arm(rs, "ed_em", "test_acc")
    return {"mag": med_ci(mag), "dir": med_ci(dirn),
            "mag_minus_dir": med_ci(mag - dirn),
            "loss_improves_frac": float((arm(rs, "ld_lm", "test_loss") - arm(rs, "ld_em", "test_loss") > 0).mean()),
            "acc_improves_frac": float((mag > 0).mean()),
            "temp_acc_gain": med_ci(selarm(rs, "temp_acc", "test_acc") - arm(rs, "ld_lm", "test_acc")),
            "stop_acc_gain": med_ci(selarm(rs, "stop_acc", "test_acc") - arm(rs, "ld_lm", "test_acc")),
            "ridge_acc_gain": med_ci(selarm(rs, "ridge_acc", "test_acc") - arm(rs, "ld_lm", "test_acc")),
            "uniform_gain": med_ci(arm(rs, "uniform", "test_acc") - arm(rs, "ld_lm", "test_acc")),
            "oracle_late_gain": med_ci(arm(rs, "orc_lm", "test_acc") - arm(rs, "ld_lm", "test_acc")),
            "fixednorm_gain": med_ci(arm(rs, "fixednorm", "test_acc") - arm(rs, "ld_lm", "test_acc")),
            "svm_feasible": int(sum(r["svm_feasible"] for r in rs)), "n": len(rs),
            "acc": {a: float(np.median(arm(rs, a, "test_acc"))) for a in
                    ("ed_em", "ed_lm", "ld_em", "ld_lm", "uniform", "orc_em", "orc_lm", "fixednorm")},
            "loss": {a: float(np.median(arm(rs, a, "test_loss"))) for a in
                     ("ed_em", "ed_lm", "ld_em", "ld_lm", "uniform", "orc_em", "orc_lm", "fixednorm")},
            "norm_early": float(np.median([r["norm_early"] for r in rs])),
            "norm_late": float(np.median([r["norm_late"] for r in rs])),
            "cos_key": {a: float(np.nanmedian(arm(rs, a, "cos_key"))) for a in ("ed_em", "ld_lm")}}


A = load("dm_confirm_A.json")
out = {"A": {}, "B": {}, "files": {}}
for rho in (1.0, 2.0, 4.0):
    out["A"][str(rho)] = cell([r for r in A["metrics"]["rows"] if r["rho"] == rho])
out["files"]["A"] = {"git_sha": A["manifest"]["git_sha"], "dirty": A["manifest"]["dirty"]}
for f in sorted(glob.glob(os.path.join(args.dir, "dm_confirm_B_*.json"))):
    d = json.load(open(f))
    k = os.path.basename(f)[len("dm_confirm_B_"):-5]
    out["B"][k] = cell(d["metrics"]["rows"])
    out["files"][k] = {"git_sha": d["manifest"]["git_sha"], "dirty": d["manifest"]["dirty"]}
a1, a2, a4 = out["A"]["1.0"], out["A"]["2.0"], out["A"]["4.0"]
P = {}
P["P-D1"] = bool(a2["mag"]["median"] >= 0.03 and a2["mag"]["ci_low"] > 0)
P["P-D2"] = bool(a2["mag_minus_dir"]["median"] >= 0.03)
P["P-D3"] = bool(a4["acc_improves_frac"] >= 0.9 and (1 - a4["loss_improves_frac"]) >= 0.9)
P["P-D4"] = bool(a2["loss_improves_frac"] >= 0.9)
P["P-D5"] = bool(a2["temp_acc_gain"]["median"] >= 0.75 * a2["mag"]["median"])
P["P-D6"] = bool(a1["uniform_gain"]["median"] >= 0.02 and a2["uniform_gain"]["median"] >= 0.02)
P["P-D7"] = bool(a2["oracle_late_gain"]["median"] >= 0.10)
B = out["B"]
if "n24" in B and "n192" in B:
    P["P-D8"] = bool(B["n24"]["mag"]["median"] - B["n192"]["mag"]["median"] >= 0.02)
if "k05v2" in B:
    P["P-D9"] = bool(a2["mag"]["median"] - B["k05v2"]["mag"]["median"] >= 0.02)
out["predictions"] = P
write_result(args.out, build_manifest({"dir": args.dir}, [], 0.0), out)
print(json.dumps(P))
print("A2", {k: a2[k] for k in ("mag", "dir", "mag_minus_dir", "temp_acc_gain", "stop_acc_gain", "ridge_acc_gain", "uniform_gain", "oracle_late_gain", "fixednorm_gain")})
for k, v in B.items():
    print(k, "mag", round(v["mag"]["median"], 4), [round(v["mag"]["ci_low"], 4), round(v["mag"]["ci_high"], 4)],
          "dir", round(v["dir"]["median"], 4), "lossfrac", v["loss_improves_frac"], "orc", round(v["oracle_late_gain"]["median"], 3),
          "unif", round(v["uniform_gain"]["median"], 3), "svm", v["svm_feasible"], "acc", {a: round(x, 3) for a, x in v["acc"].items() if a in ("ed_em", "ld_lm", "uniform", "orc_lm")})
