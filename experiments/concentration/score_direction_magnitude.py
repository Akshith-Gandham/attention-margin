import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True)
ap.add_argument("--out", default="")
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
d = json.load(open(args.inp))
rows = d["metrics"]["rows"]
rng = np.random.default_rng(0)
A = 0.01


def ci(v):
    v = np.asarray(v, dtype=float)
    b = [np.median(rng.choice(v, len(v))) for _ in range(args.boot)]
    return float(np.median(v)), float(np.percentile(b, 100 * A / 2)), float(np.percentile(b, 100 * (1 - A / 2)))


def col(rs, arm, key):
    return np.array([r["arms"][arm][key] for r in rs])


def sel(rs, name, key):
    return np.array([r["arms"][r["sel"][name]][key] for r in rs])


out = {}
for rho in sorted({r["rho"] for r in rows}):
    rs = [r for r in rows if r["rho"] == rho]
    e = {"n": len(rs)}
    for arm in ("ed_em", "ed_lm", "ld_em", "ld_lm", "uniform", "orc_em", "orc_lm", "svm_em", "svm_lm", "fixednorm"):
        rr = [r for r in rs if arm in r["arms"]]
        if rr:
            e[arm] = {"n": len(rr), "acc": ci(col(rr, arm, "test_acc")), "loss": ci(col(rr, arm, "test_loss"))}
    for nm in ("stop_loss", "stop_acc", "temp_loss", "temp_acc", "ridge_loss", "ridge_acc"):
        e[nm] = {"acc": ci(sel(rs, nm, "test_acc")), "loss": ci(sel(rs, nm, "test_loss"))}
    def pd(a, b, key):
        x = col(rs, a, key) - col(rs, b, key)
        return {"median": ci(x), "frac_pos": float((x > 0).mean())}
    e["mag_effect_late_dir"] = {"acc": pd("ld_em", "ld_lm", "test_acc"), "loss": pd("ld_lm", "ld_em", "test_loss")}
    e["mag_effect_early_dir"] = {"acc": pd("ed_em", "ed_lm", "test_acc"), "loss": pd("ed_lm", "ed_em", "test_loss")}
    e["dir_effect_early_mag"] = {"acc": pd("ld_em", "ed_em", "test_acc"), "loss": pd("ed_em", "ld_em", "test_loss")}
    e["dir_effect_late_mag"] = {"acc": pd("ld_lm", "ed_lm", "test_acc"), "loss": pd("ed_lm", "ld_lm", "test_loss")}
    e["temp_vs_late_acc"] = pd("ld_lm", "ld_lm", "test_acc") if False else {
        "median": ci(sel(rs, "temp_acc", "test_acc") - col(rs, "ld_lm", "test_acc"))}
    e["uniform_vs_late_acc"] = pd("uniform", "ld_lm", "test_acc")
    e["norms"] = {"early": ci([r["norm_early"] for r in rs]), "late": ci([r["norm_late"] for r in rs])}
    e["cos_key"] = {a: ci(col(rs, a, "cos_key")) for a in ("ed_em", "ld_lm")}
    out[str(rho)] = e
    print(f"rho {rho} n={len(rs)}")
    for a in ("ed_em", "ed_lm", "ld_em", "ld_lm", "uniform", "orc_em", "orc_lm", "fixednorm", "stop_acc", "temp_acc", "ridge_acc"):
        k = e[a]["acc"] if "acc" in e[a] else None
        print("  ", a, "acc", round(k[0], 4), "loss", round(e[a]["loss"][0], 4))
    for k in ("mag_effect_late_dir", "mag_effect_early_dir", "dir_effect_early_mag", "dir_effect_late_mag"):
        print("  ", k, "acc", [round(x, 4) for x in e[k]["acc"]["median"]], "pos", e[k]["acc"]["frac_pos"],
              "| loss improv pos", e[k]["loss"]["frac_pos"])
if args.out:
    json.dump({"source": args.inp, "manifest": d["manifest"], "summary": out}, open(args.out, "w"), indent=1)
