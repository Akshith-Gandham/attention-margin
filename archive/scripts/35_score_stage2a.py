import argparse
import json
import time
from pathlib import Path

import numpy as np

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--results", nargs="+", required=True)
ap.add_argument("--losses", nargs="+", required=True)
ap.add_argument("--select", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=10000)
args = ap.parse_args()
t0 = time.time()
cells = {}
for f in args.results:
    cells.update(json.load(open(f))["metrics"]["cells"])
loss = {}
for f in args.losses:
    z = np.load(f)
    loss.update({k: z[k].astype(np.float64) for k in z.files})
rng = np.random.default_rng(0)


def gap(key):
    return loss[f"{key}|M1"] - loss[f"{key}|M2"]


def ci(x, idx):
    est = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(est, 0.005)), float(np.quantile(est, 0.995))


def key(e, d, q, k):
    return f"{e}|{d}|{float(q)}|{k}"


encs = sorted({k.split("|")[0] for k in cells})
dss = sorted({k.split("|")[1] for k in cells})
out = {"cells": {}, "contrasts": {}, "predictions": {}}
for c in cells:
    n = len(gap(c))
    idx = rng.integers(0, n, size=(args.B, n)) if n not in out else out[n]
    est, lo, hi = ci(gap(c), idx)
    r = {"gap_M1_minus_M2": est, "ci_low": lo, "ci_high": hi, "n": n}
    for a in ("M1", "M2", "M3", "M4"):
        r["logloss_" + a] = float(loss[f"{c}|{a}"].mean())
    r["top_mass_M2"] = cells[c]["top_mass_M2"]
    r["top_mass_permuted"] = cells[c]["top_mass_permuted_control"]
    out["cells"][c] = r


def paired(e, d, k1, q1, k2, q2):
    g = gap(key(e, d, q1, k1)) - gap(key(e, d, q2, k2))
    idx = rng.integers(0, len(g), size=(args.B, len(g)))
    return ci(g, idx)


pa1, pa2, pa3a, pa3b, pa4a, pa4b = [], [], [], [], [], []
for e in encs:
    for d in dss:
        c0 = out["cells"].get(key(e, d, 0, 0))
        if c0:
            pa1.append(c0["ci_low"] <= 0)
        if key(e, d, 0, 64) in cells and key(e, d, 0, 0) in cells:
            est, lo, hi = paired(e, d, 64, 0, 0, 0)
            out["contrasts"][f"{e}|{d}|dilution_effect_q0"] = {"est": est, "ci_low": lo, "ci_high": hi}
            pa2.append(lo > 0)
        if key(e, d, 0.4, 64) in cells and key(e, d, 0, 64) in cells:
            est, lo, hi = paired(e, d, 64, 0, 64, 0.4)
            out["contrasts"][f"{e}|{d}|noise_effect_k64"] = {"est": est, "ci_low": lo, "ci_high": hi}
            pa3a.append(est > 0)
            pa3b.append(out["cells"][key(e, d, 0.4, 64)]["ci_low"] <= 0 <= out["cells"][key(e, d, 0.4, 64)]["ci_high"])
            c_hi = out["cells"][key(e, d, 0, 64)]
            c_lo = out["cells"][key(e, d, 0.4, 64)]
            pa4a.append(c_hi["top_mass_M2"] - c_hi["top_mass_permuted"] >= 0.05)
            pa4b.append(c_lo["top_mass_M2"] - c_lo["top_mass_permuted"] < 0.02)
out["predictions"] = {
    "P-A1_attention_not_better_clean": {"cells_holding": int(sum(pa1)), "of": len(pa1), "needed": 4, "holds": sum(pa1) >= 4},
    "P-A2_dilution_raises_gap": {"cells_holding": int(sum(pa2)), "of": len(pa2), "needed": 4, "holds": sum(pa2) >= 4},
    "P-A3_noise_lowers_gap": {"gap_smaller": int(sum(pa3a)), "ci_includes_0": int(sum(pa3b)), "of": len(pa3a), "holds": sum(pa3a) >= 4 and sum(pa3b) >= 5},
    "P-A4_selection_mass": {"clean_exceeds_perm_by_0.05": int(sum(pa4a)), "noisy_below_0.02": int(sum(pa4b)), "of": len(pa4a),
                            "holds": sum(pa4a) >= 4 and sum(pa4b) >= 4},
}
any_att = any(v["ci_low"] > 0 for v in out["cells"].values())
out["any_cell_attention_better_than_meanpool"] = bool(any_att)
if args.select:
    sel = json.load(open(args.select))["metrics"]
    s1, s2, s3 = {}, {}, {}
    for k, v in sel.items():
        enc, ds = k.split("|")
        if enc == "E0":
            continue
        for nb, c in v.items():
            if "g_iso" in c:
                s1[f"{k}|{nb}"] = c["real"]["frac"] - c["g_iso"]["frac"]
                s2[f"{k}|{nb}"] = (c["g_cov"]["frac"] - c["g_iso"]["frac"], c["real"]["frac"] - c["g_iso"]["frac"])
                s3[f"{k}|{nb}"] = c["real"]["frac"] - c["perm"]["frac"]
    out["selectability"] = {"real_minus_g_iso": s1, "g_cov_excess_vs_real_excess": s2, "real_minus_perm": s3}
write_result(args.out, build_manifest({"results": args.results, "B": args.B}, [0], time.time() - t0), out)
for k, v in out["predictions"].items():
    print(k, v)
