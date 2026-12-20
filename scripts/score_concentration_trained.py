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


def med_ci(x, boot=10000):
    x = np.asarray(x, dtype=float)
    b = [np.median(rng.choice(x, len(x))) for _ in range(boot)]
    return {"median": float(np.median(x)), "ci_low": float(np.percentile(b, 0.5)),
            "ci_high": float(np.percentile(b, 99.5)), "n": int(len(x))}


def col(rs, ck, k):
    return np.array([r["ckpt"][ck][k] for r in rs])


def cell(rs):
    out = {"n": len(rs)}
    for ck in ("late", "early"):
        c = {k: med_ci(col(rs, ck, k)) for k in ("mae_acc_exact", "mae_acc_limit", "mae_loss_exact", "mae_loss_limit", "norm", "cos_key", "p_val")}
        base = col(rs, ck, "acc_late_beta1")
        c["gain_rule"] = med_ci(col(rs, ck, "acc_rule") - base)
        c["gain_val"] = med_ci(col(rs, ck, "acc_val_beta") - base)
        c["gain_pred_exact"] = med_ci(col(rs, ck, "acc_pred_exact") - base)
        c["gain_pred_limit"] = med_ci(col(rs, ck, "acc_pred_limit") - base)
        c["gain_test_best"] = med_ci(col(rs, ck, "acc_test_best") - base)
        c["gain_uniform"] = med_ci(col(rs, ck, "acc_uniform") - base)
        c["loss_worse_rule_frac"] = float((col(rs, ck, "loss_rule") > col(rs, ck, "loss_beta1")).mean())
        c["rule_vs_uniform"] = med_ci(col(rs, ck, "acc_rule") - col(rs, ck, "acc_uniform"))
        c["k_pred_exact"] = med_ci(col(rs, ck, "k_pred_exact"))
        c["k_test_best"] = med_ci(col(rs, ck, "k_test_best"))
        out[ck] = c
    return out


A = json.load(open(os.path.join(args.dir, "ct_A.json")))
res = {"A": {}, "B": {}, "files": {"A": {"git_sha": A["manifest"]["git_sha"], "dirty": A["manifest"]["dirty"]}}}
for rho in (1.0, 2.0, 4.0):
    res["A"][str(rho)] = cell([r for r in A["metrics"]["rows"] if r["rho"] == rho])
for f in sorted(glob.glob(os.path.join(args.dir, "ct_B_*.json"))):
    d = json.load(open(f))
    k = os.path.basename(f)[len("ct_B_"):-5]
    res["B"][k] = cell(d["metrics"]["rows"])
    res["files"][k] = {"git_sha": d["manifest"]["git_sha"], "dirty": d["manifest"]["dirty"]}
a = res["A"]
P = {}
P["P-C5"] = bool(all(a[r]["late"]["mae_acc_exact"]["median"] <= 0.010 for r in ("1.0", "2.0", "4.0")))
P["P-C6"] = bool(a["2.0"]["late"]["mae_acc_limit"]["median"] <= 0.015)
P["P-C7"] = bool(a["2.0"]["late"]["gain_pred_exact"]["median"] >= 0.8 * a["2.0"]["late"]["gain_test_best"]["median"])
P["P-C8a"] = bool(a["2.0"]["late"]["gain_rule"]["median"] >= 0.04 and a["2.0"]["late"]["gain_rule"]["ci_low"] > 0)
P["P-C8b"] = bool(a["2.0"]["late"]["gain_rule"]["median"] >= 0.5 * a["2.0"]["late"]["gain_val"]["median"])
P["P-C9"] = bool(a["4.0"]["late"]["loss_worse_rule_frac"] >= 0.9)
nb = [res["B"][k]["late"]["gain_rule"]["median"] >= 0.02 for k in res["B"]]
P["P-C10"] = bool(len(nb) == 4 and sum(nb) >= 3)
res["predictions"] = P
write_result(args.out, build_manifest({"dir": args.dir}, [], 0.0), res)
print(json.dumps(P))
for r in ("1.0", "2.0", "4.0"):
    c = a[r]["late"]
    print(r, "mae_ex", round(c["mae_acc_exact"]["median"], 4), "mae_lim", round(c["mae_acc_limit"]["median"], 4),
          "rule", round(c["gain_rule"]["median"], 4), "val", round(c["gain_val"]["median"], 4), "pred", round(c["gain_pred_exact"]["median"], 4),
          "best", round(c["gain_test_best"]["median"], 4), "unif", round(c["gain_uniform"]["median"], 4),
          "lossworse", c["loss_worse_rule_frac"], "rule-unif", round(c["rule_vs_uniform"]["median"], 4), "cos", round(c["cos_key"]["median"], 3))
for k, v in res["B"].items():
    print(k, "rule", round(v["late"]["gain_rule"]["median"], 4), "val", round(v["late"]["gain_val"]["median"], 4), "mae_ex", round(v["late"]["mae_acc_exact"]["median"], 4))
