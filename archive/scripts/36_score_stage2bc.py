import argparse
import json
import time

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--s2b_control", required=True)
ap.add_argument("--s2b_test", required=True)
ap.add_argument("--s2c_test", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
t0 = time.time()
ctl = json.load(open(args.s2b_control))["metrics"]["control"]
tst = json.load(open(args.s2b_test))["metrics"]
prim = tst["sets"]["primary_40_2025"]["arms"]
ARMS = ["A1", "A1b", "A2", "B1", "B2", "B3"]
out = {"stage2b_v2": {}, "stage2c": {}}
v = out["stage2b_v2"]
v["control_detect_counts"] = {ct: {a: ctl[ct][a]["detect"] for a in ARMS} for ct in ctl}
passed = {ct: [a for a in ARMS if ctl[ct][a]["detect"] >= 16] for ct in ctl}
v["control_passed"] = passed
v["primary"] = {a: {k: prim[a][k] for k in ("logloss_minus_c0", "ci_low", "ci_high", "acc_minus_majority", "auc", "seed_sd_logloss")} for a in ARMS}
v["V1_no_arm_below_zero"] = {"arms_with_interval_below_0": [a for a in ARMS if prim[a]["ci_high"] < 0], "holds": not any(prim[a]["ci_high"] < 0 for a in ARMS)}
d = prim["A1"]["logloss"] - prim["A1b"]["logloss"]
v["V2_intercept_helps"] = {"A1_minus_A1b_logloss": d, "holds": d >= 5e-4}
att = min(("A1b", "A2"), key=lambda a: prim[a]["logloss"])
bb = min(("B1", "B2", "B3"), key=lambda a: prim[a]["logloss"])
hw = max((prim[att]["ci_high"] - prim[att]["ci_low"]) / 2, (prim[bb]["ci_high"] - prim[bb]["ci_low"]) / 2)
gap = prim[bb]["logloss"] - prim[att]["logloss"]
v["V3_attention_not_better_than_B"] = {"best_attention": att, "best_B": bb, "advantage": gap, "half_width": hw, "holds": gap <= hw}
v["V4_all_pass_content_control"] = {"passed": passed["content"], "holds": len(passed["content"]) == 6}
v["V5_seed_sd_below_1e-3"] = {a: prim[a]["seed_sd_logloss"] for a in ("A2", "B1", "B2", "B3")}
v["V5_holds"] = all(x < 1e-3 for x in v["V5_seed_sd_below_1e-3"].values())
v["kill_no_arm_passes_control"] = {ct: len(passed[ct]) == 0 for ct in passed}
v["secondary_sets"] = {k: {a: {"logloss_minus_c0": s["arms"][a]["logloss_minus_c0"], "ci_low": s["arms"][a]["ci_low"], "ci_high": s["arms"][a]["ci_high"]} for a in ARMS}
                       for k, s in tst["sets"].items() if k != "primary_40_2025"}
c = json.load(open(args.s2c_test))["metrics"]["horizons"]
w = out["stage2c"]
hs = sorted(c, key=int)
arms5 = ["B1", "B2", "B3", "B4", "A2"]
imp = {}
for h in hs:
    reg = c[h]["regimes"]
    best = min(arms5, key=lambda a: reg["all"]["arms"][a]["logloss_minus_c0"])
    imp[h] = {"best_arm": best, "all": -reg["all"]["arms"][best]["logloss_minus_c0"], "ci_high_all": reg["all"]["arms"][best]["ci_high"],
              "tight": -min(reg["tight"]["arms"][a]["logloss_minus_c0"] for a in arms5),
              "ci_high_tight": min(reg["tight"]["arms"][a]["ci_high"] for a in arms5)}
w["best_arm_improvement_over_c0"] = imp
h0, h1 = hs[0], hs[-1]
w["P-C1"] = {"short_horizon_beats_c0_all": imp[h0]["ci_high_all"] < 0, "short_horizon_beats_c0_tight": imp[h0]["ci_high_tight"] < 0,
             "ratio_long_to_short": imp[h1]["all"] / imp[h0]["all"] if imp[h0]["all"] else None}
w["P-C1"]["holds"] = w["P-C1"]["short_horizon_beats_c0_all"] and w["P-C1"]["short_horizon_beats_c0_tight"] and (w["P-C1"]["ratio_long_to_short"] is not None and w["P-C1"]["ratio_long_to_short"] < 0.25)
pc2 = {}
for h in hs:
    a = c[h]["regimes"]["all"]["arms"]
    pc2[h] = {"A2_advantage_over_best_last_snapshot": min(a["B1"]["logloss_minus_c0"], a["B2"]["logloss_minus_c0"]) - a["A2"]["logloss_minus_c0"],
              "A2_minus_B3": a["A2"]["logloss_minus_c0"] - a["B3"]["logloss_minus_c0"],
              "A2P_advantage_over_best_last_snapshot": min(a["B1"]["logloss_minus_c0"], a["B2"]["logloss_minus_c0"]) - a["A2P"]["logloss_minus_c0"]}
w["P-C2"] = {"by_horizon": pc2, "holds_at_all_h": all(x["A2_advantage_over_best_last_snapshot"] <= 0.002 for x in pc2.values()),
             "holds_at_short_h": pc2[h0]["A2_advantage_over_best_last_snapshot"] <= 0.002}
m0 = c[h0]["regimes"]["all"]["att_last4_mass_A2"]
m1 = c[h1]["regimes"]["all"]["att_last4_mass_A2"]
w["P-C3"] = {"mass_last4_short": m0, "mass_last4_long": m1, "holds": m0 >= 0.5 and m1 < 0.3,
             "A2P_mass_last4": {h: c[h]["regimes"]["all"]["att_last4_mass_A2P"] for h in hs}}
w["selectability"] = {h: c[h]["selectability"] for h in hs}
write_result(args.out, build_manifest({"inputs": [args.s2b_control, args.s2b_test, args.s2c_test]}, [0], time.time() - t0), out)
print(json.dumps({k: out[k] for k in out}, indent=1)[:6000])
