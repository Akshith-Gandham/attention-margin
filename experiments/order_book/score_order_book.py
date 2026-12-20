import argparse
import json

import numpy as np

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
d = json.load(open(args.inp))
m = d["metrics"]
cid = m["clusters"]
names = sorted(cid, key=cid.get)
tight = np.array([k.split("_")[1] in ("AAPL", "MSFT", "INTC") for k in names])
rng = np.random.default_rng(0)
ARMS = [a for a in ("QI", "MP", "QIS", "OFI", "L1", "L2", "EW", "H2", "F", "AC", "AP", "AB") if a in m["horizons"]["16"]["arms"]]


def ratio_ci(num, den, mask=None):
    num, den = np.asarray(num, float), np.asarray(den, float)
    if mask is not None:
        num, den = num[mask], den[mask]
    est = num.sum() / den.sum()
    i = rng.integers(0, len(num), size=(args.boot, len(num)))
    b = num[i].sum(1) / den[i].sum(1)
    return {"est": float(est), "ci_low": float(np.percentile(b, 0.5)), "ci_high": float(np.percentile(b, 99.5))}


out = {"horizons": {}}
for h, H in m["horizons"].items():
    n = np.array(H["n_by_cluster"], float)
    mv = np.array(H["moves_by_cluster"], float)
    c0 = np.array(H["c0_loss"])
    e = {"retained_move_frac": float(mv.sum() / n.sum()),
         "retained_by_ticker": {t: float(mv[[k.endswith(t) for k in names]].sum() / n[[k.endswith(t) for k in names]].sum()) for t in ("AAPL", "MSFT", "INTC", "AMZN", "GOOGL")},
         "c0": {"all": float(c0.sum() / n.sum())}, "arms": {}}
    l2 = np.array(H["arms"]["L2"]["loss"])
    for a in ARMS:
        A = H["arms"][a]
        loss = np.array(A["loss"])
        r = {}
        for rg, mask in (("all", None), ("tight", tight), ("wide", ~tight)):
            r[rg] = {"ce": ratio_ci(loss, n, mask), "minus_c0": ratio_ci(loss - c0, n, mask), "minus_l2": ratio_ci(loss - l2, n, mask)}
            r[rg]["dir_acc"] = ratio_ci(A["dir_correct"], mv, mask)
        r["move_minus_l2"] = ratio_ci(np.array(A["move_loss"]) - np.array(H["arms"]["L2"]["move_loss"]), n)
        r["dir_minus_l2"] = ratio_ci(np.array(A["dir_loss"]) - np.array(H["arms"]["L2"]["dir_loss"]), n)
        if "last4" in A:
            r["att"] = {"last4_by_cluster": (np.array(A["last4"]) / n).tolist(), "ent_by_cluster": (np.array(A["ent"]) / n).tolist(),
                        "pos_mean": (np.array(A["pos"]).sum(0) / n.sum()).tolist(),
                        "n_clusters_last4_ge_0.20": int(((np.array(A["last4"]) / n) >= 0.20).sum()),
                        "last4_median": float(np.median(np.array(A["last4"]) / n)), "ent_median": float(np.median(np.array(A["ent"]) / n)),
                        "last4_min": float(np.min(np.array(A["last4"]) / n)), "last4_max": float(np.max(np.array(A["last4"]) / n))}
        e["arms"][a] = r
    out["horizons"][h] = e
H16, H128, H1024 = out["horizons"]["16"], out["horizons"]["128"], out["horizons"]["1024"]
P = {}
P["P-L1"] = bool(H16["arms"]["L2"]["tight"]["minus_c0"]["est"] <= -0.05 and H16["arms"]["L2"]["tight"]["minus_c0"]["ci_high"] < 0)
hist = [a for a in ("EW", "H2", "F", "AC", "AP", "AB") if a in ARMS]
P["P-L2"] = bool(all(not (out["horizons"][h]["arms"][a]["all"]["minus_l2"]["est"] < -0.005 and out["horizons"][h]["arms"][a]["all"]["minus_l2"]["ci_high"] < 0)
                     for h in ("16", "128") for a in hist))
g_qis = -H16["arms"]["QIS"]["all"]["minus_c0"]["est"]
g_l1 = -H16["arms"]["L1"]["all"]["minus_c0"]["est"]
P["P-L3"] = bool(g_l1 > 0 and g_qis / g_l1 >= 0.7)
P["P-L4"] = bool(H16["arms"]["AB"]["att"]["n_clusters_last4_ge_0.20"] >= 20)
bt = max(-H16["arms"][a]["tight"]["minus_c0"]["est"] for a in ARMS)
bw = max(-H16["arms"][a]["wide"]["minus_c0"]["est"] for a in ARMS)
P["P-L5"] = bool(bt > bw)
P["P-L6"] = bool(-H16["arms"]["L2"]["all"]["minus_c0"]["est"] > -H1024["arms"]["L2"]["all"]["minus_c0"]["est"])
sh = {}
for h in ("16", "128"):
    tot = -out["horizons"][h]["arms"]["AB"]["all"]["minus_l2"]["est"]
    mvg = -out["horizons"][h]["arms"]["AB"]["move_minus_l2"]["est"]
    sh[h] = mvg / tot if tot > 0 else float("nan")
P["P-L7"] = bool(all(v >= 0.7 for v in sh.values()))
P["P-L8"] = bool(-H16["arms"]["AB"]["dir_minus_l2"]["est"] < 0.01)
out["move_share_of_AB_gain_over_L2"] = sh
out["predictions"] = P
out["files"] = {"git_sha": d["manifest"]["git_sha"], "dirty": d["manifest"]["dirty"]}
write_result(args.out, build_manifest({"inp": args.inp}, [], 0.0), out)
print(json.dumps(P))
print("move share", sh)
for h, e in out["horizons"].items():
    print("h", h, "retained", round(e["retained_move_frac"], 3), {t: round(v, 3) for t, v in e["retained_by_ticker"].items()})
    print("   c0 ce", round(e["c0"]["all"], 4), {a: (round(r["all"]["minus_c0"]["est"], 4), round(r["all"]["minus_l2"]["est"], 4)) for a, r in e["arms"].items()})
