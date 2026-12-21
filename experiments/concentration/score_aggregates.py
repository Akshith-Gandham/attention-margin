import argparse
import json

import numpy as np

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--over", default="results/test_over_b4_rho2.json")
ap.add_argument("--table", default="results/concentration_table.json")
ap.add_argument("--out", required=True)
args = ap.parse_args()

rows = json.load(open(args.over))["metrics"]["rows"]
steps = sorted(rows[0]["snaps"], key=int)
med = {s: float(np.median([r["snaps"][s]["norm_p"] for r in rows])) for s in steps}
acc = {s: float(np.median([r["snaps"][s]["acc_test"] for r in rows])) for s in steps}
peak = max(steps, key=lambda s: acc[s])
after = [acc[s] for s in steps if int(s) >= int(peak)]
dyn = {
    "norm_median": {s: med[s] for s in ("5", "1000", "1000000") if s in med},
    "acc_peak_step": int(peak),
    "acc_peak": acc[peak],
    "max_rise_after_peak": float(max([b - a for a, b in zip(after, after[1:], strict=False)] + [0.0])),
    "acc_final": acc[steps[-1]],
    "n_seeds": len(rows),
}

cells = json.load(open(args.table))["metrics"]["cells"]
hi = [c for c in cells.values() if c["kappa"] >= 0.5]
pos = [c for c in cells.values() if c["kappa"] > 0]
zero = [c for c in cells.values() if c["kappa"] == 0]
ratios = [c["b_loss"] / c["b_acc"] for c in hi if c["b_acc"] > 0]
tab = {
    "n_cells": len(cells),
    "n_cells_kappa_ge_half": len(hi),
    "n_in_0p3_3": int(sum(0.3 <= c["b_acc"] <= 3 for c in hi)),
    "median_b_acc_kappa_ge_half": float(np.median([c["b_acc"] for c in hi])),
    "all_positive_when_kappa_pos": bool(all(c["b_acc"] > 0 for c in pos)),
    "all_zero_when_kappa_zero": bool(all(c["b_acc"] == 0 for c in zero)),
    "all_zero_kappa_monotone_down": bool(all(c["monotone_down_acc"] for c in zero)),
    "ratio_loss_to_acc_min": float(min(ratios)),
    "ratio_loss_to_acc_max": float(max(ratios)),
    "b_loss_ge_b_acc_all": bool(all(c["b_loss"] >= c["b_acc"] for c in cells.values())),
    "n_b1_within_0p01": int(sum(c["acc_max"] - c["acc_b1"] <= 0.01 for c in hi)),
}
write_result(args.out, build_manifest({"over": args.over, "table": args.table}, [], 0.0), {"dynamics_rho2": dyn, "table": tab})
