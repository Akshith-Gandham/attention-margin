import json
import sys

import numpy as np

ref, other = sys.argv[1], sys.argv[2]
a = json.load(open(ref))["metrics"]["rows"]
b = json.load(open(other))["metrics"]["rows"]
tol = {"M": 0.02, "F": 0.02, "F_test": 0.02, "cos_plant": 0.05, "cos_score": 0.05}
worst = {k: 0.0 for k in list(tol) + ["dlog_norm"]}
fails = []
for x, y in zip(a, b):
    assert x["rho"] == y["rho"] and x["seed"] == y["seed"]
    for t, sx in x["snaps"].items():
        sy = y["snaps"][t]
        for k in tol:
            if np.isnan(sx[k]) or np.isnan(sy[k]):
                continue
            dk = abs(sx[k] - sy[k])
            worst[k] = max(worst[k], dk)
            if dk > tol[k]:
                fails.append((x["rho"], x["seed"], t, k, round(dk, 4)))
        dl = abs(np.log(sx["norm_p"]) - np.log(sy["norm_p"]))
        worst["dlog_norm"] = max(worst["dlog_norm"], dl)
        if dl > 0.1:
            fails.append((x["rho"], x["seed"], t, "dlog_norm", round(dl, 4)))
print("worst abs differences:", {k: round(v, 4) for k, v in worst.items()})
print("tolerance violations:", len(fails))
for f in fails[:20]:
    print(" ", f)
