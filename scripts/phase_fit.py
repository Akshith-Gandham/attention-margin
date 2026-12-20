import argparse
import json

import numpy as np
from scipy.optimize import minimize

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--scans", nargs="+", required=True)
ap.add_argument("--pred", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
rng = np.random.default_rng(0)
pred = json.load(open(args.pred))["metrics"]["cells"]


def fit(x, y):
    def nll(b):
        z = b[0] + b[1] * x
        return float(np.sum(np.logaddexp(0, z) - y * z))
    b0 = np.array([0.0, -10.0])
    r = minimize(nll, b0, method="BFGS")
    return -r.x[0] / r.x[1], r.x


out, files = {}, {}
for f in args.scans:
    d = json.load(open(f))
    cfg = d["manifest"]["config"]
    key = f"T{cfg['T']}_rho{cfg['rho']}_d{cfg['d']}"
    m = d["metrics"]
    x, y = [], []
    for ia, n in enumerate(m["n"]):
        fl = np.array(m["flags"][str(ia)], dtype=float)
        x += [n / cfg["d"]] * len(fl)
        y += list(fl)
    x, y = np.array(x), np.array(y)
    a50, par = fit(x, y)
    bs = []
    for _ in range(args.boot):
        i = rng.integers(0, len(x), len(x))
        try:
            bs.append(fit(x[i], y[i])[0])
        except Exception:
            pass
    pc = pred[f"{cfg['T']}:{cfg['rho']}"]["mean"]
    rel = a50 / pc - 1
    brel = np.array(bs) / pc - 1
    out[key] = {"alpha50": float(a50), "alpha_c": pc, "rel_err": float(rel),
                "ci_low": float(np.percentile(brel, 0.5)), "ci_high": float(np.percentile(brel, 99.5)),
                "n_trials": int(len(x)), "slope": float(par[1]), "d": cfg["d"], "T": cfg["T"], "rho": cfg["rho"],
                "n_boot": len(bs), "frac_lo": float(y[x <= np.sort(np.unique(x))[1]].mean()),
                "frac_hi": float(y[x >= np.sort(np.unique(x))[-2]].mean())}
    files[key] = {"git_sha": d["manifest"]["git_sha"], "dirty": d["manifest"]["dirty"]}
    print(key, "a50", round(a50, 4), "pred", round(pc, 4), "rel", round(rel * 100, 3), "%", [round(out[key]["ci_low"] * 100, 2), round(out[key]["ci_high"] * 100, 2)])
write_result(args.out, build_manifest({"scans": args.scans, "pred": args.pred}, [], 0.0), {"fits": out, "files": files})
