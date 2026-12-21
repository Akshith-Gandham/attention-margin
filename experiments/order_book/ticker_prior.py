import argparse
from pathlib import Path

import numpy as np

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache/stage2c")
ap.add_argument("--test", default="results/order_book_test.json")
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
T, STEP = 32, 8
DEV_DAYS = ["01302019", "03272019"]
TEST_DAYS = ["07302019", "08302019", "10302019", "12302019", "01302020"]
TICK = ["AAPL", "MSFT", "INTC", "AMZN", "GOOGL"]
HS = [16, 128, 1024, 8192]


def windows(day, tk, h):
    h = h // 8
    z = np.load(Path(args.cache) / f"{day}_{tk}.npz")
    S, mid, valid = z["S"].astype(np.float64), z["mid"], z["valid"]
    n = len(S)
    ends = np.arange(T - 1, n - h, STEP)
    vc = np.concatenate([[0], np.cumsum(~valid)])
    ok = (vc[ends + 1] - vc[ends + 1 - T] == 0) & valid[ends + h]
    ends = ends[ok]
    d = mid[ends + h] - mid[ends]
    y = np.where(np.abs(d) < 1e-9, 1, np.where(d > 0, 2, 0)).astype(np.int64)
    spread = S[ends, 5] - S[ends, 0]
    return y, spread


tj = __import__("json").load(open(args.test))["metrics"]
cid = tj["clusters"]
names = sorted(cid, key=cid.get)
ncl = len(names)
tight = np.array([k.split("_")[1] in ("AAPL", "MSFT", "INTC") for k in names])
rng = np.random.default_rng(0)


def ratio_ci(num, den, mask=None):
    num, den = np.asarray(num, float), np.asarray(den, float)
    if mask is not None:
        num, den = num[mask], den[mask]
    est = num.sum() / den.sum()
    i = rng.integers(0, len(num), size=(args.boot, len(num)))
    b = num[i].sum(1) / den[i].sum(1)
    return {"est": float(est), "ci_low": float(np.percentile(b, 0.5)), "ci_high": float(np.percentile(b, 99.5))}


ARMS = ["QI", "MP", "QIS", "OFI", "L1", "L2", "EW", "H2", "F", "AC", "AP", "AB"]
out = {"horizons": {}}
for h in HS:
    tr = {tk: [windows(d, tk, h) for d in DEV_DAYS] for tk in TICK}
    ytr_all = np.concatenate([y for tk in TICK for y, _ in tr[tk]])
    pool = np.bincount(ytr_all, minlength=3) / len(ytr_all)
    pt, pts, cuts = {}, {}, {}
    for tk in TICK:
        y = np.concatenate([a for a, _ in tr[tk]])
        sp = np.concatenate([b for _, b in tr[tk]])
        pt[tk] = np.bincount(y, minlength=3) / len(y)
        c = np.quantile(sp, [1 / 3, 2 / 3])
        cuts[tk] = c
        b = np.searchsorted(c, sp, side="right")
        pts[tk] = [(np.bincount(y[b == k], minlength=3) + 0.5) / ((b == k).sum() + 1.5) for k in range(3)]
    n = np.zeros(ncl)
    mv = np.zeros(ncl)
    l0 = np.zeros(ncl)
    lpt = np.zeros(ncl)
    lpts = np.zeros(ncl)
    for day in TEST_DAYS:
        for tk in TICK:
            k = cid[f"{day}_{tk}"]
            y, sp = windows(day, tk, h)
            b = np.searchsorted(cuts[tk], sp, side="right")
            n[k] = len(y)
            mv[k] = (y != 1).sum()
            l0[k] = -np.log(pool[y]).sum()
            lpt[k] = -np.log(pt[tk][y]).sum()
            pp = np.array([pts[tk][j] for j in range(3)])
            lpts[k] = -np.log(pp[b, y]).sum()
    H = tj["horizons"][str(h)]
    assert np.array_equal(n, np.array(H["n_by_cluster"])), h
    assert np.array_equal(mv, np.array(H["moves_by_cluster"])), h
    assert np.allclose(l0, np.array(H["c0_loss"]), atol=1e-6 * max(1.0, l0.sum())), h
    e = {"pooled_prior_ce": float(l0.sum() / n.sum()), "pt_ce": float(lpt.sum() / n.sum()), "pts_ce": float(lpts.sum() / n.sum()),
         "move_rate_by_ticker": {tk: float(pt[tk][0] + pt[tk][2]) for tk in TICK}, "baselines": {}, "arms": {}}
    for nm, lb in (("PT", lpt), ("PTS", lpts)):
        e["baselines"][nm] = {rg: {"minus_pooled": ratio_ci(lb - l0, n, m)} for rg, m in (("all", None), ("tight", tight), ("wide", ~tight))}
    for a in ARMS:
        loss = np.array(H["arms"][a]["loss"])
        e["arms"][a] = {rg: {"minus_pooled": ratio_ci(loss - l0, n, m), "minus_pt": ratio_ci(loss - lpt, n, m), "minus_pts": ratio_ci(loss - lpts, n, m)}
                        for rg, m in (("all", None), ("tight", tight), ("wide", ~tight))}
    out["horizons"][str(h)] = e
    print(h, round(e["pooled_prior_ce"], 4), round(e["pt_ce"], 4), round(e["pts_ce"], 4), {tk: round(v, 3) for tk, v in e["move_rate_by_ticker"].items()}, flush=True)


def lo(h, a, ref):
    r = out["horizons"][h]["arms"][a]["all"][ref]
    return r["ci_high"] < 0


P = {}
P["P-T1"] = bool(out["horizons"]["16"]["baselines"]["PT"]["all"]["minus_pooled"]["ci_high"] < 0)
P["P-T2"] = lo("16", "L2", "minus_pt")
P["P-T3"] = lo("16", "AB", "minus_pt")
P["P-T4"] = lo("16", "AB", "minus_pts")
P["P-T5"] = lo("16", "QIS", "minus_pt")
P["P-T6"] = bool(not any(lo("128", a, "minus_pt") for a in ARMS))
out["predictions"] = P
write_result(args.out, build_manifest({"test": args.test, "cache": args.cache}, [], 0.0), out)
print(P)
