import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import hashlib
import importlib.util
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("s49", Path(__file__).with_name("49_jepa_fixes.py"))
s49 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s49)

KAPPAS = (3, 30)
DATA = {}


def make_V(kappa, d=4):
    Q, _ = np.linalg.qr(np.random.default_rng(777).standard_normal((d, d)))
    return Q @ np.diag(np.logspace(0, -np.log10(kappa), d))


def inst(seeds, V, T=6, d=4):
    Xs, os_, ps = [], [], []
    for sd in seeds:
        xx, o = s49.planted(sd, 1, T, d)
        p, ok = s49.svm_dir(xx, o)
        Xs.append(xx)
        os_.append(o[0])
        ps.append(p if ok else np.full(d, np.nan))
    X = np.array(Xs)
    xo = np.array([X[b, 0, os_[b]] for b in range(len(seeds))])
    return {"X": X, "xo": xo, "y": xo @ V.T, "o": np.array(os_), "ref": np.array(ps)}


def run(X, y, V0, p0, arm, lr, lam, steps, learn=False):
    Xs = X[:, 0]
    B, T, d = Xs.shape
    p = p0.copy()
    V = V0.copy()
    lrc = lr[:, None]
    eye = np.eye(d)
    if arm == "A":
        mt, vt = np.zeros_like(p), np.zeros_like(p)
        mV, vV = np.zeros_like(V), np.zeros_like(V)
    for i in range(1, steps + 1):
        z = (Xs @ p[:, :, None])[..., 0]
        z -= z.max(-1, keepdims=True)
        s = np.exp(z)
        s /= s.sum(-1, keepdims=True)
        mx = (s[:, None, :] @ Xs)[:, 0, :]
        r = (V @ mx[:, :, None])[..., 0] - y
        u = (r[:, None, :] @ V)[:, 0, :]
        if arm == "DV":
            g = u
        else:
            xu = (Xs @ u[:, :, None])[..., 0]
            gl = ((s * xu)[:, None, :] @ Xs)[:, 0, :] - mx * (mx * u).sum(-1, keepdims=True)
            if arm == "N":
                F = (Xs * s[..., None]).swapaxes(-1, -2) @ Xs - mx[:, :, None] * mx[:, None, :] + lam[:, None, None] * eye
                g = np.linalg.solve(F, gl[..., None])[..., 0]
            else:
                g = gl
        if learn:
            gV = r[:, :, None] * mx[:, None, :]
        if arm == "A":
            mt = 0.9 * mt + 0.1 * g
            vt = 0.999 * vt + 0.001 * g * g
            p = p - lrc * (mt / (1 - 0.9**i)) / (np.sqrt(vt / (1 - 0.999**i)) + 1e-8)
            if learn:
                mV = 0.9 * mV + 0.1 * gV
                vV = 0.999 * vV + 0.001 * gV * gV
                V = V - lr[:, None, None] * (mV / (1 - 0.9**i)) / (np.sqrt(vV / (1 - 0.999**i)) + 1e-8)
        else:
            p = p - lrc * g
            if learn:
                V = V - lr[:, None, None] * gV
    return p, V


def final_state(X, V, p, o, y):
    Xs = X[:, 0]
    z = (Xs @ p[:, :, None])[..., 0]
    z -= z.max(-1, keepdims=True)
    s = np.exp(z)
    s /= s.sum(-1, keepdims=True)
    mx = (s[:, None, :] @ Xs)[:, 0, :]
    r = (V @ mx[:, :, None])[..., 0] - y
    return s, mx, 0.5 * (r**2).sum(1)


def configs(arm):
    if arm in ("L", "D", "DV"):
        return [(lr, 0.0) for lr in s49.LRS_GD]
    if arm == "A":
        return [(lr, 0.0) for lr in s49.LRS_A]
    return [(lr, float(arm.split(":")[1])) for lr in s49.LRS_N]


def tile(a, C):
    return np.tile(a, (C,) + (1,) * (a.ndim - 1))


def do_unit(task):
    mode, kappa, st, arm, steps = task
    t0 = time.time()
    V = make_V(kappa)
    tun, sco = DATA[kappa]["tune"], DATA[kappa]["score"]
    learn = mode == "b"
    cf = configs(arm)
    base = arm[0] if arm != "DV" else "DV"

    def go(ins, cfgs):
        C, B = len(cfgs), len(ins["X"])
        X, y = tile(ins["X"], C), tile(ins["y"], C)
        p0 = tile(s49.starts(ins["X"], ins["xo"][:, None, :], st), C)
        V0 = np.tile((np.eye(4) if learn else V)[None], (C * B, 1, 1))
        lr = np.repeat([c[0] for c in cfgs], B)
        lam = np.repeat([c[1] for c in cfgs], B)
        with np.errstate(all="ignore"):
            p, Vf = run(X, y, V0, p0, base, lr, lam, steps, learn)
            s, mx, loss = final_state(X, Vf, p, tile(ins["o"], C), y)
        return p, s, mx, loss, C, B

    p, s, mx, loss, C, B = go(tun, cf)
    if learn:
        sc = np.where(np.isfinite(loss), loss, np.inf).reshape(C, B)
        crit = np.median(sc, axis=1)
        order = sorted(range(C), key=lambda i: (crit[i], cf[i][0], -cf[i][1]))
        tune_val = float(crit[order[0]])
    else:
        ref = tile(tun["ref"], C)
        ok = np.array([s49.cosv(p[b], ref[b]) >= 0.95 if np.isfinite(ref[b]).all() else False for b in range(len(p))]).reshape(C, B)
        crit = ok.sum(1)
        order = sorted(range(C), key=lambda i: (-crit[i], cf[i][0], -cf[i][1]))
        tune_val = int(crit[order[0]])
    best = order[0]
    p, s, mx, loss, C, B = go(sco, [cf[best]])
    ref = sco["ref"]
    valid = np.isfinite(ref).all(1)
    cs = np.array([s49.cosv(p[b], ref[b]) if valid[b] else np.nan for b in range(B)])
    m = {"lr": cf[best][0], "lam": cf[best][1], "tune_val": tune_val, "n": int(valid.sum()), "pass": int((cs[valid] >= 0.95).sum()),
         "median_cos": float(np.nanmedian(cs)), "trap_frac": float((s.argmax(1) != sco["o"]).mean()),
         "median_mx_err": float(np.nanmedian(np.linalg.norm(mx - sco["xo"], axis=1))), "median_loss": float(np.nanmedian(np.where(np.isfinite(loss), loss, np.nan))),
         "top_is_planted": int((s.argmax(1) == sco["o"]).sum())}
    return f"{mode}|k{kappa}|{st}|{arm}", {"by_cfg": [m], "secs": time.time() - t0}


def init(d):
    global DATA
    DATA = d


def selftest():
    g = np.random.default_rng(3)
    B, T, d = 6, 6, 4
    X = g.standard_normal((B, 1, T, d))
    y = X[:, :, 2, :]
    p0 = g.standard_normal((B, d)) * 0.3
    lr = np.full(B, 0.1)
    lam = np.full(B, 1e-4)
    I = np.tile(np.eye(d)[None], (B, 1, 1))
    for a, b in (("L", "L"), ("DV", "D"), ("N", "N"), ("A", "A")):
        pa, _ = run(X, y[:, 0], I, p0, a, lr if a != "A" else lr * 0.1, lam, 300)
        pb = s49.run(X, y, p0, b, lr if a != "A" else lr * 0.1, lam, 300)
        e = np.abs(pa - pb).max()
        print("selftest", a, "vs script 49", e)
        assert e < 1e-12
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--out")
    ap.add_argument("--partial")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        raise SystemExit
    from attnmargin.manifest import build_manifest, write_result

    t0 = time.time()
    cfg = {"steps": args.steps, "lrs_gd": s49.LRS_GD, "lrs_a": s49.LRS_A, "lrs_n": s49.LRS_N, "lams": s49.LAMS, "kappas": KAPPAS, "v": 1}
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    part = Path(args.partial)
    done = {}
    if part.exists():
        pj = json.loads(part.read_text())
        if pj.get("key") == key:
            done = pj["units"]
            print(f"resume: {len(done)} units already done", flush=True)
    data = {k: {"tune": inst(range(100, 110), make_V(k)), "score": inst(range(30), make_V(k))} for k in KAPPAS}
    narms = tuple(f"N:{lm:g}" for lm in s49.LAMS)
    tasks = [("a", k, st, a, args.steps) for k in KAPPAS for st in ("off", "zero") for a in (*narms, "A", "L", "DV")]
    tasks += [("b", 3, st, a, args.steps) for st in ("off", "zero") for a in (*narms, "A", "L")]
    tasks = [t for t in tasks if f"{t[0]}|k{t[1]}|{t[2]}|{t[3]}" not in done]
    n0 = len(done)
    tot = n0 + len(tasks)
    with Pool(args.workers, initializer=init, initargs=(data,)) as pool:
        for k, (name, res) in enumerate(pool.imap_unordered(do_unit, tasks, 1), 1):
            done[name] = res
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps({"key": key, "units": done}))
            os.replace(tmp, part)
            el = time.time() - t0
            m = res["by_cfg"][0]
            print(f"[values] {n0 + k}/{tot} {name} unit {res['secs']:.0f}s elapsed {el:.0f}s eta {el / k * (len(tasks) - k):.0f}s", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in m.items() if a in ("lr", "lam", "pass", "n", "trap_frac", "median_loss", "tune_val")}, flush=True)
    if len(done) == tot:
        nt = {}
        for mode in ("a", "b"):
            for ck in sorted({k.rsplit("|", 1)[0] for k in done if k.startswith(mode + "|") and "|N:" in k}):
                c = [(done[k]["by_cfg"][0], k) for k in done if k.startswith(ck + "|N:")]
                if mode == "a":
                    mm = sorted(c, key=lambda t: (-t[0]["tune_val"], t[0]["lr"], -t[0]["lam"]))[0]
                else:
                    mm = sorted(c, key=lambda t: (t[0]["tune_val"], t[0]["lr"], -t[0]["lam"]))[0]
                nt[ck] = {"lam": mm[0]["lam"], "lr": mm[0]["lr"], "unit": mm[1]}
        write_result(args.out, build_manifest(cfg, [0], time.time() - t0), {"units": done, "n_tuned": nt})
        print("done", round(time.time() - t0), "s", flush=True)
    else:
        print("incomplete", len(done), tot, flush=True)
