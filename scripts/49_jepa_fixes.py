import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize

LRS_GD = tuple(float(v) for v in np.logspace(-2, np.log10(30.0), 24))
LRS_A = tuple(float(v) for v in np.logspace(-3, np.log10(3.0), 24))
LRS_N = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
LAMS = (1e-2, 1e-4, 1e-6, 1e-8)
OBT = {"L": (0.03, 0.1, 0.3, 1.0, 3.0, 10.0), "D": (0.03, 0.1, 0.3, 1.0, 3.0, 10.0), "A": (0.003, 0.01, 0.03, 0.1, 0.3, 1.0), "N": LRS_N}
ARMS = ("L", "D", "A", "N")
DATA = {}


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def newton_D(x, y, it=200):
    d = x.shape[1]
    p = np.zeros(d)
    for _ in range(it):
        s = softmax(x @ p)
        m = s @ x
        g = m - y
        if np.linalg.norm(g) < 1e-13:
            break
        H = (x.T * s) @ x - np.outer(m, m)
        step = np.linalg.pinv(H, rcond=1e-12) @ g
        t = 1.0
        f0 = np.log(np.exp(x @ p).sum()) - y @ p
        while t > 1e-12:
            q = p - t * step
            if np.log(np.exp(x @ q).sum()) - y @ q <= f0 - 1e-4 * t * (g @ step):
                break
            t *= 0.5
        p = q
    return p


def svm_dir(X, o, eq=None):
    A = np.concatenate([X[i, o[i]][None, :] - np.delete(X[i], o[i], axis=0) for i in range(len(X))]) if eq is None else eq[0]
    d = A.shape[1]
    cons = [{"type": "ineq", "fun": lambda p, A=A: A @ p - 1.0, "jac": lambda p, A=A: A}]
    if eq is not None and len(eq[1]):
        E = eq[1]
        cons.append({"type": "eq", "fun": lambda p, E=E: E @ p, "jac": lambda p, E=E: E})
    r = minimize(lambda p: 0.5 * p @ p, np.ones(d) * 0.1, jac=lambda p: p, constraints=cons, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    return r.x, r.success


def cosv(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def run(X, y, p0, arm, lr, lam, steps):
    B, n, T, d = X.shape
    p = p0.copy()
    lrc = lr[:, None]
    eye = np.eye(d)
    if arm == "A":
        mt = np.zeros_like(p)
        vt = np.zeros_like(p)
    for i in range(1, steps + 1):
        z = (X @ p[:, None, :, None])[..., 0]
        z -= z.max(-1, keepdims=True)
        s = np.exp(z)
        s /= s.sum(-1, keepdims=True)
        m = (s[:, :, None, :] @ X)[:, :, 0, :]
        v = m - y
        if arm == "D":
            g = v.mean(1)
        else:
            u = (X @ v[..., None])[..., 0]
            gl = (((s * u)[:, :, None, :] @ X)[:, :, 0, :] - m * (m * v).sum(-1, keepdims=True)).mean(1)
            if arm == "N":
                Xf = X.reshape(B, n * T, d)
                F = (Xf * (s / n).reshape(B, n * T, 1)).swapaxes(-1, -2) @ Xf - m.swapaxes(-1, -2) @ m / n + lam[:, None, None] * eye
                g = np.linalg.solve(F, gl[..., None])[..., 0]
            else:
                g = gl
        if arm == "A":
            mt = 0.9 * mt + 0.1 * g
            vt = 0.999 * vt + 0.001 * g * g
            p = p - lrc * (mt / (1 - 0.9**i)) / (np.sqrt(vt / (1 - 0.999**i)) + 1e-8)
        else:
            p = p - lrc * g
    return p


def final_s(X, p):
    return softmax((X @ p[:, None, :, None])[..., 0])


def starts(X, y, st):
    B, n, T, d = X.shape
    if st == "zero":
        return np.zeros((B, d))
    out = []
    for b in range(B):
        tok = X[b].reshape(-1, d)
        far = tok[np.argmax(np.linalg.norm(tok - y[b].mean(0), axis=1))]
        v = tok.mean(0) - far
        out.append(-6 * v / (np.linalg.norm(v) + 1e-12))
    return np.array(out)


def kb_inst(seeds, T=6, d=4):
    Xs, ys, ps = [], [], []
    for sd in seeds:
        g = np.random.default_rng(sd)
        xx = g.standard_normal((T, d))
        w = g.dirichlet(np.ones(T))
        yy = w @ xx
        Xs.append(xx)
        ys.append(yy)
        ps.append(newton_D(xx, yy))
    return {"X": np.array(Xs)[:, None], "y": np.array(ys)[:, None], "ref": np.array(ps), "o": None}


def planted(seed, n, T, d):
    g = np.random.default_rng(seed)
    xx = g.standard_normal((n, T, d))
    ps = g.standard_normal(d)
    return xx, np.argmax(xx @ ps, axis=1)


def kc_inst(seeds, n, T, d):
    Xs, os_, ps = [], [], []
    for sd in seeds:
        xx, o = planted(sd, n, T, d)
        p, ok = svm_dir(xx, o)
        Xs.append(xx)
        os_.append(o)
        ps.append(p if ok else np.full(d, np.nan))
    X = np.array(Xs)
    y = np.array([[X[b, i, os_[b][i]] for i in range(n)] for b in range(len(seeds))])
    return {"X": X, "y": y, "ref": np.array(ps), "o": np.array(os_)}


def kd_inst(seeds, mu, T=5, d=8):
    Xs, ys, ph, fok = [], [], [], []
    for sd in seeds:
        g = np.random.default_rng(sd)
        xx = g.standard_normal((T, d))
        yy = mu[0] * xx[0] + mu[1] * xx[1]
        sup = []
        for a in range(T):
            c = np.zeros(T)
            c[a] = -1
            r = linprog(c, A_eq=np.vstack([xx.T, np.ones(T)]), b_eq=np.concatenate([yy, [1.0]]), bounds=[(0, None)] * T, method="highs")
            sup.append(r.status == 0 and -r.fun > 1e-9)
        fok.append(sup == [True, True, False, False, False])
        A = np.array([xx[0] - xx[t] for t in range(2, T)])
        E = (xx[0] - xx[1])[None, :]
        p, ok = svm_dir(None, None, eq=(A, E))
        Xs.append(xx)
        ys.append(yy)
        ph.append(p / np.linalg.norm(p) if ok else np.full(d, np.nan))
    return {"X": np.array(Xs)[:, None], "y": np.array(ys)[:, None], "ref": np.array(ph), "o": None, "mu": list(mu), "face_ok": int(sum(fok))}


def build_data():
    D = {}
    for kind, spec in (("kb", None), ("kcn1", (1, 6, 4)), ("kcm", (20, 6, 12))):
        if kind == "kb":
            D[kind] = {"tune": kb_inst(range(100, 110)), "score": kb_inst(range(50))}
        else:
            D[kind] = {"tune": kc_inst(range(100, 110), *spec), "score": kc_inst(range(30), *spec)}
    for name, mu in (("half", (0.5, 0.5)), ("third", (1 / 3, 2 / 3))):
        D["kd_" + name] = {"tune": kd_inst(range(100, 110), mu), "score": kd_inst(range(30), mu)}
    xo = np.array([[0.0, 0.2], [10.0, 0.0], [-1.0, 0.0]])
    po, _ = svm_dir(xo[None], np.array([0]))
    D["obtuse"] = {"x": xo, "p_svm": po}
    return D


def lane_pass(kind, inst, p, strict=True):
    X, y, ref = inst["X"], inst["y"], inst["ref"]
    if kind == "kb":
        return np.linalg.norm(p - ref, axis=1) / np.linalg.norm(ref, axis=1) <= 1e-6
    c = np.array([cosv(p[b], ref[b]) if np.isfinite(ref[b]).all() else np.nan for b in range(len(p))])
    ok = c >= 0.95
    if kind.startswith("kd") and strict:
        s = final_s(X, p)[:, 0]
        mu = inst["mu"]
        e = np.abs(s[:, 0] / (s[:, 0] + s[:, 1]) - mu[0]) + np.abs(s[:, 1] / (s[:, 0] + s[:, 1]) - mu[1])
        ok = ok & (e <= 0.02)
    return ok


def score_metrics(kind, inst, p):
    X, ref = inst["X"], inst["ref"]
    ok = lane_pass(kind, inst, p)
    valid = np.isfinite(ref).all(1)
    out = {"pass": int(ok[valid].sum()), "n": int(valid.sum())}
    if kind == "kb":
        out["median_rel_err"] = float(np.median(np.linalg.norm(p - ref, axis=1) / np.linalg.norm(ref, axis=1)))
    else:
        cs = [cosv(p[b], ref[b]) for b in range(len(p)) if valid[b]]
        out["median_cos"] = float(np.median(cs))
        out["pass_cos"] = int(sum(c >= 0.95 for c in cs))
        if inst["o"] is not None:
            s = final_s(X, p)
            out["trap_frac"] = float(np.mean([(np.argmax(s[b], axis=1) != inst["o"][b]).mean() for b in range(len(p))]))
        if kind.startswith("kd"):
            s = final_s(X, p)[:, 0]
            e = np.abs(s[:, 0] / (s[:, 0] + s[:, 1]) - inst["mu"][0]) + np.abs(s[:, 1] / (s[:, 0] + s[:, 1]) - inst["mu"][1])
            out["pass_l1"] = int((e <= 0.02).sum())
            out["median_l1"] = float(np.median(e))
            out["minimal_face_lp_ok"] = inst["face_ok"]
    return out


def configs(arm):
    if arm in ("L", "D"):
        return [(lr, 0.0) for lr in LRS_GD]
    if arm == "A":
        return [(lr, 0.0) for lr in LRS_A]
    return [(lr, float(arm.split(":")[1])) for lr in LRS_N]


def stack(inst, cfgs, st):
    C, B = len(cfgs), len(inst["X"])
    X = np.tile(inst["X"], (C, 1, 1, 1))
    y = np.tile(inst["y"], (C, 1, 1))
    p0 = np.tile(starts(inst["X"], inst["y"], st), (C, 1))
    lr = np.repeat([c[0] for c in cfgs], B)
    lam = np.repeat([c[1] for c in cfgs], B)
    return X, y, p0, lr, lam


def tuned(cfgs, passes):
    order = sorted(range(len(cfgs)), key=lambda i: (-passes[i], cfgs[i][0], -cfgs[i][1]))
    return order[0]


def do_unit(task):
    check, st, arm, steps = task
    t0 = time.time()
    if check == "obtuse":
        o = DATA["obtuse"]
        cf = [(lr, lam) for lam in (LAMS if arm == "N" else (0.0,)) for lr in OBT[arm]]
        B = len(cf)
        X = np.tile(o["x"][None, None], (B, 1, 1, 1))
        y = np.tile(o["x"][0][None, None], (B, 1, 1))
        p = run(X, y, np.zeros((B, 2)), arm, np.array([c[0] for c in cf]), np.array([c[1] for c in cf]), steps)
        s = final_s(X, p)
        res = [{"lr": c[0], "lam": c[1], "cos": cosv(p[i], o["p_svm"]), "top_is_target": bool(np.argmax(s[i, 0]) == 0)} for i, c in enumerate(cf)]
        return f"obtuse|{st}|{arm}", {"runs": res, "secs": time.time() - t0}
    tun, sco = DATA[check]["tune"], DATA[check]["score"]
    cf = configs(arm)
    X, y, p0, lr, lam = stack(tun, cf, st)
    p = run(X, y, p0, arm[0], lr, lam, steps)
    Bt = len(tun["X"])
    ok = lane_pass(check, {**tun, "X": X, "y": y, "ref": np.tile(tun["ref"], (len(cf), 1))}, p, strict=False).reshape(len(cf), Bt)
    passes = np.nansum(ok & np.isfinite(tun["ref"]).all(1)[None, :], axis=1)
    best = tuned(cf, passes)
    idx = [best]
    use = [cf[i] for i in idx]
    Xs, ys, ps0, lrs, lams = stack(sco, use, st)
    q = run(Xs, ys, ps0, arm[0], lrs, lams, steps)
    Bs = len(sco["X"])
    res = {"tuned": {"lr": cf[best][0], "lam": cf[best][1], "tune_pass": int(passes[best])}, "by_cfg": []}
    for k, c in enumerate(use):
        m = score_metrics(check, sco, q[k * Bs:(k + 1) * Bs])
        m.update({"lr": c[0], "lam": c[1], "tune_pass": int(passes[idx[k]])})
        res["by_cfg"].append(m)
    res["secs"] = time.time() - t0
    return f"{check}|{st}|{arm}", res


def init(d):
    global DATA
    DATA = d


def selftest():
    g = np.random.default_rng(5)
    X = g.standard_normal((6, 3, 6, 4))
    y = np.einsum("bnt,bntd->bnd", softmax(g.standard_normal((6, 3, 6))), X)
    p0 = g.standard_normal((6, 4)) * 0.3
    lr = np.full(6, 0.1)

    def gd47(X, y, p0, lr, steps, loss):
        p = p0.copy()
        for _ in range(steps):
            z = np.einsum("bntd,bd->bnt", X, p)
            z -= z.max(-1, keepdims=True)
            s = np.exp(z)
            s /= s.sum(-1, keepdims=True)
            m = np.einsum("bnt,bntd->bnd", s, X)
            v = m - y
            if loss == "D":
                gg = v.mean(1)
            else:
                u = np.einsum("bntd,bnd->bnt", X, v)
                gg = (np.einsum("bnt,bnt,bntd->bnd", s, u, X) - m * (m * v).sum(-1, keepdims=True)).mean(1)
            p = p - lr * gg
        return p

    for a in ("L", "D"):
        e = np.abs(run(X, y, p0, a, lr, np.zeros(6), 300) - gd47(X, y, p0, 0.1, 300, a)).max()
        print("selftest", a, "max abs diff vs script 47", e)
        assert e < 1e-12
    X1, y1 = X[:, :1], y[:, :1]
    pn = run(X1, y1, p0, "N", lr, np.full(6, 1e-12), 100)
    pd = run(X1, y1, p0, "D", lr, np.zeros(6), 100)
    e = np.abs(pn - pd).max()
    print("selftest N(lam=1e-12, n=1) vs D max abs diff", e)
    assert e < 1e-6
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--out")
    ap.add_argument("--partial")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        raise SystemExit
    from attnmargin.manifest import build_manifest, write_result

    t0 = time.time()
    cfg = {"steps": args.steps, "lrs_gd": LRS_GD, "lrs_a": LRS_A, "lrs_n": LRS_N, "lams": LAMS, "v": 2}
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    part = Path(args.partial)
    done = {}
    if part.exists():
        pj = json.loads(part.read_text())
        if pj.get("key") == key:
            done = pj["units"]
            print(f"resume: {len(done)} units already done", flush=True)
    data = build_data()
    print(f"data built {time.time() - t0:.0f}s", flush=True)
    narms = tuple(f"N:{lm:g}" for lm in LAMS)
    tasks = [(c, st, a, args.steps) for c, st in (("kcm", "zero"), ("kcm", "off"), ("kcn1", "zero"), ("kcn1", "off"), ("kb", "zero"), ("kb", "off"), ("kd_half", "zero"), ("kd_third", "zero")) for a in (*narms, "A", "L", "D")]
    tasks += [("obtuse", "zero", a, args.steps) for a in ARMS]
    tasks = [t for t in tasks if f"{t[0]}|{t[1]}|{t[2]}" not in done and (not args.only or t[0] in args.only.split(","))]
    n0 = len(done)
    tot = n0 + len(tasks)
    with Pool(args.workers, initializer=init, initargs=(data,)) as pool:
        for k, (name, res) in enumerate(pool.imap_unordered(do_unit, tasks), 1):
            done[name] = res
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps({"key": key, "units": done}))
            os.replace(tmp, part)
            el = time.time() - t0
            print(f"[fix] {n0 + k}/{tot} {name} unit {res['secs']:.0f}s elapsed {el:.0f}s eta {el / k * (len(tasks) - k):.0f}s", flush=True)
            if "by_cfg" in res:
                for m in res["by_cfg"]:
                    print("   ", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in m.items() if a in ("lr", "lam", "pass", "n", "trap_frac", "median_cos", "tune_pass", "pass_both")}, flush=True)
    if len(done) == tot:
        ntuned = {}
        for cs in sorted({k.rsplit("|", 1)[0] for k in done if "|N:" in k}):
            c = [(done[k]["by_cfg"][0], k) for k in done if k.startswith(cs + "|N:")]
            m = sorted(c, key=lambda t: (-t[0]["tune_pass"], t[0]["lr"], -t[0]["lam"]))[0]
            ntuned[cs] = {"lam": m[0]["lam"], "lr": m[0]["lr"], "unit": m[1]}
        write_result(args.out, build_manifest(cfg, [0], time.time() - t0), {"units": done, "n_tuned": ntuned})
        print("done", round(time.time() - t0), "s", flush=True)
    else:
        print("incomplete", len(done), tot, flush=True)
