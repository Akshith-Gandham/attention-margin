import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import time

import numpy as np
from scipy.optimize import linprog, minimize, root

from attnmargin.manifest import build_manifest, write_result

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=200000)
ap.add_argument("--out", required=True)
args = ap.parse_args()
LRS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def mean_pred(x, p):
    s = softmax(x @ p)
    return s, s @ x


def newton_D(x, y, p0=None, it=200):
    d = x.shape[1]
    p = np.zeros(d) if p0 is None else p0.copy()
    for _ in range(it):
        s, m = mean_pred(x, p)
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


def gd(X, y, p0, lr, steps, loss):
    p = p0.copy()
    for _ in range(steps):
        z = np.einsum("bntd,bd->bnt", X, p)
        z -= z.max(-1, keepdims=True)
        s = np.exp(z)
        s /= s.sum(-1, keepdims=True)
        m = np.einsum("bnt,bntd->bnd", s, X)
        v = m - y
        if loss == "D":
            g = v.mean(1)
        else:
            u = np.einsum("bntd,bnd->bnt", X, v)
            g = (np.einsum("bnt,bnt,bntd->bnd", s, u, X) - m * (m * v).sum(-1, keepdims=True)).mean(1)
        p = p - lr * g
    return p


def final_state(X, p):
    z = np.einsum("bntd,bd->bnt", X, p)
    s = softmax(z)
    return s, np.einsum("bnt,bntd->bnd", s, X)


def svm_dir(X, o, eq=None):
    A = np.concatenate([X[i, o[i]][None, :] - np.delete(X[i], o[i], axis=0) for i in range(len(X))]) if eq is None else eq[0]
    d = A.shape[1]
    cons = [{"type": "ineq", "fun": lambda p, A=A: A @ p - 1.0, "jac": lambda p, A=A: A}]
    if eq is not None and len(eq[1]):
        E = eq[1]
        cons.append({"type": "eq", "fun": lambda p, E=E: E @ p, "jac": lambda p, E=E: E})
    r = minimize(lambda p: 0.5 * p @ p, np.ones(d) * 0.1, jac=lambda p: p, constraints=cons, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    return r.x, r.success


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def pick_lr(score_fn):
    best = None
    for lr in LRS:
        sc = score_fn(lr)
        if best is None or sc > best[0]:
            best = (sc, lr)
    return best[1]


out = {}
t0 = time.time()

# K-a
x = np.array([[1.0, 0.0], [-0.5, 0.8], [-0.5, -0.8]])
y = np.array([0.2, 0.1])
pN = newton_D(x, y)
r = root(lambda p: mean_pred(x, p)[1] - y, np.zeros(2), tol=1e-14)
out["K-a"] = {"resid": float(np.linalg.norm(mean_pred(x, pN)[1] - y)), "p_newton": pN.tolist(), "p_root": r.x.tolist(), "dp": float(np.linalg.norm(pN - r.x)),
              "pass": bool(np.linalg.norm(mean_pred(x, pN)[1] - y) <= 1e-9 and np.linalg.norm(pN - r.x) <= 1e-6)}
print("K-a", out["K-a"]["pass"], flush=True)

# K-b
T, d = 6, 4


def kb_inst(seeds):
    Xs, ys, ps, ws = [], [], [], []
    for sd in seeds:
        g = np.random.default_rng(sd)
        xx = g.standard_normal((T, d))
        w = g.dirichlet(np.ones(T))
        yy = w @ xx
        Xs.append(xx)
        ys.append(yy)
        ps.append(newton_D(xx, yy))
    return np.array(Xs), np.array(ys), np.array(ps)


def kb_starts(Xs, ys):
    p0 = {"zero": np.zeros((len(Xs), d))}
    off = []
    for xx, yy in zip(Xs, ys):
        far = xx[np.argmax(np.linalg.norm(xx - yy, axis=1))]
        v = far - xx.mean(0)
        off.append(6 * v / np.linalg.norm(v))
    p0["offcenter"] = np.array(off)
    return p0


Xt, yt, pt = kb_inst(range(100, 110))
Xs_, ys_, ps_ = kb_inst(range(50))
kb = {}
for loss in ("D", "L"):
    for st in ("zero", "offcenter"):
        def sc(lr):
            q = gd(Xt[:, None], yt[:, None], kb_starts(Xt, yt)[st], lr, args.steps, loss)
            return int((np.linalg.norm(q - pt, axis=1) / np.linalg.norm(pt, axis=1) <= 1e-6).sum())
        lr = pick_lr(sc)
        q = gd(Xs_[:, None], ys_[:, None], kb_starts(Xs_, ys_)[st], lr, args.steps, loss)
        rel = np.linalg.norm(q - ps_, axis=1) / np.linalg.norm(ps_, axis=1)
        kb[f"{loss}|{st}"] = {"lr": lr, "pass": int((rel <= 1e-6).sum()), "n": 50, "median_rel_err": float(np.median(rel))}
        print("K-b", loss, st, kb[f"{loss}|{st}"], flush=True)
out["K-b"] = kb


# K-c
def planted(seed, n, T_, d_):
    g = np.random.default_rng(seed)
    xx = g.standard_normal((n, T_, d_))
    ps = g.standard_normal(d_)
    o = np.argmax(xx @ ps, axis=1)
    return xx, o


def kc_batch(seeds, n, T_, d_):
    Xs, os_, ps_ = [], [], []
    for sd in seeds:
        xx, o = planted(sd, n, T_, d_)
        p_svm, ok = svm_dir(xx, o)
        Xs.append(xx)
        os_.append(o)
        ps_.append(p_svm if ok else np.full(d_, np.nan))
    X = np.array(Xs)
    y = np.array([[X[b, i, os_[b][i]] for i in range(n)] for b in range(len(seeds))])
    return X, y, np.array(os_), np.array(ps_)


def kc_run(name, Xt_, yt_, ot_, pt_, Xs_, ys_, os_, ps_, n, d_):
    res = {}
    for loss in ("D", "L"):
        for st in ("zero", "offcenter"):
            def starts(X, y):
                if st == "zero":
                    return np.zeros((len(X), d_))
                pp = []
                for b in range(len(X)):
                    v = X[b].reshape(-1, d_).mean(0) - X[b].reshape(-1, d_)[np.argmax(np.linalg.norm(X[b].reshape(-1, d_) - y[b].mean(0), axis=1))]
                    pp.append(-6 * v / (np.linalg.norm(v) + 1e-12))
                return np.array(pp)

            def sc(lr):
                q = gd(Xt_, yt_, starts(Xt_, yt_), lr, args.steps, loss)
                return int(sum(cos(q[b], pt_[b]) >= 0.95 for b in range(len(q)) if np.isfinite(pt_[b]).all()))
            lr = pick_lr(sc)
            q = gd(Xs_, ys_, starts(Xs_, ys_), lr, args.steps, loss)
            s, _ = final_state(Xs_, q)
            tr = np.mean([(np.argmax(s[b], axis=1) != os_[b]).mean() for b in range(len(q))])
            cs = [cos(q[b], ps_[b]) for b in range(len(q)) if np.isfinite(ps_[b]).all()]
            res[f"{loss}|{st}"] = {"lr": lr, "pass": int(sum(c >= 0.95 for c in cs)), "n": len(cs), "median_cos": float(np.median(cs)), "trap_frac": float(tr)}
            print("K-c", name, loss, st, res[f"{loss}|{st}"], flush=True)
    return res


kc = {}
Xt1, yt1, ot1, pt1 = kc_batch(range(100, 110), 1, 6, 4)
Xs1, ys1, os1, ps1 = kc_batch(range(30), 1, 6, 4)
kc["n1_random"] = kc_run("n1", Xt1, yt1, ot1, pt1, Xs1, ys1, os1, ps1, 1, 4)
Xtm, ytm, otm, ptm = kc_batch(range(100, 110), 20, 6, 12)
Xsm, ysm, osm, psm = kc_batch(range(30), 20, 6, 12)
kc["multi_n20"] = kc_run("multi", Xtm, ytm, otm, ptm, Xsm, ysm, osm, psm, 20, 12)
xo = np.array([[[0.0, 0.2], [10.0, 0.0], [-1.0, 0.0]]])
oo = np.array([[0]])
po, _ = svm_dir(xo, oo[0])
xob = xo[None]
yob = xo[:, 0:1][None][:, 0]
ob = {}
for loss in ("D", "L"):
    for st in ("zero",):
        res_lr = {}
        for lr in LRS:
            q = gd(xob, yob, np.zeros((1, 2)), lr, args.steps, loss)
            s, _ = final_state(xob, q)
            res_lr[str(lr)] = {"cos": cos(q[0], po), "top_is_target": bool(np.argmax(s[0, 0]) == 0)}
        ob[f"{loss}|{st}"] = res_lr
        print("K-c obtuse", loss, res_lr, flush=True)
kc["obtuse"] = {"p_svm": po.tolist(), "runs": ob}
out["K-c"] = kc

# K-d
Td, dd = 5, 8
kd = {}
for name, mu in (("half", (0.5, 0.5)), ("third", (1 / 3, 2 / 3))):
    def inst(seeds):
        Xs, ys, ph, Es = [], [], [], []
        face_ok = []
        for sd in seeds:
            g = np.random.default_rng(sd)
            xx = g.standard_normal((Td, dd))
            yy = mu[0] * xx[0] + mu[1] * xx[1]
            sup = []
            for a in range(Td):
                c = np.zeros(Td)
                c[a] = -1
                r = linprog(c, A_eq=np.vstack([xx.T, np.ones(Td)]), b_eq=np.concatenate([yy, [1.0]]), bounds=[(0, None)] * Td, method="highs")
                sup.append(r.status == 0 and -r.fun > 1e-9)
            face_ok.append(sup == [True, True, False, False, False])
            A = np.array([xx[0] - xx[t] for t in range(2, Td)])
            E = (xx[0] - xx[1])[None, :]
            p, ok = svm_dir(None, None, eq=(A, E))
            Xs.append(xx)
            ys.append(yy)
            ph.append(p / np.linalg.norm(p) if ok else np.full(dd, np.nan))
        return np.array(Xs), np.array(ys), np.array(ph), face_ok

    Xt_, yt_, pht, _ = inst(range(100, 110))
    Xs_, ys_, phs, fok = inst(range(30))
    for loss in ("D", "L"):
        def sc(lr):
            q = gd(Xt_[:, None], yt_[:, None], np.zeros((len(Xt_), dd)), lr, args.steps, loss)
            return int(sum(cos(q[b], pht[b]) >= 0.95 for b in range(len(q))))
        lr = pick_lr(sc)
        q = gd(Xs_[:, None], ys_[:, None], np.zeros((len(Xs_), dd)), lr, args.steps, loss)
        s, _ = final_state(Xs_[:, None], q)
        cs = [cos(q[b], phs[b]) for b in range(len(q))]
        l1 = [abs(s[b, 0, 0] / (s[b, 0, 0] + s[b, 0, 1]) - mu[0]) + abs(s[b, 0, 1] / (s[b, 0, 0] + s[b, 0, 1]) - mu[1]) for b in range(len(q))]
        both = int(sum(c >= 0.95 and e <= 0.02 for c, e in zip(cs, l1)))
        kd[f"{name}|{loss}"] = {"lr": lr, "pass_both": both, "n": len(cs), "pass_cos": int(sum(c >= 0.95 for c in cs)), "pass_l1": int(sum(e <= 0.02 for e in l1)),
                                "median_cos": float(np.median(cs)), "median_l1": float(np.median(l1)), "minimal_face_lp_ok": int(sum(fok))}
        print("K-d", name, loss, kd[f"{name}|{loss}"], flush=True)
out["K-d"] = kd
write_result(args.out, build_manifest({"steps": args.steps, "lrs": list(LRS)}, [0], time.time() - t0), out)
print("done", round(time.time() - t0), "s")
