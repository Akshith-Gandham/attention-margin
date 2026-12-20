"""Numerical verification of Conic G-cov invariance and 2-layer cone/conservation laws (Theorems 6, 8, 9)."""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import numpy as np
import torch
from scipy.optimize import linprog

from attnmargin.data import PlantedSpec, make_planted
from attnmargin.svm import constraint_matrix, solve_att_svm


def lp_feasible(D: np.ndarray) -> bool:
    m, d = D.shape
    r = linprog(np.zeros(d), A_ub=-D, b_ub=-np.ones(m), bounds=[(None, None)] * d, method="highs-ipm")
    return bool(r.status == 0)


def test_theorem_6_covariance_invariance() -> dict:
    rng = np.random.default_rng(42)
    d, T, B = 32, 8, 300
    eigs = np.geomspace(1.0, 1e-4, d)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    L_full = Q * np.sqrt(eigs)[None, :]
    L_low = Q[:, : d // 2] * np.sqrt(eigs[: d // 2])[None, :]
    v_rand = rng.standard_normal(d)
    v_rand /= np.linalg.norm(v_rand)
    v_iso = np.zeros(d)
    v_iso[0] = 1.0

    out = {}
    for n in (14, 18, 22, 26):
        c_iso = c_cov = c_low = 0
        for _ in range(B):
            Z = rng.standard_normal((n, T, d))
            y = rng.choice([-1.0, 1.0], size=n)

            opt_iso = np.argmax(y[:, None] * (Z @ v_iso), axis=1)
            c_iso += int(lp_feasible(constraint_matrix(Z, opt_iso)))

            X_cov = Z @ L_full.T
            opt_cov = np.argmax(y[:, None] * (X_cov @ v_rand), axis=1)
            c_cov += int(lp_feasible(constraint_matrix(X_cov, opt_cov)))

            Z_sub = Z[:, :, : d // 2]
            X_low = Z_sub @ L_low.T
            opt_low = np.argmax(y[:, None] * (X_low @ v_rand), axis=1)
            c_low += int(lp_feasible(constraint_matrix(X_low, opt_low)))
        out[str(n)] = {"g_iso": c_iso / B, "g_cov_cond1e4": c_cov / B, "g_lowrank_half": c_low / B}
    return out


def make_contextual_tag_data(n: int, T: int, d: int, a_v: float, a_k: float, a_tag: float, a_q: float, seed: int):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, T, d))
    y = rng.choice([-1.0, 1.0], size=n)
    c = rng.choice([-1.0, 1.0], size=n)
    X[:, 0, 0] += y * a_v
    X[:, 0, 2] += c * a_tag
    X[:, 0, 3] += a_q
    X[:, 1, 1] += a_k
    X[:, 1, 2] += c * a_tag
    X[:, 1, 3] -= a_q
    decoy_y = rng.choice([-1.0, 1.0], size=(n, T - 2))
    X[:, 2:, 0] += decoy_y * a_v
    X[:, 2:, 2] -= c[:, None] * a_tag
    X[:, 2:, 3] += a_q
    q = np.zeros(n, dtype=int)
    return X, y, q


def test_theorem_8_two_layer_cone() -> dict:
    d, T, n = 24, 10, 60
    z2 = np.zeros(d)
    z2[4] = 1.0
    beta, gamma = 2.0, 3.0
    W1 = np.zeros((d, d))
    W1[3, 1] = beta
    W1[2, 2] = beta
    V1 = np.zeros((d, d))
    V1[1, 4] = gamma

    f1_plant = f_bcast = f2_plant = 0
    g2_list, bcast_max_diff = [], []
    for seed in range(20):
        X, y, q = make_contextual_tag_data(n, T, d, a_v=2.0, a_k=6.0, a_tag=6.0, a_q=6.0, seed=seed)
        r1 = solve_att_svm(X, np.eye(d)[1], q)
        f1_plant += int(r1.feasible)

        rng = np.random.default_rng(100 + seed)
        p_bc = rng.standard_normal(d)
        logits_bc = X @ p_bc
        logits_bc -= logits_bc.max(axis=1, keepdims=True)
        s_bc = np.exp(logits_bc)
        s_bc /= s_bc.sum(axis=1, keepdims=True)
        delta_bc = np.einsum("nt,ntd->nd", s_bc, X) @ V1
        H_bc = X + delta_bc[:, None, :]
        bcast_max_diff.append(float(np.max(np.abs(constraint_matrix(X, q) - constraint_matrix(H_bc, q)))))
        rb = solve_att_svm(H_bc, z2, q)
        f_bcast += int(rb.feasible)

        logits_sa = np.einsum("nid,de,nje->nij", X, W1, X)
        logits_sa -= logits_sa.max(axis=2, keepdims=True)
        A1 = np.exp(logits_sa)
        A1 /= A1.sum(axis=2, keepdims=True)
        H2 = X + np.einsum("nij,nje,ed->nid", A1, X, V1)
        r2 = solve_att_svm(H2, z2, q)
        f2_plant += int(r2.feasible)
        if r2.feasible and r2.norm_p:
            g2_list.append(1.0 / r2.norm_p)

    pool1_feas = pool2_feas = 0
    for seed in range(20):
        dat = make_planted(PlantedSpec.with_rho(n=72, T=16, d=48, rho=0.5), seed=seed)
        r_single = solve_att_svm(dat.X, np.eye(48)[1], dat.q)
        pool1_feas += int(r_single.feasible)
        H_pool = np.zeros_like(dat.X)
        for i in range(dat.X.shape[0]):
            qi = int(dat.q[i])
            mask = np.ones(16, dtype=bool)
            mask[qi] = False
            bg = dat.X[i, mask].mean(axis=0)
            for t in range(16):
                H_pool[i, t] = 0.95 * dat.X[i, t] + 0.05 * bg if t == qi else 0.05 * dat.X[i, qi] + 0.95 * bg
        r_pool = solve_att_svm(H_pool, np.eye(48)[1], dat.q)
        pool2_feas += int(r_pool.feasible)

    return {
        "contextual_tag_L1_feas_of20": f1_plant,
        "contextual_tag_bcast_resid_feas_of20": f_bcast,
        "bcast_max_diff_D1_Db": max(bcast_max_diff),
        "contextual_tag_L2_selfattn_feas_of20": f2_plant,
        "contextual_tag_L2_margin_median": float(np.median(g2_list)) if g2_list else 0.0,
        "stage1_planted_alpha1.5_T16_L1_feas_of20": pool1_feas,
        "stage1_planted_alpha1.5_T16_distractor_pooled_L2_feas_of20": pool2_feas,
    }


def test_theorem_9_implicit_bias_laws() -> dict:
    torch.set_num_threads(1)
    R, eps = 2.0, 0.05
    u = torch.tensor(eps, dtype=torch.float64, requires_grad=True)
    p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    lr = 0.01
    max_inv_err = 0.0
    recs = {}
    for step in range(1, 20001):
        f = u * R * torch.tanh(p * R)
        loss = torch.nn.functional.softplus(-f)
        gu, gp = torch.autograd.grad(loss, (u, p))
        with torch.no_grad():
            u -= lr * gu
            p -= lr * gp
        lhs = float(torch.sinh(p * R).item() ** 2)
        rhs = float((R**2) * (u.item() ** 2 - eps**2))
        max_inv_err = max(max_inv_err, abs(lhs - rhs) / max(rhs, 1.0))
        if step in (500, 5000, 20000):
            recs[str(step)] = {
                "u": float(u.item()),
                "p": float(p.item()),
                "p_theory": float(np.arcsinh(R * np.sqrt(u.item() ** 2 - eps**2)) / R),
            }

    dat = make_planted(PlantedSpec.with_rho(n=24, T=6, d=24, rho=2.5), seed=42)
    Xt = torch.from_numpy(dat.X).double()
    yt = torch.from_numpy(dat.y).double()
    d, d1 = 24, 12
    gen = torch.Generator().manual_seed(0)
    W1 = (0.02 * torch.randn(d, d, generator=gen, dtype=torch.float64)).requires_grad_(True)
    V1 = (0.02 * torch.randn(d, d1, generator=gen, dtype=torch.float64)).requires_grad_(True)
    u2 = (0.02 * torch.randn(d1, generator=gen, dtype=torch.float64)).requires_grad_(True)
    p2 = (0.02 * torch.randn(d1, generator=gen, dtype=torch.float64)).requires_grad_(True)
    with torch.no_grad():
        C0 = V1.T @ V1 - torch.outer(u2, u2) - torch.outer(p2, p2)

    lr2 = 0.02
    max_cons_rel = 0.0
    for _ in range(1, 3001):
        logits1 = torch.einsum("nid,de,nje->nij", Xt, W1, Xt)
        A1 = torch.softmax(logits1, dim=2)
        H1 = torch.bmm(A1, Xt) @ V1
        s2 = torch.softmax(torch.einsum("nid,d->ni", H1, p2), dim=1)
        f = torch.einsum("ni,nid,d->n", s2, H1, u2)
        loss = torch.nn.functional.softplus(-yt * f).mean()
        gW, gV, gu2, gp2 = torch.autograd.grad(loss, (W1, V1, u2, p2))
        with torch.no_grad():
            W1 -= lr2 * gW
            V1 -= lr2 * gV
            u2 -= lr2 * gu2
            p2 -= lr2 * gp2
            C = V1.T @ V1 - torch.outer(u2, u2) - torch.outer(p2, p2)
            rel = float(torch.linalg.norm(C - C0).item() / max(torch.linalg.norm(V1.T @ V1).item(), 1e-12))
            max_cons_rel = max(max_cons_rel, rel)

    with torch.no_grad():
        sv = torch.linalg.svdvals(V1).numpy()
        top2_energy = float((sv[0] ** 2 + sv[1] ** 2) / np.sum(sv**2))

    X_tag, y_tag, q_tag = make_contextual_tag_data(200, 8, 16, a_v=2.0, a_k=6.0, a_tag=6.0, a_q=6.0, seed=11)
    X_te, y_te, _ = make_contextual_tag_data(1000, 8, 16, a_v=2.0, a_k=6.0, a_tag=6.0, a_q=6.0, seed=12)
    Xtt = torch.from_numpy(X_tag).double()
    ytt = torch.from_numpy(y_tag).double()
    Xte_t = torch.from_numpy(X_te).double()
    v0 = torch.zeros(16, dtype=torch.float64)
    v0[0] = 1.0
    res_lock = {}
    gen2 = torch.Generator().manual_seed(7)
    W_init = 0.05 * torch.randn(16, 16, generator=gen2, dtype=torch.float64)
    V_init = 0.05 * torch.randn(16, 16, generator=gen2, dtype=torch.float64)
    for tag, beta_init, steps_run, lr_run in (
        ("small_random_init", 0.0, 4000, 0.25),
        ("structured_W1_L2_4k", 2.0, 4000, 0.25),
    ):
        W_sa = W_init.clone()
        V_sa = V_init.clone()
        if beta_init > 0:
            W_sa = torch.zeros(16, 16, dtype=torch.float64)
            V_sa = torch.zeros(16, 16, dtype=torch.float64)
            W_sa[3, 1] = beta_init
            W_sa[2, 2] = beta_init
            V_sa[1, 4] = 3.0
        W_sa.requires_grad_(True)
        V_sa.requires_grad_(True)
        p_sa = (0.05 * torch.randn(16, generator=gen2, dtype=torch.float64)).requires_grad_(True)
        for _ in range(steps_run):
            lg = torch.einsum("nid,de,nje->nij", Xtt, W_sa, Xtt)
            A = torch.softmax(lg, dim=2)
            H = Xtt + torch.einsum("nij,nje,ed->nid", A, Xtt, V_sa)
            s_two = torch.softmax(H @ p_sa, dim=1)
            f_two = (s_two * (H @ v0)).sum(1)
            ls = torch.nn.functional.softplus(-ytt * f_two).mean()
            g1, g2, g3 = torch.autograd.grad(ls, (W_sa, V_sa, p_sa))
            with torch.no_grad():
                W_sa -= lr_run * g1
                V_sa -= lr_run * g2
                p_sa -= lr_run * g3
        with torch.no_grad():
            H_fin = (Xtt + torch.einsum("nij,nje,ed->nid", torch.softmax(torch.einsum("nid,de,nje->nij", Xtt, W_sa, Xtt), dim=2), Xtt, V_sa)).numpy()
            H_te = Xte_t + torch.einsum("nij,nje,ed->nid", torch.softmax(torch.einsum("nid,de,nje->nij", Xte_t, W_sa, Xte_t), dim=2), Xte_t, V_sa)
            s_te = torch.softmax(H_te @ p_sa, dim=1)
            f_te = (s_te * (H_te @ v0)).sum(1).numpy()
            acc_te = float(np.mean(np.sign(f_te) == y_te))
            r_tag = solve_att_svm(H_fin, np.eye(16)[4], q_tag)
            p_np = p_sa.numpy()
            cos_p = (
                float(np.dot(p_np, r_tag.p) / (np.linalg.norm(p_np) * r_tag.norm_p))
                if r_tag.feasible and r_tag.p is not None and r_tag.norm_p and np.linalg.norm(p_np) > 0
                else float("nan")
            )
            res_lock[tag] = {
                "final_loss": float(ls.item()),
                "test_acc": acc_te,
                "L2_planted_feas": bool(r_tag.feasible),
                "L2_margin": float(1.0 / r_tag.norm_p) if r_tag.feasible and r_tag.norm_p else 0.0,
                "cos_p2_with_L2_SVM": cos_p,
                "W1_norm": float(torch.linalg.norm(W_sa).item()),
                "p2_norm": float(np.linalg.norm(p_np)),
            }

    return {
        "joint_up_max_rel_inv_err": max_inv_err,
        "joint_up_snapshots": recs,
        "two_layer_cons_max_rel_err": max_cons_rel,
        "two_layer_V1_top2_sv_energy_frac": top2_energy,
        "two_layer_u2_norm": float(torch.linalg.norm(u2).item()),
        "two_layer_p2_norm": float(torch.linalg.norm(p2).item()),
        "two_layer_W1_norm": float(torch.linalg.norm(W1).item()),
        "contextual_tag_n200_d16_training": res_lock,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    summary = {
        "theorem_6": test_theorem_6_covariance_invariance(),
        "theorem_8": test_theorem_8_two_layer_cone(),
        "theorem_9": test_theorem_9_implicit_bias_laws(),
    }
    txt = json.dumps(summary, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)
