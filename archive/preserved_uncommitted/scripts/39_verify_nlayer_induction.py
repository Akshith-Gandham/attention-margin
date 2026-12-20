"""Numerical verification of L-layer induction: Dobrushin contraction, parity hierarchy, conservation chain (Theorems 10-12)."""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import numpy as np
import torch

from attnmargin.data import PlantedSpec, make_planted
from attnmargin.svm import solve_att_svm


def dobrushin_coeff(A: np.ndarray) -> float:
    """Exact Dobrushin ergodicity coefficient max_{r,s} d_TV(A[r], A[s])."""
    T = A.shape[0]
    eta = 0.0
    for r in range(T):
        for s in range(r + 1, T):
            tv = 0.5 * float(np.sum(np.abs(A[r] - A[s])))
            if tv > eta:
                eta = tv
    return eta


def test_dobrushin_contraction() -> dict:
    rng = np.random.default_rng(123)
    n, T, d = 6, 6, 16
    X = rng.standard_normal((n, T, d))
    q = np.zeros(n, dtype=int)
    X[:, 0, 0] += 3.0
    H = X.copy()
    W_list = [0.6 * rng.standard_normal((d, d)) for _ in range(5)]
    V_list = []
    for _ in range(5):
        U, _, Vt = np.linalg.svd(rng.standard_normal((d, d)))
        sv = np.linspace(0.85, 0.30, d)
        V_list.append(U @ np.diag(sv) @ Vt)

    margins = []
    diam_max = []
    upper_bound = []
    cur_bound = max(float(np.max(np.linalg.norm(H[i, :, None, :] - H[i, None, :, :], axis=-1))) for i in range(n))
    for ell in range(6):
        res = solve_att_svm(H, np.eye(d)[0], q)
        margins.append(float(1.0 / res.norm_p) if (res.feasible and res.norm_p) else 0.0)
        dmax = max(float(np.max(np.linalg.norm(H[i, :, None, :] - H[i, None, :, :], axis=-1))) for i in range(n))
        diam_max.append(dmax)
        upper_bound.append(cur_bound)
        if ell == 5:
            break
        W = W_list[ell]
        V = V_list[ell]
        opV = float(np.linalg.norm(V, ord=2))
        logits = np.einsum("nid,de,nje->nij", H, W, H)
        logits -= logits.max(axis=2, keepdims=True)
        A = np.exp(logits)
        A /= A.sum(axis=2, keepdims=True)
        eta_max = max(dobrushin_coeff(A[i]) for i in range(n))
        cur_bound *= eta_max * opV
        H = np.einsum("nij,nje,ed->nid", A, H, V)

    return {
        "margins_by_depth": margins,
        "diameters_by_depth": diam_max,
        "dobrushin_upper_bounds": upper_bound,
        "bound_holds_every_depth": all(d_val <= ub + 1e-10 for d_val, ub in zip(diam_max, upper_bound)),
        "margin_collapse_ratio_L5_over_L0": margins[-1] / margins[0] if margins[0] > 0 else 0.0,
    }


def make_parity_chain_data(n: int, L: int, n_decoys: int, d: int, a_sig: float, seed: int):
    """Sequential (L-1)-hop parity chain verifiable at depth L and infeasible for depths 1..L-1."""
    H_hops = L - 1
    assert d >= 5 * H_hops + 2
    rng = np.random.default_rng(seed)
    T = 1 + n_decoys + 2 * H_hops
    X = rng.standard_normal((n, T, d))
    c = rng.choice([-1.0, 1.0], size=(n, H_hops))
    u1 = np.prod(c, axis=1)

    for r in range(H_hops):
        qrole, krole, ptr_r, tag_r, pay_r = 5 * r, 5 * r + 1, 5 * r + 2, 5 * r + 3, 5 * r + 4
        X[:, : 1 + n_decoys, qrole] += a_sig
        if r == 0:
            X[:, 0, ptr_r] += a_sig * u1
            X[:, 1 : 1 + n_decoys, ptr_r] -= a_sig * u1[:, None]
        a_plus = 1 + n_decoys + 2 * r
        a_minus = a_plus + 1
        X[:, a_plus, krole] += a_sig
        X[:, a_minus, krole] += a_sig
        X[:, a_plus, tag_r] += a_sig
        X[:, a_minus, tag_r] -= a_sig
        X[:, a_plus, pay_r] += a_sig * c[:, r]
        X[:, a_minus, pay_r] -= a_sig * c[:, r]

    return X, np.zeros(n, dtype=int)


def run_residual_parity_layer(H: np.ndarray, hop_r: int, H_hops: int, beta: float, gain: float) -> np.ndarray:
    d = H.shape[2]
    qrole, krole, ptr_r, tag_r, pay_r = 5 * hop_r, 5 * hop_r + 1, 5 * hop_r + 2, 5 * hop_r + 3, 5 * hop_r + 4
    next_ptr = 5 * (hop_r + 1) + 2 if hop_r + 1 < H_hops else 5 * H_hops
    W = np.zeros((d, d))
    W[qrole, krole] = beta
    W[ptr_r, tag_r] = beta
    V = np.zeros((d, d))
    V[pay_r, next_ptr] = gain
    logits = np.einsum("nid,de,nje->nij", H, W, H)
    logits -= logits.max(axis=2, keepdims=True)
    A = np.exp(logits)
    A /= A.sum(axis=2, keepdims=True)
    return H + np.einsum("nij,nje,ed->nid", A, H, V)


def test_inductive_parity_hierarchy() -> dict:
    out = {}
    for L, n, d in ((3, 100, 32), (4, 140, 40)):
        H_hops = L - 1
        n_decoys = 4
        feas_by_depth = [0] * L
        final_margins = []
        for seed in range(20):
            X, q = make_parity_chain_data(n, L, n_decoys, d, a_sig=6.0, seed=seed)
            H = X.copy()
            for depth in range(1, L + 1):
                z = np.eye(d)[5 * (depth - 1) + 2] if depth < L else np.eye(d)[5 * H_hops]
                res = solve_att_svm(H, z, q)
                feas_by_depth[depth - 1] += int(res.feasible)
                if depth == L and res.feasible and res.norm_p:
                    final_margins.append(1.0 / res.norm_p)
                if depth < L:
                    H = run_residual_parity_layer(H, depth - 1, H_hops, beta=1.0, gain=1.0)
        out[f"L={L}"] = {
            "feas_of20_by_depth_1_to_L": feas_by_depth,
            "final_depth_margin_median": float(np.median(final_margins)) if final_margins else 0.0,
        }
    return out


def test_nlayer_conservation_and_scaling() -> dict:
    torch.set_num_threads(1)
    dat = make_planted(PlantedSpec.with_rho(n=24, T=6, d=16, rho=2.5), seed=42)
    Xt = torch.from_numpy(dat.X).double()
    yt = torch.from_numpy(dat.y).double()
    widths = [16, 12, 10, 8]

    res_out = {}
    for param_mode in ("W_direct", "QK_factored"):
        gen = torch.Generator().manual_seed(11)
        Vs = [0.08 * torch.randn(widths[i], widths[i + 1], generator=gen, dtype=torch.float64) for i in range(3)]
        if param_mode == "W_direct":
            Ws = [0.08 * torch.randn(widths[i], widths[i], generator=gen, dtype=torch.float64) for i in range(3)]
            Qs, Ks = [], []
        else:
            Qs = [0.08 * torch.randn(widths[i], 6, generator=gen, dtype=torch.float64) for i in range(3)]
            Ks = [0.08 * torch.randn(widths[i], 6, generator=gen, dtype=torch.float64) for i in range(3)]
            Ws = []
        uL = 0.08 * torch.randn(widths[3], generator=gen, dtype=torch.float64)
        pL = 0.08 * torch.randn(widths[3], generator=gen, dtype=torch.float64)
        for p in Vs + Ws + Qs + Ks + [uL, pL]:
            p.requires_grad_(True)

        def layer_mats(idx):
            if param_mode == "W_direct":
                W = Ws[idx]
                return W @ W.T + W.T @ W
            Q, K = Qs[idx], Ks[idx]
            return Q @ Q.T + K @ K.T

        with torch.no_grad():
            C1 = Vs[0].T @ Vs[0] - Vs[1] @ Vs[1].T - layer_mats(1)
            C2 = Vs[1].T @ Vs[1] - Vs[2] @ Vs[2].T - layer_mats(2)
            C3 = Vs[2].T @ Vs[2] - torch.outer(uL, uL) - torch.outer(pL, pL)

        max_errs = [0.0, 0.0, 0.0]
        lr = 0.02
        for _ in range(3000):
            H = Xt
            for idx in range(3):
                W_eff = Ws[idx] if param_mode == "W_direct" else (Qs[idx] @ Ks[idx].T)
                A = torch.softmax(torch.einsum("nid,de,nje->nij", H, W_eff, H), dim=2)
                H = torch.bmm(A, H) @ Vs[idx]
            sL = torch.softmax(H @ pL, dim=1)
            f = torch.einsum("ni,nid,d->n", sL, H, uL)
            loss = torch.nn.functional.softplus(-yt * f).mean()
            params = Vs + Ws + Qs + Ks + [uL, pL]
            grads = torch.autograd.grad(loss, params)
            with torch.no_grad():
                for p, g in zip(params, grads):
                    p -= lr * g
                D1 = Vs[0].T @ Vs[0] - Vs[1] @ Vs[1].T - layer_mats(1)
                D2 = Vs[1].T @ Vs[1] - Vs[2] @ Vs[2].T - layer_mats(2)
                D3 = Vs[2].T @ Vs[2] - torch.outer(uL, uL) - torch.outer(pL, pL)
                for k, (Dk, Ck, Vk) in enumerate(zip((D1, D2, D3), (C1, C2, C3), Vs)):
                    denom = max(float(torch.linalg.norm(Vk.T @ Vk).item()), 1e-12)
                    max_errs[k] = max(max_errs[k], float(torch.linalg.norm(Dk - Ck).item() / denom))

        with torch.no_grad():
            svs = [torch.linalg.svdvals(V).numpy() for V in Vs]
            v_norms = [float(torch.linalg.norm(V).item()) for V in Vs]
            w_norms = (
                [float(torch.linalg.norm(W).item()) for W in Ws]
                if param_mode == "W_direct"
                else [float((torch.linalg.norm(Q) ** 2 + torch.linalg.norm(K) ** 2).sqrt().item()) for Q, K in zip(Qs, Ks)]
            )
            res_out[param_mode] = {
                "max_rel_err_L1_L2_L3": max_errs,
                "final_loss": float(loss.item()),
                "V_norms": v_norms,
                "uL_norm": float(torch.linalg.norm(uL).item()),
                "pL_norm": float(torch.linalg.norm(pL).item()),
                "W_or_QK_norms": w_norms,
                "V3_top2_sv_energy_frac": float((svs[2][0] ** 2 + svs[2][1] ** 2) / np.sum(svs[2] ** 2)),
                "V1_top2_sv_energy_frac": float((svs[0][0] ** 2 + svs[0][1] ** 2) / np.sum(svs[0] ** 2)),
            }

    X3, q3 = make_parity_chain_data(80, 3, 4, 24, a_sig=6.0, seed=5)
    rng = np.random.default_rng(5)
    y3_np = rng.choice([-1.0, 1.0], size=80)
    X3_lbl = X3.copy()
    X3_lbl[:, 0, 23] += y3_np * 5.0
    H1_b = run_residual_parity_layer(X3_lbl, 0, 2, beta=1.0, gain=1.0)
    H2_b = run_residual_parity_layer(H1_b, 1, 2, beta=1.0, gain=1.0)
    feas_L1 = solve_att_svm(X3_lbl, np.eye(24)[23], q3).feasible
    feas_L2 = solve_att_svm(H1_b, np.eye(24)[23], q3).feasible
    u3 = np.zeros(24)
    u3[23] = 1.0
    opt3 = np.argmax(y3_np[:, None] * (H2_b @ u3), axis=1)
    svm_b = solve_att_svm(H2_b, np.eye(24)[10], opt3)
    assert svm_b.feasible and svm_b.p is not None and svm_b.norm_p is not None
    y3_t = torch.from_numpy(y3_np).double()
    H2t_b = torch.from_numpy(H2_b).double()
    p3 = torch.zeros(24, dtype=torch.float64, requires_grad=True)
    u3_t = torch.from_numpy(u3).double()
    for _ in range(15000):
        s3 = torch.softmax(H2t_b @ p3, dim=1)
        f3 = (s3 * (H2t_b @ u3_t)).sum(1)
        ls = torch.nn.functional.softplus(-y3_t * f3).mean()
        (gp,) = torch.autograd.grad(ls, (p3,))
        with torch.no_grad():
            p3 -= 2.0 * gp
    p3_np = p3.detach().numpy()
    cos_stationary = float(np.dot(p3_np, svm_b.p) / (np.linalg.norm(p3_np) * svm_b.norm_p))
    res_out["L3_stationary_layers12_tracking"] = {
        "L1_feas": bool(feas_L1),
        "L2_feas": bool(feas_L2),
        "opt3_matches_planted_frac": float(np.mean(opt3 == q3)),
        "L3_svm_feasible": True,
        "L3_margin": float(1.0 / svm_b.norm_p),
        "cos_p3_with_L3_SVM": cos_stationary,
        "p3_norm": float(np.linalg.norm(p3_np)),
    }
    return res_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    summary = {
        "theorem_10_dobrushin": test_dobrushin_contraction(),
        "theorem_10_parity_hierarchy": test_inductive_parity_hierarchy(),
        "theorem_11_12_conservation_scaling": test_nlayer_conservation_and_scaling(),
    }
    txt = json.dumps(summary, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)
