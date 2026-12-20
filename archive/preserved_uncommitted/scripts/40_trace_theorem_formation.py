"""Trace step-by-step training formation across joint (u,p), 2-layer cone birth, and 4-layer rank collapse."""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch

from attnmargin.data import PlantedSpec, make_planted
from attnmargin.svm import solve_att_svm


def _load_parity_fn():
    p = Path(__file__).with_name("39_verify_nlayer_induction.py")
    spec = importlib.util.spec_from_file_location("v39", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.make_parity_chain_data


def trace_real_repo_curves(repo_root: Path) -> dict:
    c2_path = repo_root / "results/checks/c2.json"
    c2_out = {}
    if c2_path.exists():
        with open(c2_path, "r", encoding="utf-8") as f:
            c2 = json.load(f)["metrics"]["rows"]
        for rho_target in (0.1, 2.0):
            row = next(r for r in c2 if r["rho"] == rho_target and r["seed"] == 1000)
            steps = sorted(int(k) for k in row["traj"].keys())
            c2_out[str(rho_target)] = {
                "norm_mm": row["norm_mm"],
                "opt_equals_planted": row["opt_equals_planted"],
                "steps": steps,
                "cos": [row["traj"][str(s)]["cos"] for s in steps],
                "norm": [row["traj"][str(s)]["norm"] for s in steps],
            }
    return {"c2": c2_out}


def trace_joint_up_formation() -> dict:
    torch.set_num_threads(1)
    R, eps, lr = 2.0, 0.05, 0.01
    u = torch.tensor(eps, dtype=torch.float64, requires_grad=True)
    p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    snap_1d = {1, 5, 10, 25, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000}
    tr_1d = []
    for step in range(1, 20001):
        f = u * R * torch.tanh(p * R)
        loss = torch.nn.functional.softplus(-f)
        gu, gp = torch.autograd.grad(loss, (u, p))
        with torch.no_grad():
            u -= lr * gu
            p -= lr * gp
        if step in snap_1d:
            uv, pv = float(u.item()), float(p.item())
            p_th = float(np.arcsinh(R * np.sqrt(max(uv**2 - eps**2, 0.0))) / R)
            inv_err = abs(np.sinh(pv * R) ** 2 - (R**2) * (uv**2 - eps**2)) / max((R**2) * (uv**2 - eps**2), 1.0)
            tr_1d.append({"step": step, "u": uv, "p": pv, "p_theory": p_th, "rel_inv_err": float(inv_err), "loss": float(loss.item())})

    dat = make_planted(PlantedSpec.with_rho(n=32, T=8, d=64, rho=2.0), seed=0)
    Xt = torch.from_numpy(dat.X).double()
    yt = torch.from_numpy(dat.y).double()
    svm = solve_att_svm(dat.X, np.eye(64)[1], dat.q)
    u_mt = (0.05 * torch.from_numpy(np.eye(64)[0]).double()).requires_grad_(True)
    p_mt = torch.zeros(64, dtype=torch.float64, requires_grad=True)
    tr_mt = []
    snap_mt = {1, 10, 50, 100, 250, 500, 1000, 2000, 4000, 8000, 12000}
    for step in range(1, 12001):
        s = torch.softmax(Xt @ p_mt, dim=1)
        f = (s * (Xt @ u_mt)).sum(1)
        ls = torch.nn.functional.softplus(-yt * f).mean()
        gu, gp = torch.autograd.grad(ls, (u_mt, p_mt))
        with torch.no_grad():
            u_mt -= 0.5 * gu
            p_mt -= 0.5 * gp
        if step in snap_mt:
            with torch.no_grad():
                p_np = p_mt.numpy()
                pn = float(np.linalg.norm(p_np))
                un = float(torch.linalg.norm(u_mt).item())
                m_top = float(torch.softmax(Xt @ p_mt, dim=1).max(dim=1).values.median().item())
                cos_p = float(np.dot(p_np, svm.p) / (pn * svm.norm_p)) if (pn > 1e-12 and svm.p is not None and svm.norm_p) else 0.0
                tr_mt.append({"step": step, "u_norm": un, "p_norm": pn, "top_mass": m_top, "cos_svm": cos_p, "loss": float(ls.item())})
    return {"ode_1d": tr_1d, "multitoken_joint_up": tr_mt}


def trace_cone_birth_2layer() -> dict:
    make_parity_chain_data = _load_parity_fn()
    torch.set_num_threads(1)
    n, T_dec, d = 120, 6, 16
    X_tr, q_tr = make_parity_chain_data(n, 2, T_dec, d, a_sig=5.0, seed=7)
    X_te, _ = make_parity_chain_data(400, 2, T_dec, d, a_sig=5.0, seed=8)
    rng_tr = np.random.default_rng(7)
    rng_te = np.random.default_rng(8)
    y_tr = rng_tr.choice([-1.0, 1.0], size=n)
    y_te = rng_te.choice([-1.0, 1.0], size=400)
    for arr, yv, rg in ((X_tr, y_tr, rng_tr), (X_te, y_te, rng_te)):
        m = arr.shape[0]
        arr[:, 0, d - 1] += yv * 4.0
        arr[:, 1:4, d - 1] -= yv[:, None] * 4.0
        arr[:, 4:7, d - 1] += rg.choice([-1.0, 1.0], size=(m, 3)) * 4.0

    Xt = torch.from_numpy(X_tr).double()
    yt = torch.from_numpy(y_tr).double()
    Xtet = torch.from_numpy(X_te).double()
    v0 = torch.zeros(d, dtype=torch.float64)
    v0[d - 1] = 1.0

    out = {}
    snaps = {0, 2, 5, 10, 15, 20, 35, 50, 100, 250, 500, 1000, 2000, 4000}
    for mode in ("random_init", "key_channel_cone_birth"):
        gen = torch.Generator().manual_seed(11)
        W1 = 0.02 * torch.randn(d, d, generator=gen, dtype=torch.float64)
        V1 = 0.02 * torch.randn(d, d, generator=gen, dtype=torch.float64)
        p2 = 0.02 * torch.randn(d, generator=gen, dtype=torch.float64)
        if mode == "key_channel_cone_birth":
            W1[0, 1] = 0.05
            W1[2, 3] = 0.05
            V1[4, 5] = 0.15
            p2[5] += 0.15
        W1.requires_grad_(True)
        V1.requires_grad_(True)
        p2.requires_grad_(True)

        rows = []
        for step in range(0, 4001):
            with torch.no_grad():
                if step in snaps:
                    A1 = torch.softmax(torch.einsum("nid,de,nje->nij", Xt, W1, Xt), dim=2)
                    H2 = Xt + torch.einsum("nij,nje,ed->nid", A1, Xt, V1)
                    svm2 = solve_att_svm(H2.numpy(), np.eye(d)[5], q_tr)
                    p_np = p2.numpy()
                    pn = float(np.linalg.norm(p_np))
                    cos2 = float(np.dot(p_np, svm2.p) / (pn * svm2.norm_p)) if (svm2.feasible and svm2.p is not None and svm2.norm_p and pn > 1e-12) else None
                    Ate = torch.softmax(torch.einsum("nid,de,nje->nij", Xtet, W1, Xtet), dim=2)
                    Hte = Xtet + torch.einsum("nij,nje,ed->nid", Ate, Xtet, V1)
                    ste = torch.softmax(Hte @ p2, dim=1)
                    acc_te = float(np.mean(np.sign(((ste * (Hte @ v0)).sum(1)).numpy()) == y_te))
                    sv = torch.linalg.svdvals(V1).numpy()
                    s_tr = torch.softmax(H2 @ p2, dim=1)
                    loss_val = float(torch.nn.functional.softplus(-yt * (s_tr * (H2 @ v0)).sum(1)).mean().item())
                    rows.append({
                        "step": step,
                        "loss": loss_val,
                        "test_acc": acc_te,
                        "L2_feas": bool(svm2.feasible),
                        "gamma2": float(1.0 / svm2.norm_p) if (svm2.feasible and svm2.norm_p) else 0.0,
                        "cos_p2_svm2": cos2,
                        "W1_norm": float(torch.linalg.norm(W1).item()),
                        "V1_norm": float(torch.linalg.norm(V1).item()),
                        "p2_norm": pn,
                        "V1_top1_sv_frac": float(sv[0] ** 2 / max(float(np.sum(sv**2)), 1e-12)),
                    })
            if step == 4000:
                break
            A1 = torch.softmax(torch.einsum("nid,de,nje->nij", Xt, W1, Xt), dim=2)
            H2 = Xt + torch.einsum("nij,nje,ed->nid", A1, Xt, V1)
            s2 = torch.softmax(H2 @ p2, dim=1)
            f = (s2 * (H2 @ v0)).sum(1)
            ls = torch.nn.functional.softplus(-yt * f).mean()
            gW, gV, gp = torch.autograd.grad(ls, (W1, V1, p2))
            with torch.no_grad():
                if mode == "key_channel_cone_birth":
                    gV[:, d - 1] = 0.0
                W1 -= 0.5 * gW
                V1 -= 0.5 * gV
                p2 -= 0.5 * gp
        out[mode] = rows
    return out


def trace_depth4_conservation_collapse() -> list:
    torch.set_num_threads(1)
    dat = make_planted(PlantedSpec.with_rho(n=24, T=6, d=16, rho=2.5), seed=42)
    Xt = torch.from_numpy(dat.X).double()
    yt = torch.from_numpy(dat.y).double()
    widths = [16, 12, 10, 8]
    gen = torch.Generator().manual_seed(11)
    Vs = [0.08 * torch.randn(widths[i], widths[i + 1], generator=gen, dtype=torch.float64) for i in range(3)]
    Ws = [0.08 * torch.randn(widths[i], widths[i], generator=gen, dtype=torch.float64) for i in range(3)]
    uL = 0.08 * torch.randn(widths[3], dtype=torch.float64, generator=gen)
    pL = 0.08 * torch.randn(widths[3], dtype=torch.float64, generator=gen)
    for p in Vs + Ws + [uL, pL]:
        p.requires_grad_(True)
    with torch.no_grad():
        C1 = Vs[0].T @ Vs[0] - Vs[1] @ Vs[1].T - (Ws[1] @ Ws[1].T + Ws[1].T @ Ws[1])
        C2 = Vs[1].T @ Vs[1] - Vs[2] @ Vs[2].T - (Ws[2] @ Ws[2].T + Ws[2].T @ Ws[2])
        C3 = Vs[2].T @ Vs[2] - torch.outer(uL, uL) - torch.outer(pL, pL)

    snaps = {0, 10, 25, 50, 100, 200, 400, 700, 1000, 1500, 2000, 2500, 3000}
    rows = []
    lr = 0.02
    for step in range(0, 3001):
        with torch.no_grad():
            if step in snaps:
                D1 = Vs[0].T @ Vs[0] - Vs[1] @ Vs[1].T - (Ws[1] @ Ws[1].T + Ws[1].T @ Ws[1])
                D2 = Vs[1].T @ Vs[1] - Vs[2] @ Vs[2].T - (Ws[2] @ Ws[2].T + Ws[2].T @ Ws[2])
                D3 = Vs[2].T @ Vs[2] - torch.outer(uL, uL) - torch.outer(pL, pL)
                e1 = float(torch.linalg.norm(D1 - C1).item() / max(float(torch.linalg.norm(Vs[0].T @ Vs[0]).item()), 1e-12))
                e2 = float(torch.linalg.norm(D2 - C2).item() / max(float(torch.linalg.norm(Vs[1].T @ Vs[1]).item()), 1e-12))
                e3 = float(torch.linalg.norm(D3 - C3).item() / max(float(torch.linalg.norm(Vs[2].T @ Vs[2]).item()), 1e-12))
                svs = [torch.linalg.svdvals(V).numpy() for V in Vs]
                H = Xt
                for idx in range(3):
                    A = torch.softmax(torch.einsum("nid,de,nje->nij", H, Ws[idx], H), dim=2)
                    H = torch.bmm(A, H) @ Vs[idx]
                sL = torch.softmax(H @ pL, dim=1)
                loss_v = float(torch.nn.functional.softplus(-yt * torch.einsum("ni,nid,d->n", sL, H, uL)).mean().item())
                rows.append({
                    "step": step,
                    "loss": loss_v,
                    "V_norms": [float(torch.linalg.norm(V).item()) for V in Vs],
                    "u4_norm": float(torch.linalg.norm(uL).item()),
                    "p4_norm": float(torch.linalg.norm(pL).item()),
                    "W_norms": [float(torch.linalg.norm(W).item()) for W in Ws],
                    "V3_top2_sv": float((svs[2][0] ** 2 + svs[2][1] ** 2) / np.sum(svs[2] ** 2)),
                    "V1_top2_sv": float((svs[0][0] ** 2 + svs[0][1] ** 2) / np.sum(svs[0] ** 2)),
                    "rel_err": [e1, e2, e3],
                })
        if step == 3000:
            break
        H = Xt
        for idx in range(3):
            A = torch.softmax(torch.einsum("nid,de,nje->nij", H, Ws[idx], H), dim=2)
            H = torch.bmm(A, H) @ Vs[idx]
        sL = torch.softmax(H @ pL, dim=1)
        f = torch.einsum("ni,nid,d->n", sL, H, uL)
        loss = torch.nn.functional.softplus(-yt * f).mean()
        params = Vs + Ws + [uL, pL]
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for p, g in zip(params, grads):
                p -= lr * g
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    data = {
        "repo": trace_real_repo_curves(repo_root),
        "joint_up": trace_joint_up_formation(),
        "cone_birth_2layer": trace_cone_birth_2layer(),
        "depth4_cascade": trace_depth4_conservation_collapse(),
    }
    txt = json.dumps(data, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
    print("cone_birth final:", data["cone_birth_2layer"]["key_channel_cone_birth"][-1])
    print("depth4 final:", data["depth4_cascade"][-1])
