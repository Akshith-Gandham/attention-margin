import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="paper/figures")
ap.add_argument("--phase-new", default="")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
C = {"blue": "#2f5d8a", "orange": "#c8702a", "green": "#3f7f5f", "gray": "#6b6b6b", "red": "#a33b3b", "light": "#c9d3de"}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.7, "lines.linewidth": 1.4, "figure.dpi": 150, "savefig.bbox": "tight",
                     "mathtext.fontset": "cm"})


def load(p):
    return json.load(open(p))["metrics"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def fig_phase():
    cells = load("results/phase_score_f3.json")["cells"]
    fig, axes = plt.subplots(1, 2 if args.phase_new else 1, figsize=(7.0 if args.phase_new else 3.4, 3.0))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    pred = np.array([v["predicted"] for v in cells.values()])
    meas = np.array([v["alpha50"] for v in cells.values()])
    lo = np.array([v["ci_low"] for v in cells.values()])
    hi = np.array([v["ci_high"] for v in cells.values()])
    ax.plot([0.5, 2.8], [0.5, 2.8], color=C["gray"], lw=0.8, ls="--")
    ax.errorbar(pred, meas, yerr=[meas - lo, hi - meas], fmt="o", ms=3.5, color=C["blue"], capsize=2, lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"predicted threshold $\alpha_c(\rho, T)$")
    ax.set_ylabel(r"measured $\alpha_{50}$ ($d=400$)")
    ax.set_title("(a) first-crossing estimator, 8 cells, 60 reps")
    if args.phase_new:
        fits = load(args.phase_new)["fits"]
        ax = axes[1]
        for (d, mk, col) in ((100, "s", C["light"]), (200, "^", C["orange"]), (400, "o", C["blue"])):
            ks = [k for k, v in fits.items() if v["d"] == d]
            x = np.arange(len(ks)) + {100: -0.2, 200: 0.0, 400: 0.2}[d]
            y = [100 * fits[k]["rel_err"] for k in ks]
            e = [[100 * (fits[k]["rel_err"] - fits[k]["ci_low"]) for k in ks], [100 * (fits[k]["ci_high"] - fits[k]["rel_err"]) for k in ks]]
            ax.errorbar(x, y, yerr=e, fmt=mk, ms=4, color=col if d != 100 else C["gray"], capsize=2, lw=0.9, label=f"$d={d}$")
        ax.axhline(0, color=C["gray"], lw=0.8)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"$T={fits[k]['T']}$, $\\rho={fits[k]['rho']:g}$" for k in ks if fits[k]['d'] == 400])
        ax.set_ylabel("relative error of $\\alpha_{50}$ (%)")
        ax.set_title("(b) logistic fit, 99% bootstrap")
        ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig1_phase_boundary")


def fig_concentration_recovery():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (nm, f) in zip(axes, (("OVER ($n=48$, $d=96$)", "results/over_score.json"), ("UNDER ($n=512$, $d=8$)", "results/under_score.json"))):
        pr = load(f)["per_rho"]
        rhos = sorted(pr, key=float)
        x = [float(r) for r in rhos]
        for key, lab, col in (("M@1000000", "top attention mass on training data", C["blue"]), ("F_test@1000000", "planted token selected on fresh data", C["orange"])):
            m = [pr[r][key]["median"] for r in rhos]
            lo = [pr[r][key]["ci_low"] for r in rhos]
            hi = [pr[r][key]["ci_high"] for r in rhos]
            ax.plot(x, m, "o-", ms=3, color=col, label=lab)
            ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        ax.axhline(1 / 24 if "OVER" in nm else 1 / 32, color=C["gray"], lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel(r"signal strength $\rho$")
        ax.set_title(nm)
    axes[0].set_ylabel("median over seeds")
    axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62))
    fig.tight_layout()
    save(fig, "fig2_concentration_vs_recovery")


def fig_dynamics():
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.8), sharex=True)
    for j, rho in enumerate(("1", "2", "4")):
        rows = json.load(open(f"results/test_over_b4_rho{rho}.json"))["metrics"]["rows"]
        steps = sorted(int(s) for s in rows[0]["snaps"])
        for key, lab, col in (("acc_train", "train", C["blue"]), ("acc_test", "test", C["orange"])):
            arr = np.array([[r["snaps"][str(s)][key] for s in steps] for r in rows])
            q = np.percentile(arr, [25, 50, 75], axis=0)
            axes[0, j].plot(steps, q[1], color=col, label=lab)
            axes[0, j].fill_between(steps, q[0], q[2], color=col, alpha=0.18, lw=0)
        nm = np.array([[r["snaps"][str(s)]["norm_p"] for s in steps] for r in rows])
        q = np.percentile(nm, [25, 50, 75], axis=0)
        axes[1, j].plot(steps, q[1], color=C["gray"])
        axes[1, j].fill_between(steps, q[0], q[2], color=C["gray"], alpha=0.18, lw=0)
        axes[0, j].set_xscale("log")
        axes[1, j].set_xscale("log")
        axes[1, j].set_yscale("log")
        axes[0, j].set_title(rf"$\rho={rho}$")
        axes[1, j].set_xlabel("gradient steps")
        axes[0, j].set_ylim(0.45, 1.02)
    axes[0, 0].set_ylabel("accuracy")
    axes[1, 0].set_ylabel(r"$\|p\|$")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig3_training_dynamics")


def fig_direction_magnitude():
    m = load("results/dm_scored.json")["A"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    arms = [("ed_em", "early dir.\nearly norm"), ("ld_em", "late dir.\nearly norm"), ("ed_lm", "early dir.\nlate norm"), ("ld_lm", "late dir.\nlate norm"), ("uniform", "uniform\npooling"), ("orc_lm", "oracle key\nlate norm")]
    for k, (rho, col) in enumerate((("1.0", C["light"]), ("2.0", C["blue"]), ("4.0", C["orange"]))):
        v = [m[rho]["acc"][a] for a, _ in arms]
        ax.plot(range(len(arms)), v, "o", ms=4.5, color=col if rho != "1.0" else C["gray"], label=rf"$\rho={float(rho):g}$")
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([b for _, b in arms], fontsize=6.5)
    ax.set_ylabel("median test accuracy")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("(a) 2x2 intervention and baselines")
    ax = axes[1]
    for i, (rho, col) in enumerate((("1.0", C["gray"]), ("2.0", C["blue"]), ("4.0", C["orange"]))):
        for j, (k, lab, mk) in enumerate((("mag", "norm effect", "o"), ("dir", "direction effect", "s"))):
            e = m[rho][k]
            x = i + (j - 0.5) * 0.28
            ax.errorbar(x, 100 * e["median"], yerr=[[100 * (e["median"] - e["ci_low"])], [100 * (e["ci_high"] - e["median"])]], fmt=mk, ms=4, color=col, capsize=2, mfc=col if j == 0 else "white")
    ax.axhline(0, color=C["gray"], lw=0.7)
    ax.set_xticks(range(3))
    ax.set_xticklabels([r"$\rho=1$", r"$\rho=2$", r"$\rho=4$"])
    ax.set_ylabel("paired accuracy change (points)")
    ax.set_title("(b) filled: restore early norm; open: late vs early direction", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig4_direction_vs_magnitude")


def fig_optimal_concentration():
    ct = load("results/ct_A.json")
    rows = [r for r in ct["rows"] if r["rho"] == 2.0]
    ks = np.array(ct["ks"])
    beta = 2.0 ** (ks / 2)
    meas = np.array([r["ckpt"]["late"]["test_acc"] for r in rows])
    pred = np.array([r["ckpt"]["late"]["ex_acc"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axes[0]
    for arr, col, lab in ((meas, C["orange"], "measured on 10,000 test sequences"), (pred, C["blue"], "predicted from three scalars of $p$")):
        q = np.percentile(arr, [25, 50, 75], axis=0)
        ax.plot(beta, q[1], color=col, label=lab)
        ax.fill_between(beta, q[0], q[2], color=col, alpha=0.18, lw=0)
    ax.set_xscale("log", base=2)
    ax.axvline(1, color=C["gray"], lw=0.7, ls=":")
    ax.set_xlabel(r"multiplier $\beta$ on the learned $p$ (1 = trained model)")
    ax.set_ylabel("test accuracy")
    ax.set_title(r"(a) $\rho=2$, 40 seeds, median and IQR")
    ax.legend(frameon=False, loc="lower left")
    ax = axes[1]
    cells = load("results/concentration_table.json")["cells"]
    for (T, a_v, col, ls) in ((24, 1.0, C["blue"], "-"), (24, 2.0, C["orange"], "-"), (8, 2.0, C["green"], "--")):
        ks_ = sorted([v for v in cells.values() if v["T"] == T and v["a_v"] == a_v], key=lambda v: v["kappa"])
        k = [v["kappa"] for v in ks_]
        ax.plot(k, [v["b_acc"] for v in ks_], "o" + ls, ms=3, color=col, label=rf"$b^*_{{\rm acc}}$, $T={T}$, $a_v={a_v:g}$")
        if T == 24:
            ax.plot(k, [v["b_loss"] for v in ks_], "s:", ms=3, color=col, alpha=0.8)
    ax.set_xlabel(r"key alignment $\kappa=a_k\cos\theta$")
    ax.set_ylabel(r"optimal logit scale $b^*$")
    ax.set_title(r"(b) accuracy-optimal (solid) and loss-optimal (dotted)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig5_optimal_concentration")


def fig_order_book():
    m = load("results/order_book_scored.json")["horizons"]
    hs = ["16", "128", "1024", "8192"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    arms = (("QIS", "queue imbalance + microprice", C["gray"], "s"), ("L2", "last-snapshot MLP", C["blue"], "o"), ("H2", "last + window mean", C["green"], "^"), ("AB", "attention (content + position)", C["orange"], "D"))
    for j, (a, lab, col, mk) in enumerate(arms):
        x = np.arange(4) + (j - 1.5) * 0.15
        y = [m[h]["arms"][a]["all"]["minus_c0"]["est"] for h in hs]
        e = [[y[i] - m[h]["arms"][a]["all"]["minus_c0"]["ci_low"] for i, h in enumerate(hs)], [m[h]["arms"][a]["all"]["minus_c0"]["ci_high"] - y[i] for i, h in enumerate(hs)]]
        ax.errorbar(x, y, yerr=e, fmt=mk, ms=3.5, color=col, capsize=1.5, lw=0.8, label=lab)
    ax.axhline(0, color=C["gray"], lw=0.7)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{h}" for h in hs])
    ax.set_xlabel("horizon (book-changing messages)")
    ax.set_ylabel("cross-entropy minus class prior (nats)")
    ax.set_title("(a) all tickers, 25 ticker-days, 99% cluster interval")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    ax = axes[1]
    for j, (a, lab, col, mk) in enumerate(arms):
        for i, rg in enumerate(("tight", "wide")):
            e = m["16"]["arms"][a][rg]["minus_c0"]
            ax.errorbar(i + (j - 1.5) * 0.15, e["est"], yerr=[[e["est"] - e["ci_low"]], [e["ci_high"] - e["est"]]], fmt=mk, ms=3.5, color=col, capsize=1.5, lw=0.8)
    ax.axhline(0, color=C["gray"], lw=0.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["tight (AAPL, MSFT, INTC)", "wide (AMZN, GOOGL)"], fontsize=6.5)
    ax.set_title("(b) horizon 16 by spread regime")
    fig.tight_layout()
    save(fig, "fig6_order_book")


if __name__ == "__main__":
    fig_phase()
    fig_concentration_recovery()
    fig_dynamics()
    fig_direction_magnitude()
    fig_optimal_concentration()
    fig_order_book()
    print("figures written to", OUT)
