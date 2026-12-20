import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = "#355dc2", "#b84a28", "#087768"
INK, MUTED, GRID, PAPER = "#172544", "#525b69", "#e7dece", "#fff9ed"
TEXT_DATASETS = (("sst2", "SST-2"), ("fpb", "PhraseBank"), ("tfn", "Twitter Finance"))
TEXT_ENCODERS = (("E1", "MiniLM"), ("E2", "FinBERT"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "axes.titleweight": "bold", "axes.titlepad": 12})
os.makedirs("charts", exist_ok=True)
J = lambda p: json.load(open(p))["metrics"]


def phase():
    th = J("results/phase_theory_a0.json")
    d4, d8 = J("results/phase_score_d400.json")["per_T"], J("results/phase_score_d800.json")["per_T"]
    has_f3 = os.path.exists("results/phase_score_f3.json")
    fig, axs = plt.subplots(1, 2 if has_f3 else 1, figsize=(11 if has_f3 else 6.2, 4.4))
    ax = axs[0] if has_f3 else axs
    Ts = sorted(int(t) for t in th)
    ax.plot(Ts, [th[str(t)]["alpha_c"] for t in Ts], color=INK, lw=1.6, ls=(0, (4, 3)), zorder=2)
    for src, col, off, nm in ((d4, BLUE, -0.25, "simulated, d = 400"), (d8, ORANGE, 0.25, "simulated, d = 800")):
        ts = sorted(int(t) for t in src)
        xs = np.array(ts) * (1 + 0.0) + off
        y = np.array([src[str(t)]["alpha50"] for t in ts])
        lo = y - np.array([src[str(t)]["ci_low"] for t in ts])
        hi = np.array([src[str(t)]["ci_high"] for t in ts]) - y
        ax.errorbar(xs, y, yerr=[lo, hi], fmt="o", ms=5.5, color=col, ecolor=col, elinewidth=1.4,
                    capsize=0, mec=PAPER, mew=1.0, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(Ts)
    ax.set_yticks([0.4, 0.6, 1.0, 2.0])
    ax.set_yticklabels(["0.4", "0.6", "1.0", "2.0"])
    ax.set_xlabel("tokens per sequence, T")
    ax.set_ylabel("feasibility threshold, n / d")
    ax.set_title("Zero signal: the threshold has a closed form", loc="left", fontsize=11, color=INK)
    ax.text(0.97, 0.93, "dashed: predicted 1 / delta", transform=ax.transAxes, ha="right", color=INK, fontsize=9)
    ax.text(0.97, 0.86, "blue: simulated d = 400", transform=ax.transAxes, ha="right", color=BLUE, fontsize=9)
    ax.text(0.97, 0.79, "orange: simulated d = 800", transform=ax.transAxes, ha="right", color=ORANGE, fontsize=9)
    if has_f3:
        f3 = J("results/phase_score_f3.json")["cells"]
        a = axs[1]
        pr = np.array([c["predicted"] for c in f3.values()])
        es = np.array([c["alpha50"] for c in f3.values()])
        lo = es - np.array([c["ci_low"] for c in f3.values()])
        hi = np.array([c["ci_high"] for c in f3.values()]) - es
        m = np.linspace(pr.min() * 0.8, pr.max() * 1.2, 20)
        a.fill_between(m, m * 0.95, m * 1.05, color=GRID, lw=0)
        a.plot(m, m, color=INK, lw=1.2, ls=(0, (4, 3)))
        a.errorbar(pr, es, yerr=[lo, hi], fmt="o", ms=5.5, color=BLUE, ecolor=BLUE, elinewidth=1.4,
                   capsize=0, mec=PAPER, mew=1.0)
        for c in f3.values():
            offset = (5, 5) if (c["T"], c["rho"]) == (4, 1) else (5, -7)
            a.annotate(f"{c['T']}/{c['rho']:g}", (c["predicted"], c["alpha50"]),
                       xytext=offset, textcoords="offset points", fontsize=7.5, color=MUTED)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("predicted threshold, n / d")
        a.set_ylabel("simulated threshold, n / d (d = 400)")
        a.set_title("With signal rho: predicted against simulated", loc="left", fontsize=11, color=INK)
        a.text(0.03, 0.93, "shaded band: ±5%", transform=a.transAxes, color=MUTED, fontsize=9)
        a.text(0.03, 0.86, "labels: T/rho", transform=a.transAxes, color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig("charts/phase_boundary.png", dpi=170)
    plt.close(fig)


def selection():
    O, U = J("results/over_score.json")["per_rho"], J("results/under_score.json")["per_rho"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, P, ttl, T, thr in ((axs[0], O, "OVER regime (n = 48, T = 24, d = 96)", 24, (1, 2)),
                               (axs[1], U, "UNDER regime (n = 512, T = 32, d = 8)", 32, (4, 8))):
        rhos = sorted(float(r) for r in P)
        ax.axvspan(thr[0], thr[1], color=GRID, lw=0)
        for key, col, nm in (("M@1000000", BLUE, "train"), ("F_test@1000000", ORANGE, "fresh")):
            y = np.array([P[str(r)][key]["median"] for r in rhos])
            lo = y - np.array([P[str(r)][key]["ci_low"] for r in rhos])
            hi = np.array([P[str(r)][key]["ci_high"] for r in rhos]) - y
            ax.plot(rhos, y, color=col, lw=2.0, zorder=3)
            ax.errorbar(rhos, y, yerr=[lo, hi], fmt="o", ms=5.5, color=col, ecolor=col, elinewidth=1.2,
                        capsize=0, mec=PAPER, mew=1.0, zorder=4)
        ax.axhline(1 / T, color=MUTED, lw=1.0, ls=(0, (2, 3)))
        ax.text(0.105, 1 / T + 0.025, "chance (1 / T)", color=MUTED, fontsize=8.5)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 8, 16] if "UNDER" in ttl else [0.1, 0.25, 0.5, 1, 2, 4, 8])
        ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "8", "16"][: (8 if "UNDER" in ttl else 7)])
        ax.set_xlabel("signal-to-noise, rho")
        ax.set_title(ttl, loc="left", fontsize=11, color=INK)
        ax.set_ylim(-0.03, 1.05)
        ax.text(np.sqrt(thr[0] * thr[1]), 0.42, "Att-SVM\nbecomes\nfeasible", ha="center", color=MUTED, fontsize=8.5)
    axs[0].set_ylabel("fraction of attention / selections")
    axs[0].text(0.12, 0.93, "blue: attention mass on top token (training data)", color=BLUE, fontsize=9)
    axs[0].text(0.12, 0.86, "orange: picks the signal token (fresh data)", color=ORANGE, fontsize=9)
    fig.tight_layout()
    fig.savefig("charts/selection_vs_snr.png", dpi=170)
    plt.close(fig)


def stage2b():
    m = J("results/stage2b_test.json")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axs[0]
    arms = [("A1", "attention (theory form)"), ("A2", "attention (learned)"), ("B1", "mean-pool logistic"),
            ("B2", "flat logistic"), ("B3", "MLP")]
    for i, (k, nm) in enumerate(arms):
        e = m[k]
        y = 100 * e["acc_minus_majority"]
        col = BLUE if k.startswith("A") else ORANGE
        ax.plot([100 * e["ci99_low"], 100 * e["ci99_high"]], [i, i], color=col, lw=2.0, solid_capstyle="butt")
        ax.plot([y], [i], "o", ms=6.5, color=col, mec=PAPER, mew=1.0, zorder=3)
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_yticks(range(5))
    ax.set_yticklabels([nm for _, nm in arms])
    ax.invert_yaxis()
    ax.set_xlabel("test accuracy minus majority-class accuracy, percentage points\n(99% month-block intervals)")
    ax.set_title("No arm beats always-predicting-up", loc="left", fontsize=11, color=INK)
    ax.text(0.02, 0.93, "blue: attention", transform=ax.transAxes, color=BLUE, fontsize=9)
    ax.text(0.02, 0.86, "orange: baselines", transform=ax.transAxes, color=ORANGE, fontsize=9)
    ax = axs[1]
    nbs = sorted(int(k) for k in m["R2"])
    for key, col, nm in (("real", BLUE, "real returns"), ("gauss", ORANGE, "Gaussian null"), ("perm", AQUA, "labels permuted")):
        y = np.array([m["R2"][str(n)][key]["frac"] for n in nbs])
        ax.plot(nbs, y, color=col, lw=2.0, marker="o", ms=5.5, mec=PAPER, mew=1.0)
    ax.set_xlabel("batch size (samples whose selections must agree)")
    ax.set_ylabel("fraction with a feasible Att-SVM")
    ax.set_title("Real tokens vs random tokens", loc="left", fontsize=11, color=INK)
    ax.text(0.98, 0.93, "blue: real returns", transform=ax.transAxes, ha="right", color=BLUE, fontsize=9)
    ax.text(0.98, 0.86, "orange: Gaussian null", transform=ax.transAxes, ha="right", color=ORANGE, fontsize=9)
    ax.text(0.98, 0.79, "aqua: real tokens, labels permuted", transform=ax.transAxes, ha="right", color=AQUA, fontsize=9)
    fig.tight_layout()
    fig.savefig("charts/stage2b.png", dpi=170)
    plt.close(fig)


def stage4():
    cells = J("results/stage4_knn_dev.json")["cells"]
    rows = [(f"{model} / {name}", cells[f"{enc}|{ds}"])
            for ds, name in TEXT_DATASETS for enc, model in TEXT_ENCODERS]
    static = [cells[f"E0|{ds}"]["auc_mean"] for ds, _ in TEXT_DATASETS]

    fig, (auc, gap) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    fig.suptitle("Distractors are easy to spot, harder to filter", fontsize=20,
                 fontweight="bold", color=INK, x=0.02, ha="left")
    auc.axvspan(min(static), max(static), color=GRID, label="Static embedding range")
    gap.axvspan(0, 0.02, color="#dceee4")
    gap.axvline(0.02, color=AQUA, linewidth=1, linestyle="--")

    for i, (_, cell) in enumerate(rows):
        score = cell["auc_mean"]
        interval = [[score - cell["ci_low"]], [cell["ci_high"] - score]]
        auc.errorbar(score, i, xerr=interval, fmt="o", color=BLUE, capsize=3)
        auc.text(score - 0.014, i, f"{score:.3f}", va="center", ha="right", color=INK)
        delta = cell["gated_minus_k0"]
        gap.barh(i, delta, height=0.52, color=AQUA if delta <= 0.02 else ORANGE)
        gap.text(max(delta, 0.02) + 0.004, i, f"+{delta:.3f}", va="center", color=INK)

    auc.set_yticks(range(len(rows)), [label for label, _ in rows])
    auc.set_ylim(len(rows) - 0.5, -0.5)
    auc.set_xlim(0.47, 1.0)
    auc.set_title("Can we identify distractors?", loc="left", fontweight="bold")
    auc.set_xlabel("Native vs. distractor AUC (99% intervals)")
    auc.legend(loc="lower left", frameon=False, fontsize=9)
    gap.set_xlim(0, 0.19)
    gap.set_title("What does the top-32 filter recover?", loc="left", fontweight="bold")
    gap.set_xlabel("Extra dev log loss vs. clean mean pooling")
    for ax in (auc, gap):
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)

    fig.savefig("charts/stage4_distractors.png", dpi=170)
    plt.close(fig)


def cover():
    fig = plt.figure(figsize=(11, 3.2), facecolor=INK)
    fig.text(0.055, 0.78, "A T T E N T I O N   /   M A R G I N", color="#adbfed",
             fontsize=11, fontfamily="monospace")
    fig.text(0.055, 0.43, "When does attention\nfind the signal?", color=PAPER,
             fontsize=32, fontweight="bold", linespacing=1.05, va="center")
    fig.text(0.055, 0.13, "Token selection, noise, and the geometry of learning",
             color="#c4cee3", fontsize=10.5)

    ax = fig.add_axes((0.62, 0.13, 0.33, 0.74), facecolor=INK)
    x, y = np.meshgrid(np.arange(11), np.arange(7))
    ax.scatter(x, y, s=14, color="#64769f")
    ax.scatter(7, 4, s=530, facecolors="none", edgecolors="#f4ad70", alpha=0.35)
    ax.scatter(7, 4, s=230, facecolors="none", edgecolors="#f4ad70", alpha=0.65)
    ax.scatter(7, 4, s=52, color="#ffb774")
    ax.axhline(4, color="#f4ad70", alpha=0.28, linewidth=0.7)
    ax.axvline(7, color="#f4ad70", alpha=0.28, linewidth=0.7)
    ax.set(xlim=(-0.55, 10.55), ylim=(-0.55, 6.55), aspect="equal")
    ax.set_axis_off()
    fig.savefig("charts/cover.png", dpi=170)
    plt.close(fig)


def text_dilution():
    cells = J("results/score_2a_noselect.json")["cells"]
    rows = [(f"{model} / {name}", f"{enc}|{ds}|0.0")
            for ds, name in TEXT_DATASETS for enc, model in TEXT_ENCODERS]
    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    ax.axvline(0, color=INK, linewidth=1.2)
    for k, offset, color, marker, label in (
        (0, -0.15, BLUE, "o", "Clean text"),
        (64, 0.15, ORANGE, "s", "64 distractors"),
    ):
        scores = [cells[f"{key}|{k}"] for _, key in rows]
        means = np.array([cell["gap_M1_minus_M2"] for cell in scores])
        low = np.array([cell["ci_low"] for cell in scores])
        high = np.array([cell["ci_high"] for cell in scores])
        ax.errorbar(means, np.arange(len(rows)) + offset, xerr=[means - low, high - means],
                    fmt=marker, color=color, capsize=3, markersize=5.5, label=label)

    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.set_ylim(len(rows) + 0.2, -0.55)
    ax.set_xlabel("Test log loss: mean pooling minus attention (99% intervals)")
    ax.set_title("Distractors erase one-layer attention’s clean-text advantage",
                 loc="left", fontsize=16)
    ax.text(0.01, 0.14, "← Favors mean pooling", transform=ax.transAxes, color=MUTED)
    ax.text(0.99, 0.14, "Favors attention →", transform=ax.transAxes, ha="right", color=MUTED)
    ax.legend(loc="lower center", ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    fig.savefig("charts/text_dilution.png", dpi=170)
    plt.close(fig)


def stage2a_selectability():
    score = J("random stuff/sol-sprint/sol-4586196/runs/score-select.json")
    lp = score["lp"]
    conditions = (("real", BLUE, "Real contextual tokens"),
                  ("g_iso", MUTED, "Isotropic Gaussian"),
                  ("g_cov", ORANGE, "Covariance-matched Gaussian"),
                  ("perm", AQUA, "Permuted labels"))
    fig, axs = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    fig.suptitle("The real-vs-Gaussian gap is concentrated in PhraseBank", fontsize=20,
                 fontweight="bold", color=INK, x=0.04, y=0.97, ha="left")
    fig.text(0.04, 0.91, "Feasible fraction across batch sizes · 100 batches per condition",
             fontsize=10.5, color=MUTED)
    for j, (ds, name) in enumerate(TEXT_DATASETS):
        for i, (enc, model) in enumerate(TEXT_ENCODERS):
            ax = axs[i, j]
            key = f"{enc}|{ds}"
            batches = sorted(lp[key], key=int)
            for condition, color, label in conditions:
                xs, ys, lows, highs = [], [], [], []
                for batch in batches:
                    if condition not in lp[key][batch]:
                        continue
                    item = lp[key][batch][condition]
                    xs.append(int(batch))
                    ys.append(item["frac"])
                    lows.append(max(0, item["frac"] - item["wilson99_low"]))
                    highs.append(max(0, item["wilson99_high"] - item["frac"]))
                if xs:
                    ax.errorbar(xs, ys, yerr=[lows, highs], color=color, marker="o",
                                markersize=4, linewidth=1.6, elinewidth=0.9,
                                capsize=2, label=label)
            if enc == "E1":
                xs, ys = [], []
                lows, highs = [], []
                for batch in batches:
                    item = lp[f"E0|{ds}"][batch]["real"]
                    xs.append(int(batch))
                    ys.append(item["frac"])
                    lows.append(max(0, item["frac"] - item["wilson99_low"]))
                    highs.append(max(0, item["wilson99_high"] - item["frac"]))
                ax.errorbar(xs, ys, yerr=[lows, highs], color=INK, marker="s",
                            markersize=3.5, linewidth=1.4, elinewidth=0.8,
                            capsize=2, linestyle=(0, (3, 2)), label="Static E0")
            nearest = score["comparisons"][key]["nearest_batch"]
            ax.axvline(nearest, color=INK, alpha=0.32, linewidth=1, linestyle=(0, (2, 2)))
            if enc == "E2":
                ax.axvspan(314, 410, color=GRID, alpha=0.35, zorder=0)
            if i == 0:
                ax.set_title(name, loc="left", fontsize=11, color=INK, pad=7)
            ax.set_xscale("log", base=2)
            ax.set_xticks([16, 32, 64, 128, 256, 384],
                          ["16", "32", "64", "128", "256", "384"])
            ax.set_ylim(-0.03, 1.08)
            ax.grid(axis="x", visible=False)
            ax.tick_params(axis="y", length=0)
    fig.text(0.045, 0.69, "MiniLM · E1", rotation=90, va="center", ha="center",
             fontsize=9.5, fontweight="bold", color=INK)
    fig.text(0.045, 0.32, "FinBERT · E2", rotation=90, va="center", ha="center",
             fontsize=9.5, fontweight="bold", color=INK)
    fig.text(0.015, 0.5, "Fraction of feasible LP batches", rotation=90,
             va="center", ha="center", color=INK)
    fig.text(0.55, 0.045, "Sentences per batch, n", ha="center", color=INK)
    fig.text(0.11, 0.008,
             "Dashed line: G-iso transition batch · Shaded E2 region: n = 384 (exploratory)",
             fontsize=8, color=MUTED)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.855),
               ncol=5, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.77, bottom=0.12,
                        wspace=0.14, hspace=0.27)
    fig.savefig("charts/stage2a-selectability.png", dpi=180)
    plt.close(fig)


cover()
phase()
selection()
stage2b()
stage4()
text_dilution()
stage2a_selectability()
print("charts written")
