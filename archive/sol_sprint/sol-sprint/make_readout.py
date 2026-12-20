"""Render numeric Sol scorecards without rerunning or rescoring the experiments."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev

ARMS = ("M1", "M2", "SA2", "broadcast")
CELLS = ("E1|sst2", "E2|sst2", "E2|tfn")
LABELS = ("MiniLM · SST-2", "FinBERT · SST-2", "FinBERT · Twitter Finance")
COLORS = ("#526784", "#3157a4", "#08796f", "#c65a35")
INK = "#172541"
PAPER = "#f5f2ea"
PANEL = "#fffdf8"
GRID = "#d6dbe3"


def style_axis(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=INK)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def load(path):
    return json.loads(path.read_text())["metrics"]


def synthetic(runs):
    rows = []
    for path in sorted((runs / "synthetic").glob("task-*.json")):
        entry = json.loads(path.read_text())
        config = entry["manifest"]["config"]
        rows.append((config["task"], config["seed"], entry["metrics"]))
    if not rows:
        return []
    expected = {(task, seed) for task in ("local", "relational") for seed in range(3)}
    if len(rows) != len(expected) or {(task, seed) for task, seed, _ in rows} != expected:
        raise ValueError("Expected all six unique synthetic task/seed results")
    lines = [
        "## Synthetic development controls",
        "",
        "Means over three seeds per task. Uniform pooling gives the two planted tokens 2/24 of the mass.",
        "",
        "| Task | Arm | Log loss ↓ | Accuracy ↑ | Planted mass |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for task in ("local", "relational"):
        group = [result for condition, _, result in rows if condition == task]
        for arm in ARMS:
            loss = mean(r[arm]["logloss"] for r in group)
            accuracy = mean(r[arm]["accuracy"] for r in group)
            mass = mean(r[arm].get("planted_mass", 2 / 24) for r in group)
            lines.append(f"| {task} | {arm} | {loss:.3f} | {accuracy:.1%} | {mass:.1%} |")
        lines.append(f"| {task} | Planted-token oracle | — | {mean(r['oracle_acc'] for r in group):.1%} | — |")
    lines += ["", "| Task | Seed | M1 log loss | M2 log loss / mass | SA2 log loss / mass | Broadcast log loss / mass |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for task, seed, result in sorted(rows):
        values = [f"{result['M1']['logloss']:.3f}"]
        values += [f"{result[a]['logloss']:.3f} / {result[a]['planted_mass']:.1%}" for a in ARMS[1:]]
        lines.append(f"| {task} | {seed} | " + " | ".join(values) + " |")
    return lines


def test_readout(metrics, out, figures):
    import matplotlib.pyplot as plt

    lines = ["## Stage 4a held-out comparisons", "",
             "Positive log-loss gaps favor SA2. Intervals are the registered 99% sentence bootstrap.",
             "", "| Encoder and dataset | Distractors | M1 − SA2 | M2 − SA2 | Broadcast − SA2 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    fig = plt.figure(figsize=(12, 5.6), facecolor=PAPER, layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(4, 1.25), hspace=0.32)
    axes = (fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1], sharey=None))
    axes[1].sharey(axes[0])
    axes[1].sharex(axes[0])
    for ax, k in zip(axes, (0, 64)):
        style_axis(ax)
        ax.axvline(0, color=INK, linewidth=1.1, alpha=0.8)
        for i, (cell, label) in enumerate(zip(CELLS, LABELS)):
            vals = []
            for j, (arm, color) in enumerate(zip(("M1", "M2", "broadcast"), (COLORS[0], COLORS[1], COLORS[3]))):
                item = metrics[f"{cell}|{k}"][f"{arm}_minus_SA2"]
                center = item["mean"]
                lower, upper = item["sentence_ci99"]
                y = i + 0.19 * (j - 1)
                ax.hlines(y, lower, upper, color=color)
                ax.plot(center, y, "o", color=color, label=arm if i == 0 else None)
                vals.append(f"{center:+.3f} [{lower:+.3f}, {upper:+.3f}]")
            lines.append(f"| {label} | {k} | " + " | ".join(vals) + " |")
        ax.set_title(f"{k} distractors", color=INK, fontweight="bold")
        ax.set_xlabel("Comparator log loss − SA2 log loss")
        ax.set_yticks(range(len(LABELS)), LABELS)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    verdict_ax = fig.add_subplot(grid[1, :])
    style_axis(verdict_ax)
    verdict_ax.set_title("Registered predictions · threshold = 2 of 3 cells", color=INK,
                         loc="left", fontsize=10, fontweight="bold")
    descriptions = ("SA2 beats M2 · k=64", "SA2 within 0.02 of M1 · k=64",
                    "SA2 not >0.02 worse than M2 · k=0")
    positions = (2, 1, 0)
    for result, description, y in zip(metrics["predictions"].values(), descriptions, positions):
        holds = result["holds"]
        verdict_ax.barh(y, 3, height=0.48, color=GRID, alpha=0.55, zorder=1)
        verdict_ax.barh(y, result["cells"], height=0.48,
                        color=COLORS[2] if holds else COLORS[3], zorder=2)
        verdict_ax.text(3.08, y, f"{result['cells']}/3 · {'HELD' if holds else 'MISSED'}",
                        va="center", ha="left", color=COLORS[2] if holds else COLORS[3],
                        fontsize=9, fontweight="bold")
    verdict_ax.axvline(2, color=INK, linewidth=1.2, linestyle=(0, (3, 2)), zorder=3)
    verdict_ax.set_yticks(positions, [f"{key}  ·  {label}" for key, label in
                                      zip(metrics["predictions"], descriptions)])
    verdict_ax.set_xlim(0, 4.4)
    verdict_ax.set_xticks((0, 1, 2, 3), ("0", "1", "needed: 2", "3"))
    verdict_ax.tick_params(axis="y", length=0, labelsize=8)
    verdict_ax.grid(axis="x", color=GRID, linewidth=0.6, alpha=0.6)
    verdict_ax.set_axisbelow(True)
    verdict_ax.set_xlabel("Confirmatory cells meeting prediction", color=INK)
    fig.savefig(figures / "stage4a-test.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    image = Path(os.path.relpath(figures / "stage4a-test.png", out)).as_posix()
    lines += ["", f"![Paired test log-loss gaps, 99% intervals, and registered prediction outcomes]({image})", ""]
    for key, row in metrics["predictions"].items():
        outcome = "held" if row["holds"] else "missed"
        lines.append(f"- **{key}** {outcome} ({row['cells']} of 3 settings, {row['needed']} needed).")
    return lines


def diagnostic_readout(metrics, out, figures):
    import matplotlib.pyplot as plt

    lines = ["## Stage 4a development diagnostics", "",
             "Models tuned with 64 distractors. Deltas are coherent minus isolated at the same count.",
             "", "| Encoder and dataset | Arm | Δ log loss | Δ native mass |",
             "| --- | --- | ---: | ---: |"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharex=True, sharey=True, facecolor=PAPER)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.77, bottom=0.25, wspace=0.06)
    keys = ("loss", "native_mass")
    markers = ("o", "s", "D", "^")
    for i, (cell, label) in enumerate(zip(CELLS, LABELS)):
        ax = axes[i]
        for arm, color, marker in zip(ARMS, COLORS, markers):
            values = metrics[f"{cell}|64"][arm]
            deltas = [values[f"coherent64|{key}"] - values[f"isolated64|{key}"] for key in keys]
            lines.append(f"| {label} | {arm} | {deltas[0]:+.3f} | {deltas[1]:+.1%} |")
            ax.scatter(deltas[1] * 100, deltas[0], color=color, marker=marker,
                       s=58, label=arm if i == 0 else None, zorder=3)
        style_axis(ax)
        ax.axhline(0, color=INK, linewidth=0.8, linestyle="--", alpha=0.65)
        ax.axvline(0, color=INK, linewidth=0.8, linestyle="--", alpha=0.65)
        ax.set_title(label)
        ax.grid(axis="both", color="#d8dde5", linewidth=0.6, alpha=0.65)
    axes[0].set_ylabel("Loss change · coherent − isolated")
    for ax in axes:
        ax.set_xlabel("Native mass change · percentage points")
    axes[0].set_xlim(-6.5, 0.8)
    axes[0].set_ylim(0.5, 1.9)
    fig.suptitle("Coherent distractors raise loss even when native mass barely moves",
                 fontsize=13, y=0.98, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, 0.89))
    fig.text(0.5, 0.04, "Mean over 3 development seeds per cell · diagnostic, not confirmatory",
             ha="center", fontsize=9, color="#525b69")
    fig.savefig(figures / "stage4a-diagnostic.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    image = Path(os.path.relpath(figures / "stage4a-diagnostic.png", out)).as_posix()
    return lines + ["", f"![Coherent-minus-isolated log-loss and native-mass changes]({image})"]


def adaptation_readout(out, figures):
    import matplotlib.pyplot as plt

    path = Path(__file__).with_name("readout") / "adaptive-6.json"
    rows = json.loads(path.read_text())["rows"]
    conditions = ("same", "rescaled", "rotated_rescaled")
    methods = ("unchanged", "target_whitening", "target_whitening_and_alignment")
    labels = ("No adaptation", "Whiten · 4 unlabeled", "Whiten + align · 4 paired")
    levels = (0.750, 0.9409)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), layout="constrained")
    image = None
    for ax, level in zip(axes, levels):
        selected = [row for row in rows if abs(row["correlation"] - level) < 1e-4]
        assert len(selected) == 4, f"Expected four seeds at correlation {level}"
        values, deviations = [], []
        for method in methods:
            means, sds = [], []
            for condition in conditions:
                scores = [row["metrics"][condition][method]["intact"]["accuracy"]
                          for row in selected]
                means.append(mean(scores))
                sds.append(stdev(scores))
            values.append(means)
            deviations.append(sds)
        image = ax.imshow(values, cmap="RdYlGn", vmin=0.45, vmax=1.0, aspect="auto")
        ax.set_title(f"Signal correlation {level:.3f}")
        ax.set_xticks(range(len(conditions)), ("No shift", "Rescale", "Rotate + rescale"))
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else ("", "", ""))
        for i, row in enumerate(values):
            for j, accuracy in enumerate(row):
                ax.text(j, i, f"{accuracy:.1%}\n± {deviations[i][j]:.1%}",
                        ha="center", va="center", fontsize=9, color="#18212b")
    assert image is not None
    fig.suptitle("Target adaptation helps with scale shift; rotation needs paired alignment",
                 fontsize=13)
    fig.colorbar(image, ax=axes, shrink=0.84, label="Accuracy")
    fig.text(0.5, -0.02,
             "Mean ± SD across four seeds · whitening uses four unlabeled target sequences · alignment uses paired examples",
             ha="center", fontsize=9, color="#525b69")
    fig.savefig(figures / "covariance-adaptation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    image_ref = Path(os.path.relpath(figures / "covariance-adaptation.png", out)).as_posix()
    return ["## Synthetic covariance adaptation", "",
            "Accuracy on intact evaluations. The alignment arm receives paired target examples.", "",
            f"![Accuracy across shifts and adaptation methods]({image_ref})"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True, help="Sol runs directory or a local copy")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figures", type=Path, help="Figure output directory (defaults to --out)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    figures = args.figures or args.out
    figures.mkdir(parents=True, exist_ok=True)
    sections = [["# Sol sprint readout"], synthetic(args.runs)]
    for name, render, pending in (
        ("score-test.json", test_readout, "Stage 4a held-out scorecard pending."),
        ("score-diagnostic.json", diagnostic_readout, "Stage 4a diagnostic scorecard pending."),
    ):
        path = args.runs / name
        sections.append(render(load(path), args.out, figures) if path.is_file() else [pending])
    sections.append(adaptation_readout(args.out, figures))
    (args.out / "README.md").write_text("\n\n".join("\n".join(section) for section in sections if section) + "\n")


if __name__ == "__main__":
    main()
