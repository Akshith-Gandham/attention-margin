"""Render numeric Sol scorecards without rerunning or rescoring the experiments."""
import argparse
import json
from pathlib import Path
from statistics import mean

ARMS = ("M1", "M2", "SA2", "broadcast")
CELLS = ("E1|sst2", "E2|sst2", "E2|tfn")
LABELS = ("MiniLM · SST-2", "FinBERT · SST-2", "FinBERT · Twitter Finance")
COLORS = ("#525b69", "#355dc2", "#087768", "#b84a28")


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


def test_readout(metrics, out):
    import matplotlib.pyplot as plt

    lines = ["## Stage 4a held-out comparisons", "",
             "Positive log-loss gaps favor SA2. Intervals are the registered 99% sentence bootstrap.",
             "", "| Encoder and dataset | Distractors | M1 − SA2 | M2 − SA2 | Broadcast − SA2 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, sharex=True, layout="constrained")
    for ax, k in zip(axes, (0, 64)):
        ax.axvline(0, color="#525b69", linewidth=1)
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
        ax.set_title(f"{k} distractors")
        ax.set_xlabel("Comparator log loss − SA2 log loss")
        ax.set_yticks(range(len(LABELS)), LABELS)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    fig.savefig(out / "stage4a-test.png", dpi=170)
    plt.close(fig)
    lines += ["", "![Paired test log-loss gaps and 99% intervals](stage4a-test.png)", ""]
    for key, row in metrics["predictions"].items():
        outcome = "held" if row["holds"] else "missed"
        lines.append(f"- **{key}** {outcome} ({row['cells']} of 3 settings, {row['needed']} needed).")
    return lines


def diagnostic_readout(metrics, out):
    import matplotlib.pyplot as plt

    lines = ["## Stage 4a development diagnostics", "",
             "Models tuned with 64 distractors. Deltas are coherent minus isolated at the same count.",
             "", "| Encoder and dataset | Arm | Δ log loss | Δ native mass |",
             "| --- | --- | ---: | ---: |"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    keys = ("loss", "native_mass")
    for i, (cell, label) in enumerate(zip(CELLS, LABELS)):
        for j, (arm, color) in enumerate(zip(ARMS, COLORS)):
            values = metrics[f"{cell}|64"][arm]
            deltas = [values[f"coherent64|{key}"] - values[f"isolated64|{key}"] for key in keys]
            lines.append(f"| {label} | {arm} | {deltas[0]:+.3f} | {deltas[1]:+.1%} |")
            for ax, delta in zip(axes, deltas):
                ax.barh(i + 0.17 * (j - 1.5), delta, height=0.14, color=color,
                        label=arm if i == 0 else None)
    for ax, title in zip(axes, ("Change in log loss", "Change in native-token mass")):
        ax.axvline(0, color="#525b69", linewidth=1)
        ax.set_title(title)
        ax.set_yticks(range(len(LABELS)), LABELS)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    fig.savefig(out / "stage4a-diagnostic.png", dpi=170)
    plt.close(fig)
    return lines + ["", "![Development changes under coherent distractors](stage4a-diagnostic.png)"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True, help="Sol runs directory or a local copy")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sections = [["# Sol sprint readout"], synthetic(args.runs)]
    for name, render, pending in (
        ("score-test.json", test_readout, "Stage 4a held-out scorecard pending."),
        ("score-diagnostic.json", diagnostic_readout, "Stage 4a diagnostic scorecard pending."),
    ):
        path = args.runs / name
        sections.append(render(load(path), args.out) if path.is_file() else [pending])
    (args.out / "README.md").write_text("\n\n".join("\n".join(section) for section in sections if section) + "\n")


if __name__ == "__main__":
    main()
