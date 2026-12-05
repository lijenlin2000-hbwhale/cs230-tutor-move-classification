"""Render the six manuscript assets using the verified aggregate releases."""
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figures.architecture import architecture
from matplotlib.lines import Line2D

from verify import LABELS, MODELS, PAIRS, ROOT, SEEDS, load_verified

OUTPUT = ROOT / "build" / "results"
SPLITS = ("dev", "test")
NAMES = ("Historical development", "Held-out")
COLORS = ("#276483", "#975329", "#434343")
MARKERS = ("o", "s", "^")


def values(results, split, model):
    seeds = (42,) if model in MODELS[:2] else SEEDS
    return [results[split, model, seed] for seed in seeds]


def statistic(numbers):
    point = f"{mean(numbers):.6f}"
    if len(numbers) == 1:
        return point
    return rf"${point} \pm {stdev(numbers):.6f}$"


def table(columns, header, rows, caption):
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\caption{" + caption + "}",
             r"\begin{tabular}{" + columns + "}", r"\hline", header + r" \\", r"\hline"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def main_table(results):
    rows = []
    for model in MODELS:
        cells = [statistic([v[m] for v in values(results, split, model)])
                 for split in SPLITS for m in (("macro_f1",) if split == "dev" else ("macro_f1", "accuracy"))]
        rows.append([model, *cells])
    header = r"Condition & Dev macro-F1 & Held-out macro-F1 & Held-out accuracy"
    return table("lrrr", header, rows,
                 "Single fits for E0a and E0b. Neural scores give the mean and sample SD across "
                 "seeds 42, 43 and 44. Development uses original inference policies. Held-out neural "
                 "evaluation uses qualified T4 FP32. E3-k4 and E1-P are exploratory.")


def class_table(results):
    rows = []
    for split, split_name in zip(SPLITS, NAMES):
        for model in MODELS:
            scores = [mean(v["per_class"][label]["f1"] for v in values(results, split, model)) for label in LABELS]
            rows.append([split_name, model, *[f"{score:.6f}" for score in scores]])
    return table("llrrrr", "Partition & Condition & " + " & ".join(k.title() for k in LABELS), rows,
                 "Class F1 for each baseline fit and equal-weight means over three neural seeds. "
                 "Development uses historical policies and held-out neural scores use T4 FP32.")


def paired_table(held):
    rows = []
    for a, b in PAIRS:
        comp = held["comparisons"][a + " minus " + b]
        for seed in SEEDS:
            result = comp["seeds"][str(seed)]
            lo, hi = result["conditional_interval"]
            numbers = (result["delta"], result["accuracy_delta"], lo, hi)
            rows.append([a + r" $-$ " + b, str(seed), *[f"${x:+.6f}$" for x in numbers]])
    return table("llrrrr", r"Held-out contrast & Seed & $\Delta$ macro-F1 & $\Delta$ accuracy & Lower & Upper",
                 rows, "Signed held-out differences. Lower and upper give the conditional 95\\% "
                 "component-bootstrap interval for the individual seed's macro-F1 difference.")


def macros(held):
    primary = held["comparisons"]["E2 minus E2R-LM v2.1"]
    donor = held["donor"]
    design = json.loads((ROOT / "evidence/design.json").read_bytes())
    from verify import read_csv
    probe = read_csv("probe_metrics.csv")[0]
    data = {"GTrainTurns": int(probe["n_train"]), "GDevTurns": int(probe["n_dev"]), "GHeldTurns": donor["n"], "GHeldDialogues": design["heldout_dialogues"],
            "GHeldComponents": design["heldout_components"], "GHeldCells": len(held["cells"]), "GTrainingSeeds": len(SEEDS),
            "GSharedDraws": design["bootstrap_draws"], "GPrimaryDelta": f'{primary["mean"]:.6f}',
            "GPrimarySampleSD": f'{primary["sample_sd"]:.6f}', "GPrimaryPositiveSeeds": primary["sign_counts"]["+"],
            "GPrimaryNegativeSeeds": primary["sign_counts"]["-"], "GExactDonors": donor["tiers"]["exact"],
            "GContextPositive": donor["n_C"], "GStrictContext": donor["n_S"]}
    return "".join("\\newcommand{\\" + key + "}{" + str(value) + "}\n"
                   for key, value in data.items())


def forest_figure(held):
    fig, ax = plt.subplots(figsize=(7.0, 4.55), layout="constrained")
    ax.axvline(0, color="#828282", linewidth=0.85, linestyle="--")
    for i, (a, b) in enumerate(PAIRS):
        comp = held["comparisons"][a + " minus " + b]
        for seed, offset, color, marker in zip(SEEDS, (-.21, 0, .21), COLORS, MARKERS):
            v = comp["seeds"][str(seed)]
            lo, hi = v["conditional_interval"]
            y = i + offset
            ax.plot([lo, hi], [y, y], color=color, linewidth=1.4)
            ax.plot(v["delta"], y, marker=marker, color=color, markersize=4.6)
    ax.set_yticks(range(len(PAIRS)), [f"{a} − {b}" for a, b in PAIRS])
    ax.set_ylim(len(PAIRS)-.45, -.55)
    extent = max(abs(x) for c in held["comparisons"].values() for v in c["seeds"].values()
                 for x in [v["delta"], *v["conditional_interval"]])
    ax.set_xlim(-extent * 1.1, extent * 1.1)
    ax.set_xlabel("Held-out macro-F1 difference (first condition minus second)")
    ax.set_title("Paired differences with conditional 95% component intervals", loc="left")
    handles = [Line2D([], [], color=c, marker=m, linewidth=1.3, label=f"Seed {s}")
               for s, c, m in zip(SEEDS, COLORS, MARKERS)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.09), ncol=3, frameon=False)
    return fig


def error_figure(results):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2, 4.7), layout="constrained")
    for ax, (i, j) in zip(axes, ((0, 1), (1, 0))):
        for split, offset, color, marker in zip(SPLITS, (-.14, .14), COLORS, MARKERS):
            rates = []
            for model in MODELS:
                matrices = [v["confusion_matrix" if split == "dev" else "confusion"] for v in values(results, split, model)]
                rates.append(mean(matrix[i][j] / sum(matrix[i]) for matrix in matrices))
            ax.plot(rates, [n + offset for n in range(len(MODELS))], marker=marker, linestyle="none",
                    color=color, label=NAMES[SPLITS.index(split)], markersize=5)
        ax.set_title(f"Gold {LABELS[i].title()} → {LABELS[j].title()}")
        ax.set_xlim(-.05, 1.05)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.set_xlabel("Fraction of gold class")
    axes[0].set_yticks(range(len(MODELS)), MODELS)
    axes[0].set_ylim(len(MODELS)-.5, -.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    return fig


def depth_figure():
    from verify import read_csv
    probes = sorted(read_csv("probe_metrics.csv"), key=lambda row: int(row["level"]))
    fig, ax = plt.subplots(figsize=(5.3, 2.7), layout="constrained")
    ax.plot([int(row["level"]) for row in probes], [float(row["macro_f1"]) for row in probes],
            color=COLORS[0], marker="o", markersize=3.5)
    ax.set(xticks=range(len(probes)), ylim=(0, 1), xlabel="Probe level (0 = embedding output)",
           ylabel="Development macro-F1", title="E1-L · frozen E1 encoder, seed 42")
    return fig


def render():
    results, held, _ = load_verified()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    settings = json.loads((ROOT / "configs/scientific-settings.json").read_bytes())
    with TemporaryDirectory(dir=OUTPUT) as directory:
        stage = Path(directory)
        for filename, content in (("main-models.tex", main_table(results)), ("class-f1.tex", class_table(results)),
                                  ("paired-seeds.tex", paired_table(held)), ("macros.tex", macros(held))):
            (stage / filename).write_text(content, encoding="utf-8")
        with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
            for filename, figure in (("paired-forest.pdf", forest_figure(held)), ("focus-probing.pdf", error_figure(results)),
                                     ("architecture.pdf", architecture(settings)), ("e1-l-depth.pdf", depth_figure())):
                figure.savefig(stage / filename, metadata={"CreationDate": None, "ModDate": None})
                plt.close(figure)
        for path in sorted(stage.iterdir()):
            path.replace(OUTPUT / path.name)
    print("Wrote eight B.3 assets in build/results/.")


if __name__ == "__main__":
    render()
