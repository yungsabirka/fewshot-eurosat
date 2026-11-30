"""Turn results/results.csv and results/confusion_k5.csv into figures and a table.

Usage:
    python scripts/make_figures.py
Output:
    results/figures/accuracy_vs_k.png
    results/figures/confusion_k5.png
    results/summary.md
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fewshot_eurosat.data import CLASSES, PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Fixed colour per method (never re-assigned when methods are added or removed).
METHOD_COLORS = {
    "ProtoNet": "#2a78d6",
    "Linear probe": "#eb6834",
    "Fine-tuning": "#1baf7a",
    "CLIP ProtoNet": "#6250d6",
    "CLIP zero-shot": "#e87ba4",
}
# Methods that also use unlabelled images, each paired with the method it improves.
GAIN_PAIRS = {
    "ProtoNet + soft k-means": ("ProtoNet", "#008300"),
    "ProtoNet + soft k-means (transductive)": ("ProtoNet", "#eda100"),
    "Linear probe + pseudo-labels": ("Linear probe", "#e34948"),
}
# Rotation-averaged variants and their v1.0 counterparts (paired tables only).
ROTATION_PAIRS = {
    "ProtoNet + rotation-avg prototypes": "ProtoNet",
    "ProtoNet + rotation-avg + TTA": "ProtoNet",
    "Linear probe + rotation-avg + TTA": "Linear probe",
    "Fine-tuning + TTA": "Fine-tuning",
    "ProtoNet + rotation-avg + soft k-means": "ProtoNet",
    "Linear probe + rotation-avg + pseudo-labels": "Linear probe",
}
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"


def style_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_accuracy_vs_k(results: pd.DataFrame) -> None:
    summary = results.groupby(["method", "k_shot"]).accuracy.agg(["mean", "std"]).reset_index()
    methods = [m for m in METHOD_COLORS if m in set(summary.method) and m != "CLIP zero-shot"]
    k_values = sorted(summary.k_shot.unique())
    k_values = [k for k in k_values if k > 0]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    offsets = np.linspace(-0.04, 0.04, len(methods))  # small shifts so whiskers do not overlap
    end_values = {}
    for offset, method in zip(offsets, methods):
        rows = summary[(summary.method == method) & (summary.k_shot > 0)].sort_values("k_shot")
        x = rows.k_shot.to_numpy() * 10**offset
        ax.errorbar(
            x, rows["mean"], yerr=rows["std"], color=METHOD_COLORS[method], linewidth=2,
            marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5,
            elinewidth=1.5, capsize=4, label=method,
        )
        end_values[method] = rows["mean"].iloc[-1]

    # Direct labels to the right of the last point, nudged apart so they never overlap.
    label_y = {}
    for method, value in sorted(end_values.items(), key=lambda item: item[1]):
        floor = max(label_y.values(), default=-np.inf) + 1.8
        label_y[method] = max(value, floor)
    for method, value in end_values.items():
        ax.annotate(
            f"{method}  {value:.1f}%", (k_values[-1] * 1.18, label_y[method]),
            va="center", fontsize=9, color=TEXT, annotation_clip=False,
        )

    zero_shot = summary[summary.method == "CLIP zero-shot"]
    if not zero_shot.empty:
        value = zero_shot["mean"].iloc[0]
        ax.axhline(value, color=METHOD_COLORS["CLIP zero-shot"], linewidth=1.5, linestyle="--")
        ax.annotate(
            f"CLIP zero-shot (no images)  {value:.1f}%", (k_values[0], value),
            xytext=(0, 6), textcoords="offset points", fontsize=9, color=TEXT,
        )

    ax.set_xscale("log")
    ax.set_xticks(k_values, [str(k) for k in k_values])
    ax.minorticks_off()
    ax.set_xlim(k_values[0] * 0.8, k_values[-1] * 2.6)  # room for the direct labels
    ax.set_xlabel("Labelled images per class (K)", color=TEXT)
    ax.set_ylabel("Test accuracy (%)", color=TEXT)
    ax.set_title(
        "Few-shot EuroSAT, 10 classes: mean ± std over random support sets",
        color=TEXT, loc="left", fontsize=11,
    )
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "accuracy_vs_k.png", dpi=150)
    plt.close(fig)


def plot_unlabelled_gain(results: pd.DataFrame) -> None:
    """Paired gain (method minus its base, same support set) against K."""
    wide = results.pivot_table(index=["k_shot", "seed"], columns="method", values="accuracy")
    methods = [m for m in GAIN_PAIRS if m in wide]
    if not methods:
        return
    k_values = [k for k in sorted(results.k_shot.unique()) if k > 0]
    positions = np.arange(len(k_values))

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axhline(0, color=TEXT_MUTED, linewidth=1)
    offsets = np.linspace(-0.27, 0.27, len(methods))
    for offset, method in zip(offsets, methods):
        base, color = GAIN_PAIRS[method]
        gain = (wide[method] - wide[base]).dropna().groupby(level="k_shot").agg(["mean", "std"])
        gain = gain.loc[k_values]
        ax.errorbar(
            positions + offset, gain["mean"], yerr=gain["std"], color=color, linewidth=0,
            elinewidth=1.5, capsize=4, marker="o", markersize=8, markeredgecolor="white",
            markeredgewidth=1.5, label=f"{method}  (vs {base})",
        )
        for x, value in zip(positions + offset, gain["mean"]):
            ax.annotate(f"{value:+.1f}", (x, value), xytext=(9, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=TEXT)

    ax.set_xticks(positions, [str(k) for k in k_values])
    ax.set_xlim(-0.5, len(k_values) - 0.4)
    ax.set_xlabel("Labelled images per class (K)", color=TEXT)
    ax.set_ylabel("Gain in test accuracy (points)", color=TEXT)
    ax.set_title(
        "Unlabelled images help most when labels are scarcest\n"
        "paired gain on the same support sets, mean ± std over 20 draws",
        color=TEXT, loc="left", fontsize=11,
    )
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "unlabelled_gain.png", dpi=150)
    plt.close(fig)


def plot_v11_summary(results: pd.DataFrame) -> None:
    """v1.0 baselines (grey) against the best v1.1 combinations (colour)."""
    series = {  # method: (label, colour, dashed)
        "ProtoNet": ("ProtoNet (v1.0)", TEXT_MUTED, True),
        "Fine-tuning": ("Fine-tuning (v1.0)", "#a3a29c", True),
        "ProtoNet + rotation-avg + soft k-means": (
            "ProtoNet + rotation-avg + soft k-means (no training)", "#008300", False),
        "Linear probe + rotation-avg + TTA": ("Linear probe + rotation-avg + TTA", "#eb6834", False),
    }
    if not all(m in set(results.method) for m in series):
        return
    summary = results.groupby(["method", "k_shot"]).accuracy.agg(["mean", "std"]).reset_index()
    k_values = [1, 5, 10]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    offsets = np.linspace(-0.03, 0.03, len(series))
    end_values = {}
    for offset, (method, (label, color, dashed)) in zip(offsets, series.items()):
        rows = summary[(summary.method == method) & summary.k_shot.isin(k_values)].sort_values("k_shot")
        x = rows.k_shot.to_numpy() * 10**offset
        ax.errorbar(
            x, rows["mean"], yerr=rows["std"], color=color, linewidth=2,
            linestyle="--" if dashed else "-", marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, elinewidth=1.5, capsize=4, label=label,
        )
        end_values[label] = rows["mean"].iloc[-1]

    label_y = {}
    for label, value in sorted(end_values.items(), key=lambda item: item[1]):
        label_y[label] = max(value, max(label_y.values(), default=-np.inf) + 1.8)
    for label, value in end_values.items():
        ax.annotate(f"{value:.1f}%", (k_values[-1] * 1.15, label_y[label]), va="center",
                    fontsize=9, color=TEXT, annotation_clip=False)

    ax.set_xscale("log")
    ax.set_xticks(k_values, [str(k) for k in k_values])
    ax.minorticks_off()
    ax.set_xlim(0.8, 14)
    ax.set_xlabel("Labelled images per class (K)", color=TEXT)
    ax.set_ylabel("Test accuracy (%)", color=TEXT)
    ax.set_title(
        "v1.1: unlabelled images and rotation averaging lift every K\n"
        "mean ± std over 20 support sets (fine-tuning: 10), same seeds for all methods",
        color=TEXT, loc="left", fontsize=11,
    )
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "accuracy_vs_k_v11.png", dpi=150)
    plt.close(fig)


def plot_novel_classes() -> None:
    """v1.2: 5-way ProtoNet on classes the body never trained on, one panel per direction."""
    path = RESULTS_DIR / "novel_classes.csv"
    if not path.exists():
        return
    table = pd.read_csv(path)
    style = {  # body: (colour, dashed)
        "ImageNet (frozen)": (TEXT_MUTED, True),
        "Base-trained (supervised)": ("#1baf7a", False),
        "Base-trained (episodic)": ("#2a78d6", False),
    }
    group_names = {
        "A": "Crop, HerbVeg, Industrial, PermCrop, River",
        "B": "Forest, Highway, Pasture, Residential, SeaLake",
    }
    k_values = sorted(table.k_shot.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, test_group in zip(axes, ("B", "A")):
        part = table[table.test_group == test_group]
        summary = part.groupby(["body", "k_shot"]).accuracy.agg(["mean", "std"]).reset_index()
        offsets = np.linspace(-0.03, 0.03, len(style))
        for offset, (body, (color, dashed)) in zip(offsets, style.items()):
            rows = summary[summary.body == body].sort_values("k_shot")
            ax.errorbar(
                rows.k_shot * 10**offset, rows["mean"], yerr=rows["std"], color=color,
                linewidth=2, linestyle="--" if dashed else "-", marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, elinewidth=1.5, capsize=4,
                label=body,
            )
        ax.set_xscale("log")
        ax.set_xticks(k_values, [str(k) for k in k_values])
        ax.minorticks_off()
        ax.set_xlabel("Labelled images per new class (K)", color=TEXT)
        ax.set_title(f"Test on new classes: {group_names[test_group]}",
                     color=TEXT, loc="left", fontsize=9.5)
        style_axes(ax)
    axes[0].set_ylabel("5-way test accuracy (%)", color=TEXT)
    axes[1].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.suptitle(
        "v1.2: ProtoNet on 5 classes the body never trained on (body trained on the other 5)",
        color=TEXT, fontsize=11, x=0.01, ha="left",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "novel_classes.png", dpi=150)
    plt.close(fig)


def plot_per_class_rotation() -> None:
    """Dumbbell chart: per-class accuracy of ProtoNet before and after rotation averaging (K = 5)."""
    path = RESULTS_DIR / "per_class_rotation.csv"
    if not path.exists():
        return
    per_class = pd.read_csv(path).groupby(["class", "method"]).accuracy.mean().unstack("method")
    before, after = per_class["ProtoNet"], per_class["ProtoNet + rotation-avg + TTA"]
    order = (after - before).sort_values().index  # biggest gain at the top
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, name in enumerate(order):
        ax.plot([before[name], after[name]], [i, i], color=GRID, linewidth=3, zorder=1)
    ax.scatter(before[order], y, s=64, color=TEXT_MUTED, edgecolor="white", linewidth=1.5,
               zorder=2, label="ProtoNet (v1.0)")
    ax.scatter(after[order], y, s=64, color=METHOD_COLORS["ProtoNet"], edgecolor="white",
               linewidth=1.5, zorder=3, label="+ rotation-averaged prototypes and TTA")
    for i, name in enumerate(order):
        gain = after[name] - before[name]
        ax.annotate(f"{gain:+.1f}", (max(before[name], after[name]), i), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, list(order), fontsize=9)
    ax.set_xlabel("Test accuracy of the class (%)", color=TEXT)
    ax.set_title(
        "Rotation averaging helps every class except Forest, River most\n"
        "per-class test accuracy, ProtoNet with K = 5, mean over 20 support sets",
        color=TEXT, loc="left", fontsize=11,
    )
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "per_class_rotation.png", dpi=150)
    plt.close(fig)


def plot_confusion(confusion: pd.DataFrame, methods: list[str]) -> None:
    methods = [m for m in methods if m in set(confusion.method)]
    fig, axes = plt.subplots(1, len(methods), figsize=(6.2 * len(methods), 5.6))
    axes = np.atleast_1d(axes)
    for ax, method in zip(axes, methods):
        counts = (
            confusion[confusion.method == method]
            .pivot(index="true", columns="predicted", values="count")
            .loc[list(CLASSES), list(CLASSES)]
            .to_numpy()
        )
        percent = 100 * counts / counts.sum(axis=1, keepdims=True)  # each row sums to 100
        ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if percent[i, j] >= 1:
                    ax.text(
                        j, i, f"{percent[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if percent[i, j] > 55 else TEXT,
                    )
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
        ax.set_xlabel("Predicted class", color=TEXT)
        ax.set_ylabel("True class", color=TEXT)
        accuracy = 100 * np.trace(counts) / counts.sum()
        ax.set_title(f"{method}, K = 5  (accuracy {accuracy:.1f}%)", color=TEXT, fontsize=10)
    fig.suptitle("Where the errors go: % of each true class, summed over seeds", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_k5.png", dpi=150)
    plt.close(fig)


def write_summary(results: pd.DataFrame) -> None:
    summary = results.groupby(["method", "k_shot"]).accuracy.agg(["mean", "std", "count"])
    methods = [m for m in METHOD_COLORS if m in summary.index.get_level_values(0)]
    k_values = sorted(results.k_shot.unique())
    lines = [
        "| Method | " + " | ".join(f"K = {k}" for k in k_values) + " |",
        "| --- | " + " | ".join("---" for _ in k_values) + " |",
    ]
    for method in methods:
        cells = []
        for k in k_values:
            if (method, k) in summary.index:
                row = summary.loc[(method, k)]
                if row["count"] == 1:  # deterministic method, e.g. zero-shot: no spread
                    cells.append(f"{row['mean']:.1f} (no labelled images)")
                else:
                    cells.append(f"{row['mean']:.1f} ± {row['std']:.1f} (n={int(row['count'])})")
            else:
                cells.append("")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    text = "Test accuracy (%), mean ± std over n random support sets.\n\n" + "\n".join(lines) + "\n"
    text += paired_differences(results, "Fine-tuning", ["ProtoNet", "Linear probe"])
    for method, (base, _) in GAIN_PAIRS.items():
        if method in set(results.method):
            text += paired_differences(results, method, [base])
    for method, base in ROTATION_PAIRS.items():
        if method in set(results.method):
            text += paired_differences(results, method, [base])
    (RESULTS_DIR / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def paired_differences(results: pd.DataFrame, method: str, baselines: list[str]) -> str:
    """Accuracy of `method` minus each baseline on the SAME support sets (shared seeds)."""
    wide = results.pivot_table(index=["k_shot", "seed"], columns="method", values="accuracy")
    lines = [
        f"\nPaired comparison: {method} minus baseline on the same support sets "
        "(mean ± std of the per-seed difference, and how many seeds it wins).\n",
        "| Baseline | K | Difference (points) | Wins |",
        "| --- | --- | --- | --- |",
    ]
    for baseline in baselines:
        if method not in wide or baseline not in wide:
            continue
        diff = (wide[method] - wide[baseline]).dropna()
        for k, values in diff.groupby(level="k_shot"):
            lines.append(
                f"| {baseline} | {k} | {values.mean():+.1f} ± {values.std():.1f} | "
                f"{int((values > 0).sum())} / {len(values)} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(RESULTS_DIR / "results.csv")
    plot_accuracy_vs_k(results)
    plot_unlabelled_gain(results)
    plot_per_class_rotation()
    plot_v11_summary(results)
    plot_novel_classes()
    plot_confusion(pd.read_csv(RESULTS_DIR / "confusion_k5.csv"), ["ProtoNet", "Fine-tuning"])
    write_summary(results)
    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
