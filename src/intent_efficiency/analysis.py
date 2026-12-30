"""Aggregate experiment logs into the figures and tables used in the README."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from .data import load_splits  # noqa: E402
from .metrics import expected_calibration_error, reliability_curve, softmax  # noqa: E402

# Reference palette (validated categorical order, light surface).
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODEL_STYLE = {"ModernBERT-base": BLUE, "tfidf-logreg": ORANGE}
MODEL_LABEL = {"ModernBERT-base": "ModernBERT-base (fine-tuned)", "tfidf-logreg": "TF-IDF + LogReg"}


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_runs(results: Path) -> pd.DataFrame:
    rows = []
    for name in ("transformer_runs.jsonl", "baseline_runs.jsonl"):
        path = results / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            record = json.loads(line)
            rows.append(
                {
                    "model": record["model"],
                    "fraction": record["fraction"],
                    "seed": record["seed"],
                    "n_train": record["n_train"],
                    "accuracy": record["test"]["accuracy"],
                    "macro_f1": record["test"]["macro_f1"],
                    "ece_raw": record["test"]["ece"],
                    "ece_calibrated": record["test_calibrated"]["ece"],
                    "train_time_s": record["train_time_s"],
                }
            )
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    summary = (
        runs.groupby(["model", "fraction"])
        .agg(
            n_train=("n_train", "mean"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            ece_raw=("ece_raw", "mean"),
            ece_calibrated=("ece_calibrated", "mean"),
            train_time_s=("train_time_s", "mean"),
            seeds=("seed", "count"),
        )
        .reset_index()
    )
    summary["labels_per_class"] = summary["n_train"] / n_classes
    return summary.sort_values(["model", "fraction"])


def plot_label_efficiency(summary: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    style_axes(ax)
    for model, frame in summary.groupby("model"):
        color = MODEL_STYLE.get(model, INK_2)
        x = frame["labels_per_class"].to_numpy()
        y = 100 * frame["accuracy_mean"].to_numpy()
        err = 100 * frame["accuracy_std"].fillna(0).to_numpy()
        ax.fill_between(x, y - err, y + err, color=color, alpha=0.15, linewidth=0)
        ax.plot(
            x,
            y,
            color=color,
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=2,
            label=MODEL_LABEL.get(model, model),
        )
        ax.annotate(
            f"{y[-1]:.1f}%",
            (x[-1], y[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
            color=INK,
        )
    # Annotate the headline: budget at which ModernBERT matches TF-IDF trained on every label.
    target = summary[(summary["model"] == "tfidf-logreg") & (summary["fraction"] == 1.0)]["accuracy_mean"].iloc[0]
    needed = labels_to_match(summary, "ModernBERT-base", target)
    if needed is not None:
        x_min = summary["labels_per_class"].min() * 0.8
        ax.hlines(100 * target, x_min, needed, color=INK_2, linewidth=1, linestyles=":")
        ax.plot(
            [needed],
            [100 * target],
            marker="o",
            markersize=9,
            color="white",
            markeredgecolor=BLUE,
            markeredgewidth=2,
            zorder=5,
        )
        full_budget = summary["labels_per_class"].max()
        ax.annotate(
            f"ModernBERT reaches full-data TF-IDF accuracy\nwith ~{needed:.0f} labels per intent "
            f"({1 - needed / full_budget:.0%} fewer labels)",
            (needed, 100 * target),
            xytext=(summary["labels_per_class"].min() * 0.95, 97),
            textcoords="data",
            ha="left",
            va="top",
            fontsize=10,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 1, "shrinkB": 6},
        )
    ax.set_ylim(30, 100)
    ax.set_xscale("log")
    ticks = sorted(summary["labels_per_class"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.0f}" if t >= 10 else f"{t:.1f}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Labeled examples per intent (log scale)", color=INK_2, fontsize=11)
    ax.set_ylabel("Test accuracy (%)", color=INK_2, fontsize=11)
    ax.set_title(
        "Accuracy vs. labeling budget on Banking77 (77 intents)",
        loc="left",
        color=INK,
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=False, loc="lower right", fontsize=10, labelcolor=INK)
    ax.set_xlim(ticks[0] * 0.8, ticks[-1] * 1.45)
    fig.text(0.01, 0.01, "Mean of seeds; band = ±1 std. Official test set (3,080 queries).", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_reliability(logits: np.ndarray, labels: np.ndarray, temperature: float, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), dpi=200, sharey=True)
    panels = [("Raw softmax", 1.0), (f"Temperature-scaled (T = {temperature:.2f})", temperature)]
    for ax, (title, t) in zip(axes, panels):
        style_axes(ax)
        probs = softmax(logits, t)
        conf, acc, count = reliability_curve(probs, labels, n_bins=10)
        centers = np.linspace(0.05, 0.95, 10)
        mask = count > 0
        ax.bar(centers[mask], acc[mask], width=0.09, color=BLUE, edgecolor="white", linewidth=2)
        ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle="--")
        ece = expected_calibration_error(probs, labels)
        ax.set_title(f"{title}\nECE = {100 * ece:.2f}%", loc="left", color=INK, fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted confidence", color=INK_2)
    axes[0].set_ylabel("Observed accuracy", color=INK_2)
    fig.suptitle(
        "Calibration of the full-data ModernBERT model", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def confusion_tables(logits: np.ndarray, labels: np.ndarray, names: list[str], k: int = 10):
    predictions = logits.argmax(1)
    matrix = confusion_matrix(labels, predictions, labels=range(len(names)))
    np.fill_diagonal(matrix, 0)
    pairs = [
        (names[i], names[j], int(matrix[i, j]))
        for i, j in zip(*np.unravel_index(np.argsort(matrix, axis=None)[::-1], matrix.shape))
        if matrix[i, j] > 0
    ][:k]
    per_class = f1_score(labels, predictions, average=None, labels=range(len(names)))
    worst = sorted(zip(names, per_class), key=lambda item: item[1])[:k]
    return pairs, worst


def plot_confusions(pairs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    style_axes(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    labels = [f"{true}  →  {pred}" for true, pred, _ in pairs][::-1]
    counts = [count for _, _, count in pairs][::-1]
    bars = ax.barh(labels, counts, color=BLUE, height=0.6, edgecolor="white", linewidth=2)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2, str(count), va="center", fontsize=9, color=INK
        )
    ax.set_xlabel("Misclassified test queries (true → predicted)", color=INK_2)
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    fig.suptitle(
        "Most frequent confusions, full-data ModernBERT", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def labels_to_match(summary: pd.DataFrame, model: str, target_accuracy: float) -> float | None:
    """Smallest labels-per-intent budget at which ``model`` reaches ``target_accuracy``.

    Linear interpolation in log(budget) between the two measured budgets that bracket the target.
    """
    frame = summary[summary["model"] == model].sort_values("labels_per_class")
    x, y = frame["labels_per_class"].to_numpy(), frame["accuracy_mean"].to_numpy()
    for (x0, y0), (x1, y1) in zip(zip(x[:-1], y[:-1]), zip(x[1:], y[1:])):
        if y0 < target_accuracy <= y1:
            w = (target_accuracy - y0) / (y1 - y0)
            return float(np.exp(np.log(x0) + w * (np.log(x1) - np.log(x0))))
    return float(x[0]) if y[0] >= target_accuracy else None


def headline(summary: pd.DataFrame) -> dict:
    full = summary[summary["fraction"] == 1.0].set_index("model")
    baseline_full = float(full.loc["tfidf-logreg", "accuracy_mean"])
    needed = labels_to_match(summary, "ModernBERT-base", baseline_full)
    full_budget = float(full.loc["ModernBERT-base", "labels_per_class"])
    return {
        "modernbert_full_accuracy": float(full.loc["ModernBERT-base", "accuracy_mean"]),
        "tfidf_full_accuracy": baseline_full,
        "labels_per_intent_full": full_budget,
        "modernbert_labels_per_intent_to_match_tfidf_full": needed,
        "labeling_reduction_vs_tfidf": None if needed is None else 1.0 - needed / full_budget,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)

    splits = load_splits()
    y_test = splits.test["label"].to_numpy()
    runs = load_runs(args.results)
    summary = summarise(runs, len(splits.labels))
    summary.to_csv(args.results / "summary.csv", index=False)
    plot_label_efficiency(summary, args.figures / "label_efficiency.png")

    full = np.load(args.results / "logits" / f"modernbert_f1.0_s{args.seed}.npz")
    record = next(
        json.loads(line)
        for line in (args.results / "transformer_runs.jsonl").read_text().splitlines()
        if json.loads(line)["fraction"] == 1.0 and json.loads(line)["seed"] == args.seed
    )
    plot_reliability(full["test_logits"], y_test, record["temperature"], args.figures / "calibration.png")
    pairs, worst = confusion_tables(full["test_logits"], y_test, splits.labels)
    plot_confusions(pairs, args.figures / "confusions.png")
    (args.results / "error_analysis.json").write_text(
        json.dumps(
            {
                "top_confusions": [{"true": t, "predicted": p, "count": c} for t, p, c in pairs],
                "lowest_f1_intents": [{"intent": n, "f1": float(f)} for n, f in worst],
            },
            indent=2,
        )
    )
    (args.results / "headline.json").write_text(json.dumps(headline(summary), indent=2))
    print(summary.to_string(index=False))
    print(json.dumps(headline(summary), indent=2))


if __name__ == "__main__":
    main()
