"""Figures and error tables built from saved predictions and scores.

Run after src.evaluate: python -m src.analysis [--split val|test]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.eda import BLUE, GRID, INK, MUTED, ORANGE
from src.evaluate import find_runs, load_scored
from src.models import MODEL_NAMES
from src.train import load_processed

REFERENCES = ("majority per question type", "exact question lookup")


def finish(fig, figure_dir: Path, name: str) -> None:
    fig.savefig(figure_dir / f"{name}.png")
    plt.close(fig)


def comparison(scores: pd.DataFrame, references: pd.DataFrame, split: str, out: Path) -> None:
    df = scores.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(df) + 1.4))
    errors = [df["v_acc"] - df["v_acc_low"], df["v_acc_high"] - df["v_acc"]]
    ax.errorbar(df["v_acc"], df.index, xerr=errors, fmt="o", color=BLUE, ms=8, lw=2)
    for i, r in df.iterrows():
        ax.annotate(f"{r['v_acc']:.1f}", (r["v_acc"], i), xytext=(0, 8),
                    textcoords="offset points", ha="center", color=INK, fontsize=9,
                    bbox={"fc": "white", "ec": "none", "pad": 0.5})
    for rule, style in zip(REFERENCES, (":", "--")):
        x = references.set_index("rule").loc[rule, f"{split}_v_acc"]
        ax.axvline(x, color=MUTED, lw=1.2, ls=style, zorder=0, label=f"no training: {rule} ({x:.1f})")
    ax.set_yticks(df.index, df["run"])
    ax.set_ylim(-0.6, len(df) - 0.3)
    ax.set_xlim(0, 100)
    ax.set_xlabel("V-Acc (%), with 95% bootstrap interval")
    ax.set_title(f"Model comparison ({split})")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.18), ncol=2)
    ax.xaxis.grid(True, color=GRID)
    finish(fig, out, f"results_{split}_comparison")


def curves(results_dir: Path, runs: list, out: Path) -> None:
    """Validation V-Acc by epoch, one panel per model with a shared scale."""
    models = [r for r in runs if r in MODEL_NAMES]
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models), 2.8), sharey=True,
                             squeeze=False)
    for ax, run in zip(axes[0], models):
        h = pd.read_csv(results_dir / f"history_{run}.csv")
        ax.plot(h["epoch"], h["val_v_acc"], color=BLUE, lw=2)
        best = h.loc[h["val_v_acc"].idxmax()]
        ax.plot(best["epoch"], best["val_v_acc"], "o", color=ORANGE, ms=8)
        ax.annotate(f"{best['val_v_acc']:.1f}", (best["epoch"], best["val_v_acc"]), xytext=(0, 7),
                    textcoords="offset points", ha="center", color=INK, fontsize=9)
        ax.set(title=run, xlabel="epoch", xlim=(0.5, config.MAX_EPOCHS + 0.5))
        ax.margins(y=0.15)
        ax.yaxis.grid(True, color=GRID)
    axes[0, 0].set_ylabel("val V-Acc (%)")
    finish(fig, out, "results_training_curves")


def seen_unseen(scores: pd.DataFrame, split: str, out: Path) -> None:
    scores = scores[scores["run"].isin(MODEL_NAMES)]
    x = np.arange(len(scores))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for shift, column, n, color, label in (
        (-0.2, "v_acc_unseen", "n_unseen", BLUE, "image not in train"),
        (0.2, "v_acc_seen", "n_seen", ORANGE, "image also in train"),
    ):
        bars = ax.bar(x + shift, scores[column], 0.38, color=color,
                      label=f"{label} (n={scores[n].iloc[0]})")
        ax.bar_label(bars, fmt="%.1f", padding=2, color=INK, fontsize=8)
    ax.set_xticks(x, scores["run"])
    ax.set(title=f"V-Acc by image overlap with train ({split})", ylabel="V-Acc (%)")
    ax.margins(y=0.15)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    finish(fig, out, f"results_{split}_seen_unseen")


def heatmap(table: pd.DataFrame, title: str, xlabel: str, ylabel: str, fmt: str, name: str,
            out: Path) -> None:
    fig, ax = plt.subplots(figsize=(0.75 * table.shape[1] + 2.2, 0.38 * table.shape[0] + 1.6))
    values = table.to_numpy(dtype=float)
    ax.imshow(values, cmap="Blues", vmin=0, aspect="auto")
    limit = 0.6 * np.nanmax(values)
    for (i, j), v in np.ndenumerate(values):
        if not np.isnan(v):
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8,
                    color="white" if v > limit else INK)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=40, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    finish(fig, out, name)


def confusion(df: pd.DataFrame, top: int = 12) -> pd.DataFrame:
    """Counts for the most frequent answers. Everything else is grouped as 'other'."""
    labels = df["answer"].value_counts().head(top).index
    part = df[df["answer"].isin(labels)]
    predicted = part["pred1"].where(part["pred1"].isin(labels), "other")
    table = pd.crosstab(part["answer"], predicted)
    return table.reindex(index=labels, columns=[*labels, "other"], fill_value=0)


def confident_errors(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Wrong answers (no annotator agrees) with the highest probability."""
    wrong = df[df["v_acc"] == 0].nlargest(n, "prob1")
    return wrong[["row_id", "question", "answer", "pred1", "prob1", "seen_image"]]


def run(results_dir: Path, figure_dir: Path, split: str) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    runs = find_runs(results_dir)
    scores = pd.read_csv(results_dir / f"scores_{split}.csv")
    references = pd.read_csv(config.RESULT_DIR / "reference_scores.csv")
    comparison(scores, references, split, figure_dir)
    curves(results_dir, runs, figure_dir)
    seen_unseen(scores, split, figure_dir)
    types = pd.read_csv(results_dir / f"question_types_{split}.csv")
    types.index = [f"{t} (n={n})" for t, n in zip(types["question_type"], types["n"])]
    heatmap(types[runs], f"V-Acc (%) by question type ({split})", "", "", ".0f",
            f"results_{split}_question_types", figure_dir)
    # The model shown in detail is chosen on validation, never on test.
    val = pd.read_csv(results_dir / "scores_val.csv").set_index("run")["v_acc"]
    best = val[[r for r in runs if r in MODEL_NAMES]].idxmax()
    df = load_scored(results_dir, best, split, load_processed())
    heatmap(confusion(df), f"Confusions of {best} ({split})", "predicted", "main answer", ".0f",
            f"results_{split}_confusion", figure_dir)
    confident_errors(df).to_csv(results_dir / f"confident_errors_{split}.csv", index=False)
    print("best model on validation:", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=config.RESULT_DIR)
    parser.add_argument("--figure_dir", type=Path, default=config.FIGURE_DIR)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    run(args.results_dir, args.figure_dir, args.split)
