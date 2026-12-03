"""Exploratory data analysis: figures and tables used in the report.

Run: python -m src.eda
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data import load_raw, most_common, train_answer_vocab, vqa_score

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, name: str) -> None:
    fig.savefig(config.FIGURE_DIR / f"{name}.png")
    plt.close(fig)


def ranked_bars(counts: pd.Series, title: str, xlabel: str, name: str) -> None:
    counts = counts.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(counts) + 1.2))
    bars = ax.barh(counts.index, counts.values, color=BLUE, height=0.7)
    ax.bar_label(bars, padding=3, color=INK, fontsize=9)
    ax.set(title=title, xlabel=xlabel)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    save(fig, name)


def column_chart(counts: pd.Series, title: str, xlabel: str, ylabel: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.bar(counts.index.astype(str), counts.values, color=BLUE, width=0.7)
    ax.bar_label(bars, padding=2, color=INK, fontsize=8)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.margins(y=0.12)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    save(fig, name)


def seen_chart(df: pd.DataFrame) -> pd.DataFrame:
    table = (
        df[df["split"] != "train"]
        .groupby("split")["seen_image"].agg(seen="sum", total="size")
        .loc[["val", "test"]]
    )
    table["unseen"] = table["total"] - table["seen"]
    fig, ax = plt.subplots(figsize=(7, 2.2))
    left = pd.Series(0, index=table.index)
    for column, color, label in (
        ("unseen", BLUE, "image not in train"), ("seen", ORANGE, "image also in train"),
    ):
        bars = ax.barh(table.index, table[column], left=left, color=color,
                       label=label, height=0.55, edgecolor="white", linewidth=2)
        ax.bar_label(bars, label_type="center", color=INK, fontsize=9)
        left = left + table[column]
    ax.set(title="Val and test questions by image overlap with train", xlabel="questions")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    ax.invert_yaxis()
    save(fig, "eda_image_overlap")
    return table


def reference_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Scores that need no training. Every rule is fitted on train only."""
    train = df[df["split"] == "train"]
    global_answer = most_common(train["answer"])
    by_type = train.groupby("question_type")["answer"].agg(most_common)
    by_question = train.groupby("question_key")["answer"].agg(most_common)
    vocabs = {s: set(train_answer_vocab(df, s)) for s in ("answer", "answers")}

    def type_rule(r):
        return by_type.get(r.question_type, global_answer)

    rules = {
        "majority answer": lambda r: vqa_score(global_answer, r.answers),
        "majority per question type": lambda r: vqa_score(type_rule(r), r.answers),
        "exact question lookup": lambda r: vqa_score(
            by_question.get(r.question_key, type_rule(r)), r.answers),
        "oracle, 70 main answers": lambda r: max(
            (vqa_score(a, r.answers) for a in set(r.answers) & vocabs["answer"]), default=0.0),
        "oracle, 4027 annotator answers": lambda r: max(
            (vqa_score(a, r.answers) for a in set(r.answers) & vocabs["answers"]), default=0.0),
    }
    rows = []
    for name, rule in rules.items():
        row = {"rule": name}
        for split in ("val", "test"):
            part = df[df["split"] == split]
            row[f"{split}_v_acc"] = round(100 * sum(map(rule, part.itertuples())) / len(part), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def tv_distance(a: np.ndarray, b: np.ndarray, n: int) -> float:
    """Total variation distance between two arrays of category codes."""
    share_a = np.bincount(a, minlength=n) / len(a)
    share_b = np.bincount(b, minlength=n) / len(b)
    return float(np.abs(share_a - share_b).sum() / 2)


def split_shift(df: pd.DataFrame, column: str, n_perm: int = 1000) -> pd.DataFrame:
    """Distance of val/test from train, next to what random splitting alone would give."""
    rng = np.random.default_rng(config.SEED)
    codes = pd.Categorical(df[column]).codes.astype(int)
    n = codes.max() + 1
    is_split = {s: (df["split"] == s).to_numpy() for s in config.SPLITS}
    rows = []
    for split in ("val", "test"):
        a, b = codes[is_split["train"]], codes[is_split[split]]
        pool = np.concatenate([a, b])
        noise = []
        for _ in range(n_perm):
            rng.shuffle(pool)
            noise.append(tv_distance(pool[:len(a)], pool[len(a):], n))
        observed = tv_distance(a, b, n)
        rows.append({
            "column": column, "split": split, "tv": round(observed, 3),
            "random_mean": round(float(np.mean(noise)), 3),
            "random_p95": round(float(np.quantile(noise, 0.95)), 3),
            "p_value": round((1 + sum(x >= observed for x in noise)) / (n_perm + 1), 4),
        })
    return pd.DataFrame(rows)


def run() -> None:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    train = df[df["split"] == "train"]

    ranked_bars(train["answer"].value_counts().head(20),
                "Top 20 of 70 main answers (train)", "questions", "eda_answers")
    ranked_bars(train["question_type"].value_counts().head(12),
                "Top 12 question types (train)", "questions", "eda_question_types")
    column_chart(train["n_words"].value_counts().sort_index(),
                 "Question length (train)", "words per question", "questions",
                 "eda_question_length")
    column_chart(df["votes"].value_counts().reindex(range(1, 11), fill_value=0),
                 "Annotators who gave the main answer (all splits)", "votes out of 10",
                 "questions", "eda_agreement")
    overlap = seen_chart(df)
    scores = reference_scores(df)
    shift = pd.concat([split_shift(df, c) for c in ("answer", "question_type")])

    overlap.to_csv(config.RESULT_DIR / "eda_image_overlap.csv")
    scores.to_csv(config.RESULT_DIR / "reference_scores.csv", index=False)
    shift.to_csv(config.RESULT_DIR / "eda_split_shift.csv", index=False)
    print(overlap, scores.to_string(index=False), shift.to_string(index=False), sep="\n\n")
    print("\ntrain answer count min/median/max:",
          *train["answer"].value_counts().agg(["min", "median", "max"]).tolist())


if __name__ == "__main__":
    run()
