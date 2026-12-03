"""Load annotations and compute the facts shared by every step of the project."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src import config


def load_raw(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Return all splits in one table, one row per question-answer pair."""
    frames = []
    for split in config.SPLITS:
        with open(Path(data_dir) / f"{split}.json", encoding="utf-8") as f:
            frame = pd.DataFrame(json.load(f))
        frame.insert(0, "split", split)
        frame.insert(1, "row_id", range(len(frame)))
        frames.append(frame)
    return add_columns(pd.concat(frames, ignore_index=True))


def add_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns. `seen_image` marks rows whose image is also in train."""
    df = df.copy()
    df["question_key"] = df["question"].str.strip().str.lower()
    df["question_type"] = df["question_key"].map(question_type)
    df["n_words"] = df["question"].str.split().str.len()
    df["votes"] = [a.count(m) for a, m in zip(df["answers"], df["answer"])]
    train_images = set(df.loc[df["split"] == "train", "image_path"])
    df["seen_image"] = df["image_path"].isin(train_images)
    return df


def question_type(question: str) -> str:
    """The first two words of the question, e.g. 'what color'."""
    return " ".join(question.lower().split()[:2])


def vqa_score(prediction: str, answers: list[str]) -> float:
    """VQA accuracy of one prediction: min(1, votes / 3)."""
    return min(1.0, answers.count(prediction) / 3)


def train_answer_vocab(df: pd.DataFrame, source: str = "answer") -> list[str]:
    """Answer classes, built from the train split only.

    source="answer"  -> the main label of each question
    source="answers" -> every answer given by the 10 annotators
    """
    train = df[df["split"] == "train"]
    if source == "answer":
        values = set(train["answer"])
    elif source == "answers":
        values = {a for answers in train["answers"] for a in answers}
    else:
        raise ValueError(f"unknown source: {source}")
    return sorted(values)


def most_common(values) -> str:
    """Most common value; ties are broken alphabetically to stay deterministic."""
    counts = Counter(values)
    return min(counts, key=lambda v: (-counts[v], v))
