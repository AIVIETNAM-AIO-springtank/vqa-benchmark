"""Data tests. They need the raw dataset (set VQA_DATA_DIR) and skip without it."""
import pandas as pd
import pytest

from src import config
from src.data import add_columns, load_raw, most_common, question_type, train_answer_vocab, vqa_score
from src.preprocess import drop_duplicates


def test_vqa_score():
    assert vqa_score("red", ["red"] * 7 + ["pink"] * 3) == 1.0
    assert vqa_score("pink", ["red"] * 8 + ["pink"] * 2) == pytest.approx(2 / 3)
    assert vqa_score("blue", ["red"] * 10) == 0.0


def test_question_type_and_tie_break():
    assert question_type("What color is it?") == "what color"
    assert most_common(["b", "a"]) == "a"


def test_duplicates_leave_train_first_and_test_is_kept():
    df = pd.DataFrame({
        "split": ["train", "train", "val", "test", "test"],
        "row_id": [0, 1, 0, 0, 1],
        "image_path": ["x", "y", "x", "x", "x"],
        "question": ["q"] * 5,
        "answer": ["a"] * 5,
        "answers": [["a"] * 10] * 5,
    })
    kept = drop_duplicates(add_columns(df))
    assert kept["split"].tolist() == ["train", "test", "test"]
    assert kept["image_path"].tolist() == ["y", "x", "x"]


needs_data = pytest.mark.skipif(
    not (config.DATA_DIR / "train.json").exists(), reason="dataset not found"
)


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@needs_data
def test_split_sizes(raw):
    assert raw["split"].value_counts().to_dict() == config.EXPECTED_SIZES


@needs_data
def test_every_row_is_complete(raw):
    assert (raw["answers"].str.len() == 10).all()
    assert (raw["votes"] > 0).all()
    assert (raw["question_key"] != "").all()


@needs_data
def test_known_leakage_numbers(raw):
    assert raw.loc[raw["split"] == "test", "seen_image"].sum() == 424


@needs_data
def test_cleaning_removes_cross_split_duplicates(raw):
    clean = drop_duplicates(raw)
    assert not clean.duplicated(["image_path", "question_key"]).any()
    assert (clean["split"] == "test").sum() == config.EXPECTED_SIZES["test"]


@needs_data
def test_vocab_is_train_only(raw):
    train = raw[raw["split"] == "train"]
    assert set(train_answer_vocab(raw)) == set(train["answer"])
