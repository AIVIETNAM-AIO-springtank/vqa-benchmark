import pytest

from src.metrics import anls, levenshtein, row_scores


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3


def test_anls():
    assert anls("red", "red") == 1.0
    assert anls("ha noi", "hà noi") == pytest.approx(5 / 6)
    assert anls("cat", "dog") == 0.0


def test_row_scores():
    s = row_scores(["blue", "red"], "red", ["red"] * 10)
    assert s == {"v_acc": 0.0, "v_acc_top5": 1.0, "anls": 0.0}
