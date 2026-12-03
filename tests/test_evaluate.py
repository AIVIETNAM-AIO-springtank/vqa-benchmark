import json

import numpy as np
import pandas as pd
import pytest

from src.evaluate import bootstrap_ci, find_runs, load_scored


def test_bootstrap_contains_the_mean_and_is_repeatable():
    values = np.array([0.0, 100.0] * 50)
    groups = np.arange(100)
    low, high = bootstrap_ci(values, groups)
    assert low < 50 < high
    assert (low, high) == bootstrap_ci(values, groups)


def test_bootstrap_is_wider_when_questions_share_images():
    values = np.repeat([0.0, 100.0] * 20, 5)
    alone = bootstrap_ci(values, np.arange(200))
    shared = bootstrap_ci(values, np.repeat(np.arange(40), 5))
    assert shared[1] - shared[0] > alone[1] - alone[0]


def fake(tmp_path, row_ids):
    data = pd.DataFrame({"split": "val", "row_id": [0, 1], "answer": ["none", "2"],
                         "answers": [["none"] * 10, ["2"] * 10], "image_path": ["a", "b"]})
    table = pd.DataFrame({"row_id": row_ids})
    for k, p in enumerate(["none", "2", "red", "blue", "cat"], 1):
        table[f"pred{k}"] = p
        table[f"prob{k}"] = 0.2
    table.to_csv(tmp_path / "predictions_m_val.csv", index=False)
    return data


def test_text_answers_are_not_read_as_missing_or_numbers(tmp_path):
    scored = load_scored(tmp_path, "m", "val", fake(tmp_path, [1, 0]))
    assert scored["v_acc"].tolist() == [100, 0]
    assert scored["v_acc_top5"].tolist() == [100, 100]


def test_missing_rows_are_refused(tmp_path):
    with pytest.raises(ValueError):
        load_scored(tmp_path, "m", "val", fake(tmp_path, [0]))


def test_smoke_runs_are_refused(tmp_path):
    (tmp_path / "run_mlp.json").write_text(json.dumps({"smoke": True}))
    with pytest.raises(ValueError):
        find_runs(tmp_path)
