"""Score saved predictions. Validation by default; `--final` also scores the test set.

Run: python -m src.evaluate [--results_dir DIR] [--final]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.metrics import row_scores
from src.models import MODEL_NAMES
from src.train import load_processed

METRICS = ("v_acc", "v_acc_top5", "anls")
PAIRS = (("cnn_lstm", "mlp"), ("vit_bert", "cnn_lstm"), ("vit_bert_attn", "vit_bert"))
N_BOOT = 10_000


def load_scored(results_dir: Path, run: str, split: str, data: pd.DataFrame) -> pd.DataFrame:
    """Join predictions with the annotations and add one score column per metric."""
    path = results_dir / f"predictions_{run}_{split}.csv"
    preds = [f"pred{k}" for k in range(1, 6)]
    # Answers such as "none" or "1" must stay text.
    table = pd.read_csv(path, dtype={p: str for p in preds}, keep_default_na=False)
    part = data[data["split"] == split]
    if table["row_id"].duplicated().any() or set(table["row_id"]) != set(part["row_id"]):
        raise ValueError(f"{path.name}: rows do not match the {split} split")
    merged = part.merge(table, on="row_id", validate="one_to_one")
    scores = [row_scores([getattr(r, p) for p in preds], r.answer, r.answers)
              for r in merged.itertuples()]
    return pd.concat([merged, 100 * pd.DataFrame(scores)], axis=1)


def bootstrap_ci(values: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """95% interval of the mean. Images are resampled, so questions on one image stay together."""
    rng = np.random.default_rng(config.SEED)
    _, codes = np.unique(groups, return_inverse=True)
    sums = np.bincount(codes, weights=values)
    counts = np.bincount(codes)
    means = []
    for _ in range(N_BOOT // 500):
        idx = rng.integers(0, len(sums), size=(500, len(sums)))
        means.append(sums[idx].sum(1) / counts[idx].sum(1))
    low, high = np.quantile(np.concatenate(means), [0.025, 0.975])
    return float(low), float(high)


def score_table(scored: dict) -> pd.DataFrame:
    rows = []
    for run, df in scored.items():
        low, high = bootstrap_ci(df["v_acc"].to_numpy(), df["image_path"].to_numpy())
        seen = df["seen_image"].astype(bool)
        rows.append({
            "run": run, "n": len(df), **{m: df[m].mean() for m in METRICS},
            "v_acc_low": low, "v_acc_high": high,
            "v_acc_seen": df.loc[seen, "v_acc"].mean(), "n_seen": int(seen.sum()),
            "v_acc_unseen": df.loc[~seen, "v_acc"].mean(), "n_unseen": int((~seen).sum()),
            "distinct_answers": df["pred1"].nunique(),
        })
    return pd.DataFrame(rows).round(2)


def paired_table(scored: dict) -> pd.DataFrame:
    """Difference between two models on the same questions."""
    rows = []
    for a, b in PAIRS:
        if a not in scored or b not in scored:
            continue
        diff = (scored[a]["v_acc"] - scored[b]["v_acc"]).to_numpy()
        low, high = bootstrap_ci(diff, scored[a]["image_path"].to_numpy())
        rows.append({"comparison": f"{a} - {b}", "difference": diff.mean(), "low": low,
                     "high": high, "interval_excludes_zero": bool(low > 0 or high < 0)})
    return pd.DataFrame(rows).round(2)


def type_table(scored: dict, top: int = 10) -> pd.DataFrame:
    any_run = next(iter(scored.values()))
    counts = any_run["question_type"].value_counts().head(top)
    out = pd.DataFrame({"n": counts})
    for run, df in scored.items():
        out[run] = df.groupby("question_type")["v_acc"].mean().reindex(counts.index).round(2)
    return out.rename_axis("question_type").reset_index()


def overview(results_dir: Path, tables: dict) -> pd.DataFrame:
    """One row per model: cost and accuracy side by side."""
    rows = []
    for run in tables["val"]["run"]:
        info = json.loads((results_dir / f"run_{run}.json").read_text(encoding="utf-8"))
        row = {"run": run, "params_millions": round(info["params_total"] / 1e6, 2),
               "trainable_millions": round(info["params_trainable"] / 1e6, 2),
               "checkpoint_mb": info["checkpoint_mb"], "best_epoch": info["best_epoch"],
               "train_minutes": round(info["train_seconds"] / 60, 1)}
        for split, table in tables.items():
            r = table.set_index("run").loc[run]
            row |= {f"{split}_v_acc": r["v_acc"], f"{split}_low": r["v_acc_low"],
                    f"{split}_high": r["v_acc_high"]}
        rows.append(row)
    out = pd.DataFrame(rows)
    for device in ("cpu", "cuda"):
        path = results_dir / f"benchmark_{device}.csv"
        if path.exists():
            ms = pd.read_csv(path).set_index("model")["median_ms"]
            out[f"{device}_median_ms"] = out["run"].map(ms)
    return out


def find_runs(results_dir: Path) -> list[str]:
    """Full models in ladder order, then ablations. Smoke runs are refused."""
    found = {p.stem.removeprefix("run_"): p for p in results_dir.glob("run_*.json")}
    for name, path in found.items():
        if json.loads(path.read_text(encoding="utf-8"))["smoke"]:
            raise ValueError(f"{name} is a smoke run")
    return [m for m in MODEL_NAMES if m in found] + sorted(set(found) - set(MODEL_NAMES))


def evaluate(results_dir: Path, splits) -> dict:
    data = load_processed()
    runs = find_runs(results_dir)
    if not runs:
        raise FileNotFoundError(f"no run_*.json in {results_dir}")
    tables = {}
    for split in splits:
        scored = {r: load_scored(results_dir, r, split, data) for r in runs}
        tables[split] = score_table(scored)
        tables[split].to_csv(results_dir / f"scores_{split}.csv", index=False)
        paired_table(scored).to_csv(results_dir / f"paired_{split}.csv", index=False)
        type_table(scored).to_csv(results_dir / f"question_types_{split}.csv", index=False)
    overview(results_dir, tables).to_csv(results_dir / "overview.csv", index=False)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=config.RESULT_DIR)
    parser.add_argument("--final", action="store_true", help="also score the test set")
    args = parser.parse_args()
    for name, table in evaluate(args.results_dir, ("val", "test") if args.final else ("val",)).items():
        print(f"\n{name}\n{table.to_string(index=False)}")
