"""Clean the annotations and cache RGB 224x224 images.

The test split is never modified. Run: python -m src.preprocess
"""
import json

import pandas as pd
from PIL import Image

from src import config
from src.data import add_columns, load_raw

# A row is dropped when the same (image, question) exists in a higher-priority split.
PRIORITY = {"test": 0, "val": 1, "train": 2}


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per (image, question), but always keep every test row."""
    ordered = df.assign(priority=df["split"].map(PRIORITY)).sort_values(
        ["priority", "row_id"], kind="stable"
    )
    repeated = ordered.duplicated(["image_path", "question_key"], keep="first")
    kept = ordered[~repeated | (ordered["split"] == "test")]
    return kept.drop(columns="priority").sort_index()


def cache_images(df: pd.DataFrame) -> int:
    """Convert to RGB and resize once, so that training does not repeat the work."""
    for rel in sorted(df["image_path"].unique()):
        target = (config.PROCESSED_DIR / rel).with_suffix(".png")
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(config.DATA_DIR / rel) as im:
            size = (config.IMG_SIZE, config.IMG_SIZE)
            im.convert("RGB").resize(size, Image.Resampling.BILINEAR).save(target)
    return df["image_path"].nunique()


def save_annotations(df: pd.DataFrame) -> None:
    columns = ["row_id", "image_path", "question", "answer", "answers", "question_type", "seen_image"]
    for split in config.SPLITS:
        records = df.loc[df["split"] == split, columns].to_dict("records")
        for r in records:
            r["image_path"] = r["image_path"].rsplit(".", 1)[0] + ".png"
        path = config.PROCESSED_DIR / f"{split}.json"
        path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    # `seen_image` is recomputed after cleaning because train rows may disappear.
    clean = add_columns(drop_duplicates(raw))
    summary = pd.DataFrame({
        "before": raw["split"].value_counts(),
        "after": clean["split"].value_counts(),
    }).loc[list(config.SPLITS)]
    save_annotations(clean)
    n_images = cache_images(clean)
    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.RESULT_DIR / "preprocess_summary.csv")
    print(summary)
    print(f"cached images: {n_images}")
