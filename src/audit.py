"""Data audit: find problems that would make the evaluation wrong.

Run: python -m src.audit
"""
import pandas as pd
from PIL import Image

from src import config
from src.data import load_raw, train_answer_vocab


def duplicate_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Groups of rows that share the same image and the same question."""
    g = df.groupby(["image_path", "question_key"]).agg(
        rows=("split", "size"),
        splits=("split", "nunique"),
        answers=("answer", "nunique"),
    )
    return g[g["rows"] > 1]


def check_images(df: pd.DataFrame, data_dir) -> dict:
    missing, corrupt, gray = 0, 0, 0
    widths, heights = [], []
    for rel in sorted(df["image_path"].unique()):
        path = data_dir / rel
        if not path.exists():
            missing += 1
            continue
        try:
            with Image.open(path) as im:
                im.load()
                gray += im.mode != "RGB"
                widths.append(im.width)
                heights.append(im.height)
        except OSError:
            corrupt += 1
    return {
        "images missing": missing,
        "images corrupt": corrupt,
        "images not RGB": gray,
        "image width min-max": f"{min(widths)}-{max(widths)}",
        "image height min-max": f"{min(heights)}-{max(heights)}",
    }


def run() -> pd.DataFrame:
    df = load_raw()
    dup = duplicate_groups(df)
    test = df[df["split"] == "test"]
    val = df[df["split"] == "val"]
    main_vocab = set(train_answer_vocab(df, "answer"))
    all_vocab = set(train_answer_vocab(df, "answers"))
    facts = {
        "rows train/val/test": "/".join(str((df["split"] == s).sum()) for s in config.SPLITS),
        "unique images": df["image_path"].nunique(),
        "empty questions": int((df["question_key"] == "").sum()),
        "empty answers": int((df["answer"].str.strip() == "").sum()),
        "rows without 10 annotator answers": int((df["answers"].str.len() != 10).sum()),
        "main answer not given by any annotator": int((df["votes"] == 0).sum()),
        "main answer with < 3 votes": int((df["votes"] < 3).sum()),
        "duplicate (image, question) groups": len(dup),
        "duplicate groups across splits": int((dup["splits"] > 1).sum()),
        "duplicate groups with conflicting answers": int((dup["answers"] > 1).sum()),
        "val rows whose image is in train": int(val["seen_image"].sum()),
        "test rows whose image is in train": int(test["seen_image"].sum()),
        "main answers in train (distinct)": len(main_vocab),
        "all annotator answers in train (distinct)": len(all_vocab),
        "test main answers outside train vocab": int((~test["answer"].isin(main_vocab)).sum()),
    }
    facts.update(check_images(df, config.DATA_DIR))
    return pd.DataFrame({"check": list(facts), "value": [str(v) for v in facts.values()]})


if __name__ == "__main__":
    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    report = run()
    report.to_csv(config.RESULT_DIR / "data_audit.csv", index=False)
    print(report.to_string(index=False))
