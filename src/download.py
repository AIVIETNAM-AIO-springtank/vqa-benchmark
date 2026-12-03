"""Get the VQAv2 subset from a zip and check that it is the exact data used in this project.

Run: python -m src.download --zip path/to/datasets.zip
     python -m src.download --file_id <google-drive-file-id>
"""
import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

from src import config

PREFIX = "data/vqav2/"
EXPECTED_IMAGES = 4417
EXPECTED_SHA256 = {
    "train.json": "4cdfdcd5b7f3880b0d1206596326726cd30055eb6b306f44f5dad44089391abf",
    "val.json": "8a08cc22237b0a66e7f6e39df3ac48a7e806b3c1b554fea11fae46ab2aa11d18",
    "test.json": "64125dd857909651b1586f35ffff0273dfac9f642fe8040169c8c4ee822a44ca",
}


def extract(zip_path: Path, target: Path) -> int:
    """Extract only the VQAv2 folder. Refuse any entry that would leave `target`."""
    target = target.resolve()
    count = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith(PREFIX):
                continue
            out = (target / info.filename[len(PREFIX):]).resolve()
            if not out.is_relative_to(target):
                raise ValueError(f"unsafe path in zip: {info.filename}")
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def verify(target: Path) -> None:
    for name, expected in EXPECTED_SHA256.items():
        path = target / name
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the data used in this project")
    n_images = sum(p.is_file() for p in (target / "images").iterdir())
    if n_images != EXPECTED_IMAGES:
        raise ValueError(f"expected {EXPECTED_IMAGES} images, found {n_images}")


def fetch(file_id: str, zip_path: Path) -> None:
    import gdown

    if gdown.download(id=file_id, output=str(zip_path)) is None:
        raise RuntimeError("Google Drive download failed: use --zip with a manual copy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--zip", type=Path)
    source.add_argument("--file_id")
    args = parser.parse_args()
    archive = args.zip
    if archive is None:
        archive = config.DATA_DIR.parent / "datasets.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
        fetch(args.file_id, archive)
    print("extracted files:", extract(archive, config.DATA_DIR))
    verify(config.DATA_DIR)
    print("data verified:", config.DATA_DIR)
