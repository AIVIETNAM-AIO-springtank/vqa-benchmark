import zipfile

import pytest

from src.download import extract


def make_zip(path, names):
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(n, "x")
    return path


def test_extract_only_vqav2(tmp_path):
    z = make_zip(tmp_path / "a.zip", ["data/vqav2/train.json", "data/viinfographic/train.json"])
    assert extract(z, tmp_path / "out") == 1
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["train.json"]


def test_extract_refuses_path_traversal(tmp_path):
    z = make_zip(tmp_path / "a.zip", ["data/vqav2/../../../evil.txt"])
    with pytest.raises(ValueError):
        extract(z, tmp_path / "out")
    assert not (tmp_path.parent / "evil.txt").exists()
