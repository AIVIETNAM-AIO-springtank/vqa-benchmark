"""API tests with a small untrained model: no download, no dataset."""
import io

import pytest
import torch
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from serving import app as app_module  # noqa: E402
from serving import predictor as predictor_module  # noqa: E402
from src.models import build_model  # noqa: E402
from src.text import WordEncoder  # noqa: E402

URL = "/v1/vqa/predict"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "m.pt"
    enc = WordEncoder.fit(["what color is the car"], min_freq=1)
    model = build_model("cnn_lstm", 4, enc.dim, pretrained=False)
    torch.save({"model": "cnn_lstm", "mode": "full", "answers": ["a", "b", "c", "d"],
                "text_dim": enc.dim, "encoder_state": enc.state(),
                "state_dict": model.state_dict()}, path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VQA_CHECKPOINT", str(path))
        with TestClient(app_module.app, raise_server_exceptions=False) as c:
            yield c


def picture(fmt="PNG", mode="RGB", size=(50, 40)):
    buffer = io.BytesIO()
    Image.new(mode, size).save(buffer, fmt)
    return buffer.getvalue()


def ask(client, data, question="what color is the car"):
    return client.post(URL, files={"image": ("x.png", data)}, data={"question": question})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model": "cnn_lstm", "num_answers": 4}


@pytest.mark.parametrize("data", [picture(), picture("JPEG"), picture(mode="RGBA"), picture(mode="L")])
def test_predict(client, data):
    body = ask(client, data).json()
    probs = [a["probability"] for a in body["answers"]]
    assert len(probs) == 3 and probs == sorted(probs, reverse=True)
    assert body["latency_ms"] > 0


@pytest.mark.parametrize("data,question", [
    (b"", "what"), (b"not an image", "what"), (picture()[:40], "what"),
    (picture("GIF"), "what"), (picture(), "   "), (picture(), "x" * 201),
])
def test_bad_requests(client, data, question):
    assert ask(client, data, question).status_code == 400


def test_too_many_pixels(client, monkeypatch):
    monkeypatch.setattr(predictor_module, "MAX_PIXELS", 100)
    assert ask(client, picture()).status_code == 400


def test_file_too_large(client):
    assert ask(client, b"0" * (app_module.MAX_BYTES + 1)).status_code == 413
    assert ask(client, b"0" * (app_module.MAX_BODY + 1)).status_code == 413


def test_missing_fields(client):
    assert client.post(URL, data={"question": "what"}).status_code == 422
    assert client.post(URL, files={"image": ("x.png", picture())}).status_code == 422


def test_body_without_length_is_refused(client):
    assert client.post(URL, content=iter([b"abc"])).status_code == 411


def test_no_traceback_in_errors(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(client.app.state.predictor, "predict", broken)
    reply = ask(client, picture())
    assert reply.status_code == 500 and reply.json() == {"detail": "internal error"}


def test_upload_is_processed_like_the_training_images(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd

    from src import config, preprocess

    raw, processed = tmp_path / "raw", tmp_path / "processed"
    (raw / "images").mkdir(parents=True)
    noise = np.random.default_rng(config.SEED).integers(0, 256, (90, 130, 3), dtype=np.uint8)
    Image.fromarray(noise).save(raw / "images" / "x.jpg")
    monkeypatch.setattr(config, "DATA_DIR", raw)
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    preprocess.cache_images(pd.DataFrame({"image_path": ["images/x.jpg"]}))
    cached = np.array(Image.open(processed / "images" / "x.png"))
    served = predictor_module.to_tensor((raw / "images" / "x.jpg").read_bytes())[0]
    assert np.array_equal(cached, served.permute(1, 2, 0).numpy())
