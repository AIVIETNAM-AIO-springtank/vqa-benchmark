import torch

from src.inference import load_checkpoint
from src.models import build_model
from src.text import WordEncoder


def test_checkpoint_roundtrip(tmp_path):
    enc = WordEncoder.fit(["what is this", "what color is it"], min_freq=1)
    model = build_model("cnn_lstm", 3, enc.dim, pretrained=False).eval()
    torch.save({"model": "cnn_lstm", "mode": "full", "answers": ["a", "b", "c"], "text_dim": enc.dim,
                "encoder_state": enc.state(), "state_dict": model.state_dict()}, tmp_path / "m.pt")
    again, enc2, answers, name = load_checkpoint(tmp_path / "m.pt")
    images = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)
    q = ["what color is this"]
    with torch.no_grad():
        assert torch.allclose(model(images, enc.encode(q)), again(images, enc2.encode(q)))
    assert (answers, name) == (["a", "b", "c"], "cnn_lstm")
