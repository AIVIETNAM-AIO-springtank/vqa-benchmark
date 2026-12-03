"""Model tests with random weights: no download, no dataset."""
import pytest
import torch

from src import config
from src.models import MODEL_NAMES, build_model, build_optimizer
from src.text import TfidfEncoder, WordEncoder

QUESTIONS = ["what color is the cat", "how many dogs are there", "what is this", "what is the cat doing"]


def fake_batch(name, n=2):
    images = torch.randint(0, 256, (n, 3, 224, 224), dtype=torch.uint8)
    if name == "mlp":
        enc = TfidfEncoder.fit(QUESTIONS)
    elif name == "cnn_lstm":
        enc = WordEncoder.fit(QUESTIONS, min_freq=1)
    else:
        ids = torch.randint(5, 1000, (n, config.BERT_MAX_LEN))
        return images, {"ids": ids, "mask": torch.ones_like(ids)}, 30522
    return images, enc.encode(QUESTIONS[:n]), enc.dim


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_and_backward(name):
    images, text, dim = fake_batch(name)
    model = build_model(name, 70, dim, pretrained=False)
    build_optimizer(name, model)
    logits = model.train()(images, text)
    assert logits.shape == (2, 70)
    logits.sum().backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []


def test_attention_is_a_distribution_over_patches():
    images, text, dim = fake_batch("vit_bert_attn")
    model = build_model("vit_bert_attn", 70, dim, pretrained=False).eval()
    with torch.no_grad():
        _, alpha = model(images, text, return_attention=True)
    assert alpha.shape == (2, 196)
    assert torch.allclose(alpha.sum(1), torch.ones(2), atol=1e-4)


def test_cnn_is_frozen():
    _, _, dim = fake_batch("cnn_lstm")
    model = build_model("cnn_lstm", 70, dim, pretrained=False).train()
    assert not model.cnn.training
    assert not any(p.requires_grad for p in model.cnn.parameters())


def test_lstm_ignores_padding(monkeypatch):
    enc = WordEncoder.fit(QUESTIONS, min_freq=1)
    model = build_model("cnn_lstm", 70, enc.dim, pretrained=False).eval()
    with torch.no_grad():
        short = model.encode_question(enc.encode(QUESTIONS[:1]))
        monkeypatch.setattr(config, "WORD_MAX_LEN", 40)
        long = model.encode_question(enc.encode(QUESTIONS[:1]))
    assert torch.allclose(short, long, atol=1e-6)


@pytest.mark.parametrize("mode,changed", [("question_only", "image"), ("image_only", "question")])
def test_ablation_ignores_the_masked_branch(mode, changed):
    images, text, dim = fake_batch("cnn_lstm")
    model = build_model("cnn_lstm", 70, dim, mode=mode, pretrained=False).eval()
    with torch.no_grad():
        before = model(images, text)
        if changed == "image":
            after = model(255 - images, text)
        else:
            after = model(images, {k: v.flip(0) for k, v in text.items()})
    assert torch.allclose(before, after, atol=1e-5)


def test_text_state_roundtrip():
    tfidf = TfidfEncoder.fit(QUESTIONS)
    again = TfidfEncoder(**tfidf.state())
    assert torch.equal(tfidf.encode(QUESTIONS)["tfidf"], again.encode(QUESTIONS)["tfidf"])
    words = WordEncoder.fit(QUESTIONS, min_freq=1)
    assert torch.equal(words.encode(["new cat"])["ids"], WordEncoder(**words.state()).encode(["new cat"])["ids"])
