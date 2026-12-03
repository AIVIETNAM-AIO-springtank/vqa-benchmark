"""Question encoders. Each one is fitted on train only and can be saved as plain data."""
import re
from collections import Counter

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config

PAD, UNK = 0, 1


class TfidfEncoder:
    def __init__(self, vocab: dict, idf: list):
        self.vectorizer = TfidfVectorizer(vocabulary=vocab)
        self.vectorizer.idf_ = np.asarray(idf)
        self.dim = len(vocab)

    @classmethod
    def fit(cls, questions):
        v = TfidfVectorizer(max_features=config.TFIDF_DIM).fit(questions)
        return cls({w: int(i) for w, i in v.vocabulary_.items()}, v.idf_.tolist())

    def encode(self, questions) -> dict:
        dense = self.vectorizer.transform(questions).toarray()
        return {"tfidf": torch.tensor(dense, dtype=torch.float32)}

    def state(self) -> dict:
        return {"vocab": dict(self.vectorizer.vocabulary_), "idf": self.vectorizer.idf_.tolist()}


class WordEncoder:
    def __init__(self, vocab: dict):
        self.vocab = vocab
        self.dim = len(vocab) + 2

    @staticmethod
    def tokens(question: str) -> list:
        return re.findall(r"[a-z0-9']+", question.lower())

    @classmethod
    def fit(cls, questions, min_freq: int = 2):
        counts = Counter(t for q in questions for t in cls.tokens(q))
        words = sorted(w for w, c in counts.items() if c >= min_freq)
        return cls({w: i + 2 for i, w in enumerate(words)})

    def encode(self, questions) -> dict:
        ids = torch.full((len(questions), config.WORD_MAX_LEN), PAD)
        lengths = torch.ones(len(questions), dtype=torch.long)
        for row, q in enumerate(questions):
            seq = [self.vocab.get(t, UNK) for t in self.tokens(q)][:config.WORD_MAX_LEN] or [UNK]
            ids[row, :len(seq)] = torch.tensor(seq)
            lengths[row] = len(seq)
        return {"ids": ids, "lengths": lengths}

    def state(self) -> dict:
        return {"vocab": self.vocab}


class BertEncoder:
    def __init__(self, name: str = config.BERT_NAME):
        from transformers import AutoTokenizer

        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.dim = len(self.tokenizer)

    @classmethod
    def fit(cls, questions):
        return cls()

    def encode(self, questions) -> dict:
        out = self.tokenizer(list(questions), padding="max_length", truncation=True,
                             max_length=config.BERT_MAX_LEN, return_tensors="pt")
        return {"ids": out["input_ids"], "mask": out["attention_mask"]}

    def state(self) -> dict:
        return {"name": self.name}


ENCODERS = {"mlp": TfidfEncoder, "cnn_lstm": WordEncoder,
            "vit_bert": BertEncoder, "vit_bert_attn": BertEncoder}
