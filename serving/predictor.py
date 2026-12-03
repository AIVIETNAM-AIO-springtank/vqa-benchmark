"""Image checks and prediction, independent from the web framework."""
import io
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src import config
from src.inference import load_checkpoint

MAX_PIXELS = 25_000_000
FORMATS = ("JPEG", "PNG", "WEBP")


class BadImage(ValueError):
    pass


def to_tensor(data: bytes) -> torch.Tensor:
    """Decode and resize an upload exactly like src.preprocess."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=FORMATS) as im:
                if im.width * im.height > MAX_PIXELS:  # checked before decoding
                    raise BadImage("image has too many pixels")
                size = (config.IMG_SIZE, config.IMG_SIZE)
                small = im.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    except BadImage:
        raise
    except Exception as error:
        raise BadImage("file is not a readable JPEG, PNG or WEBP image") from error
    return torch.from_numpy(np.array(small)).permute(2, 0, 1).unsqueeze(0)


class Predictor:
    def __init__(self, path: Path, device: str = "cpu"):
        self.device = device
        self.model, self.encoder, self.answers, self.name = load_checkpoint(path, device)
        self.lock = threading.Lock()  # one forward pass at a time, so requests do not fight for CPU

    @torch.no_grad()
    def predict(self, data: bytes, question: str, k: int = 3):
        """Return ([(answer, probability)], latency in ms)."""
        start = time.perf_counter()
        image = to_tensor(data).to(self.device)
        with self.lock:
            text = {n: v.to(self.device) for n, v in self.encoder.encode([question]).items()}
            probs = self.model(image, text).float().softmax(dim=1)[0].cpu()
        top = probs.topk(min(k, len(self.answers)))
        answers = [(self.answers[i], p) for i, p in zip(top.indices.tolist(), top.values.tolist())]
        return answers, 1000 * (time.perf_counter() - start)
