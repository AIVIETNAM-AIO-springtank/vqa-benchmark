"""Load a trained checkpoint. Shared by the benchmark and the API."""
from pathlib import Path

import torch

from src.models import build_model
from src.text import ENCODERS


def load_checkpoint(path: Path, device: str = "cpu"):
    """Return (model in eval mode, question encoder, answer list, model name)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    name = ckpt["model"]
    encoder = ENCODERS[name](**ckpt["encoder_state"])
    model = build_model(name, len(ckpt["answers"]), ckpt["text_dim"], ckpt["mode"], pretrained=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in ckpt["state_dict"].items()})
    return model.to(device).eval(), encoder, ckpt["answers"], name
