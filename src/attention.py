"""Attention maps of `vit_bert_attn`. Images stay outside the repository.

Run: python -m src.attention --checkpoint best_vit_bert_attn.pt --out DIR [--rows 0 1 2]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src import config
from src.inference import load_checkpoint
from src.train import load_processed

GRID_SIDE = 14  # 224 / 16 patches per side

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 1, 2, 3])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model, encoder, answers, _ = load_checkpoint(args.checkpoint)
    data = load_processed()
    val = data[data["split"] == "val"].set_index("row_id")
    for row_id in args.rows:
        r = val.loc[row_id]
        pixels = np.array(Image.open(config.PROCESSED_DIR / r["image_path"]))
        image = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            logits, alpha = model(image, encoder.encode([r["question"]]), return_attention=True)
        heat = alpha.view(GRID_SIDE, GRID_SIDE).numpy()
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
        axes[0].imshow(pixels)
        axes[1].imshow(pixels)
        side = config.IMG_SIZE
        axes[1].imshow(heat, cmap="Oranges", alpha=0.6, extent=(0, side, side, 0), interpolation="bilinear")
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"{r['question']}\nanswer: {r['answer']} | predicted: {answers[logits.argmax()]}", fontsize=10)
        fig.savefig(args.out / f"attention_val_{row_id}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
