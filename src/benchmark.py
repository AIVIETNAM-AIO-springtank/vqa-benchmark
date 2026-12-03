"""Latency of each checkpoint, one question at a time (text encoding + forward pass).

Image decoding is not included because it is the same for every model.
Run: python -m src.benchmark --models_dir outputs/models --results_dir outputs/results
"""
import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import config
from src.inference import load_checkpoint
from src.models import MODEL_NAMES
from src.train import autocast, set_seed

QUESTION = "what color is the car in front of the house"


@torch.no_grad()
def latency_ms(model, encoder, device: str, runs: int, warmup: int = 10) -> np.ndarray:
    image = torch.randint(0, 256, (1, 3, config.IMG_SIZE, config.IMG_SIZE), dtype=torch.uint8)
    times = []
    for i in range(runs + warmup):
        start = time.perf_counter()
        text = {k: v.to(device) for k, v in encoder.encode([QUESTION]).items()}
        with autocast(device):
            model(image.to(device), text).argmax(1).cpu()  # .cpu() waits for the GPU
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    return np.array(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models_dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--results_dir", type=Path, default=config.RESULT_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    set_seed()
    hardware = torch.cuda.get_device_name() if args.device == "cuda" else platform.processor()
    rows = []
    for name in MODEL_NAMES:
        path = args.models_dir / f"best_{name}.pt"
        if not path.exists():
            print(f"{name}: no checkpoint, skipped")
            continue
        model, encoder, _, _ = load_checkpoint(path, args.device)
        ms = latency_ms(model, encoder, args.device, args.runs)
        rows.append({"model": name, "device": args.device, "hardware": hardware,
                     "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                     "checkpoint_mb": round(path.stat().st_size / 1e6, 1),
                     "median_ms": round(float(np.median(ms)), 2),
                     "p95_ms": round(float(np.percentile(ms, 95)), 2), "runs": args.runs})
    table = pd.DataFrame(rows)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.results_dir / f"benchmark_{args.device}.csv", index=False)
    print(table.to_string(index=False))
