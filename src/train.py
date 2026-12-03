"""Train one model. The test split is only predicted once, after training, and never scored here.

Run: python -m src.train --model vit_bert [--mode question_only] [--smoke]
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
import transformers
from PIL import Image

from src import config
from src.data import train_answer_vocab, vqa_score
from src.models import MODEL_NAMES, MODES, build_model, build_optimizer
from src.text import ENCODERS


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_processed(limit: int | None = None) -> pd.DataFrame:
    frames = []
    for split in config.SPLITS:
        records = json.loads((config.PROCESSED_DIR / f"{split}.json").read_text(encoding="utf-8"))
        frames.append(pd.DataFrame(records).head(limit or len(records)).assign(split=split))
    return pd.concat(frames, ignore_index=True)


class Batches:
    """All images and encoded questions of one split, kept in memory."""

    def __init__(self, df, encoder, images, image_index, answer_to_id):
        self.df = df.reset_index(drop=True)
        self.text = encoder.encode(self.df["question"].tolist())
        self.images = images
        self.image_rows = torch.tensor([image_index[p] for p in self.df["image_path"]])
        self.labels = torch.tensor([answer_to_id[a] for a in self.df["answer"]])

    def __len__(self):
        return len(self.df)

    def __iter__(self):
        return self.iterate()

    def iterate(self, device="cpu", generator=None):
        n = len(self)
        order = torch.randperm(n, generator=generator) if generator else torch.arange(n)
        for idx in order.split(config.BATCH_SIZE):
            text = {k: v[idx].to(device) for k, v in self.text.items()}
            yield self.images[self.image_rows[idx]].to(device), text, self.labels[idx].to(device)


def load_images(paths):
    """Read the cached 224x224 images as one uint8 tensor."""
    images = torch.empty(len(paths), 3, config.IMG_SIZE, config.IMG_SIZE, dtype=torch.uint8)
    for i, rel in enumerate(paths):
        with Image.open(config.PROCESSED_DIR / rel) as im:
            images[i] = torch.from_numpy(np.array(im)).permute(2, 0, 1)
    return images, {p: i for i, p in enumerate(paths)}


def autocast(device):
    return torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda")


def train_epoch(model, batches, optimizer, scaler, device, generator) -> float:
    model.train()
    total = 0.0
    for images, text, labels in batches.iterate(device, generator):
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            loss = F.cross_entropy(model(images, text), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(labels)
    return total / len(batches)


@torch.no_grad()
def predict(model, batches, device):
    """Return probabilities for every row, in the original row order."""
    model.eval()
    out = []
    for images, text, _ in batches.iterate(device):
        with autocast(device):
            logits = model(images, text)
        out.append(logits.float().softmax(dim=1).cpu())
    return torch.cat(out)


def v_acc(probs, batches, answers) -> float:
    picked = [answers[i] for i in probs.argmax(1).tolist()]
    return 100 * float(np.mean([vqa_score(p, a) for p, a in zip(picked, batches.df["answers"])]))


def prediction_table(probs, batches, answers) -> pd.DataFrame:
    top = probs.topk(min(5, probs.size(1)), dim=1)
    table = {"row_id": batches.df["row_id"]}
    for k in range(top.indices.size(1)):
        table[f"pred{k + 1}"] = [answers[i] for i in top.indices[:, k].tolist()]
        table[f"prob{k + 1}"] = top.values[:, k].numpy().round(6)
    return pd.DataFrame(table)


def run(args) -> None:
    run_name = args.model if args.mode == "full" else f"{args.model}__{args.mode}"
    out = Path(args.out) / "smoke" if args.smoke else Path(args.out)
    results, models = out / "results", out / "models"
    run_file = results / f"run_{run_name}.json"
    if run_file.exists() and not args.force:
        print(f"{run_name}: already done, skipped (use --force to run again)")
        return
    results.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full = load_processed()
    answers = train_answer_vocab(full)
    encoder = ENCODERS[args.model].fit(full.loc[full["split"] == "train", "question"].tolist())
    df = load_processed(limit=64) if args.smoke else full
    images, image_index = load_images(sorted(df["image_path"].unique()))
    answer_to_id = {a: i for i, a in enumerate(answers)}
    data = {s: Batches(df[df["split"] == s], encoder, images, image_index, answer_to_id)
            for s in config.SPLITS}

    model = build_model(args.model, len(answers), encoder.dim, args.mode).to(device)
    optimizer = build_optimizer(args.model, model)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    generator = torch.Generator().manual_seed(config.SEED)

    best, best_epoch, best_state, history = -1.0, 0, None, []
    start = time.time()
    for epoch in range(1, (1 if args.smoke else config.MAX_EPOCHS) + 1):
        loss = train_epoch(model, data["train"], optimizer, scaler, device, generator)
        score = v_acc(predict(model, data["val"], device), data["val"], answers)
        history.append({"epoch": epoch, "train_loss": loss, "val_v_acc": score})
        print(f"{run_name} epoch {epoch}: loss {loss:.4f}, val V-Acc {score:.2f}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= config.PATIENCE:
            break
    train_seconds = time.time() - start

    # Save half precision, then reload it: reported predictions come from the saved file.
    half = {k: v.half() if v.is_floating_point() else v for k, v in best_state.items()}
    checkpoint = models / f"best_{run_name}.pt"
    torch.save({"model": args.model, "mode": args.mode, "answers": answers,
                "text_dim": encoder.dim, "encoder_state": encoder.state(), "state_dict": half},
               checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved.items()})
    for split in ("val", "test"):
        table = prediction_table(predict(model, data[split], device), data[split], answers)
        table.to_csv(results / f"predictions_{run_name}_{split}.csv", index=False)
    pd.DataFrame(history).to_csv(results / f"history_{run_name}.csv", index=False)
    run_file.write_text(json.dumps({
        "run": run_name, "seed": config.SEED, "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "best_epoch": best_epoch, "epochs_run": len(history), "best_val_v_acc": round(best, 4),
        "train_seconds": round(train_seconds, 1), "smoke": args.smoke,
        "num_classes": len(answers), "train_rows": len(data["train"]),
        "params_total": sum(p.numel() for p in model.parameters()),
        "params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "checkpoint_mb": round(checkpoint.stat().st_size / 1e6, 1),
        "batch_size": config.BATCH_SIZE, "max_epochs": config.MAX_EPOCHS,
        "patience": config.PATIENCE, "python": platform.python_version(),
        "torch": torch.__version__, "timm": timm.__version__,
        "transformers": transformers.__version__,
    }, indent=2), encoding="utf-8")
    print(f"{run_name}: best epoch {best_epoch}, val V-Acc {best:.2f}, {train_seconds:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument("--out", default=str(config.ROOT / "outputs"))
    parser.add_argument("--smoke", action="store_true", help="64 rows per split, 1 epoch")
    parser.add_argument("--force", action="store_true")
    run(parser.parse_args())
