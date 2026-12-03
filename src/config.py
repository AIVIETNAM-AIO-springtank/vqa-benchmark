"""Single source of truth for paths, seed and shared constants."""
import os
from pathlib import Path

SEED = 59

ROOT = Path(__file__).resolve().parents[1]
# Raw dataset folder: contains train.json, val.json, test.json and images/
DATA_DIR = Path(os.getenv("VQA_DATA_DIR", ROOT / "data" / "vqav2"))
# Output of src.preprocess
PROCESSED_DIR = Path(os.getenv("VQA_PROCESSED_DIR", DATA_DIR.parent / "vqav2_processed"))

FIGURE_DIR = ROOT / "outputs" / "figures"
RESULT_DIR = ROOT / "outputs" / "results"
MODEL_DIR = ROOT / "outputs" / "models"

SPLITS = ("train", "val", "test")
EXPECTED_SIZES = {"train": 5000, "val": 1000, "test": 1000}
IMG_SIZE = 224

# Training rules shared by every model
BATCH_SIZE = 32
MAX_EPOCHS = 20
PATIENCE = 5
TFIDF_DIM = 1000
WORD_MAX_LEN = 20
BERT_MAX_LEN = 32
BERT_NAME = "bert-base-uncased"
VIT_NAME = "vit_base_patch16_224"
RESNET_NAME = "resnet50"
HIDDEN_DIM = 512
