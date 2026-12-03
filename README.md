# VQA benchmark: from MLP to ViT + BERT + Attention

[![tests](https://github.com/AIVIETNAM-AIO-springtank/vqa-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/AIVIETNAM-AIO-springtank/vqa-benchmark/actions/workflows/tests.yml)

Visual question answering: given an image and a question, choose one of 70 answers.
This project compares four models on the same VQAv2 subset, with the same split, seed,
loss, stopping rule and metric.

| Model | Image | Question | Fusion |
|---|---|---|---|
| `mlp` | flattened pixels | TF-IDF | concatenation |
| `cnn_lstm` | ResNet-50, frozen | Bi-LSTM | concatenation |
| `vit_bert` | ViT-B/16 [CLS] | BERT [CLS] | concatenation |
| `vit_bert_attn` | ViT-B/16 patches | BERT [CLS] | top-down attention |

## Results

Test set, 1,000 questions, scored once after all training choices were fixed. V-Acc is the
VQA accuracy `min(1, annotators who gave the answer / 3)`, in percent, with a 95% bootstrap
interval (images resampled).

| Model | Test V-Acc | Top-5 | ANLS | Val V-Acc | Params (trainable) | Checkpoint | CPU / GPU latency |
|---|---|---|---|---|---|---|---|
| `mlp` | 7.60 (5.81-9.56) | 22.63 | 7.84 | 9.80 | 77.7M (77.7M) | 155 MB | 15 / 3 ms |
| `cnn_lstm` | 58.67 (55.60-61.69) | 84.73 | 57.64 | 57.93 | 27.6M (4.1M) | 55 MB | 49 / 14 ms |
| `vit_bert` | 61.67 (58.73-64.70) | 86.87 | 60.38 | 60.60 | 196.0M (196.0M) | 392 MB | 155 / 21 ms |
| `vit_bert_attn` | **63.17** (60.27-66.14) | 85.93 | 61.34 | **61.20** | 197.9M (197.9M) | 396 MB | 153 / 22 ms |
| `vit_bert`, question only | 39.50 (36.51-42.45) | 79.63 | 40.29 | 40.37 | 196.0M (196.0M) | - | - |

Latency is the median of one question (text encoding and forward pass, image decoding excluded)
on an Intel desktop CPU and on a Tesla T4. Checkpoints are half precision.

![Model comparison](outputs/figures/results_test_comparison.png)

Differences on the same test questions (paired bootstrap):

| Comparison | Difference | 95% interval | Reading |
|---|---|---|---|
| `cnn_lstm` - `mlp` | +51.07 | 47.76 to 54.34 | clear improvement |
| `vit_bert` - `cnn_lstm` | +3.00 | 0.10 to 5.98 | weak evidence; on val the interval is -0.17 to 5.51 |
| `vit_bert_attn` - `vit_bert` | +1.50 | -1.19 to 4.18 | not distinguishable from zero |

What the numbers say:

- **Better encoders matter most.** Most of the gain comes from replacing flattened pixels and
  TF-IDF. ViT + BERT adds about 3 points for 7 times the parameters.
- **The attention model is best on validation, and is the one to deploy, but its advantage over
  `vit_bert` is within the noise.**
- **The image is used, but the question alone goes far.** Without the image, ViT + BERT drops from
  61.67 to 39.50, still above the 25.83 of copying the most common train answer to the same question.
- **The MLP fails.** It is below "most common answer per question type" (15.40) and reaches 14.34 on
  images seen in train against 2.66 on new images, which suggests that it memorizes images.
- **Counting and color stay hard.** The best model on each reaches 33% on "how many" and 42% on
  "what color".

| Question types | Images seen in train or not |
|---|---|
| ![Question types](outputs/figures/results_test_question_types.png) | ![Seen and unseen images](outputs/figures/results_test_seen_unseen.png) |

![Training curves](outputs/figures/results_training_curves.png)

More tables are in [`outputs/results`](outputs/results).

## Data

A VQAv2 subset: 5,000 / 1,000 / 1,000 questions (train / val / test) on 4,417 COCO images, 70 main
answers, 10 annotator answers per question. The original split is kept.

- **Cleaning:** 4 train rows that repeat an (image, question) pair are dropped (4,996 remain).
  Val and test are untouched.
- **Image overlap:** 423 test and 468 val questions use an image that is also in the cleaned train
  set (424 and 469 before cleaning). Scores are reported separately for seen and unseen images.
- **Shifted test set:** the answer distribution of test differs from train more than random splitting
  explains (total variation 0.239, random 95th percentile 0.131); val does not (0.106, 0.133).
- **Ceiling:** the best possible test V-Acc with 70 answers is 98.20.

| No training | Val | Test |
|---|---|---|
| most common answer | 2.40 | 1.27 |
| most common answer per question type | 17.97 | 15.40 |
| most common answer to the exact question, else per type | 26.13 | 25.83 |

## Method

- **Same rules for all models:** split, seed 59, RGB 224x224, batch 32, cross-entropy on the main answer, at
  most 20 epochs, early stopping after 5 epochs without a better val V-Acc.
- **Nothing is fitted outside train:** answers, TF-IDF and vocabulary come from train only.
- **Selection on validation:** the test set was scored once, at the end (`src.evaluate --final`).
- **Image normalization is inside each model**, with the statistics of its own encoder, so training
  and the API cannot diverge.
- **Optimizers:** `mlp` Adam 3e-5; `cnn_lstm` Adam 1e-3; ViT + BERT models AdamW, 2e-5 for the encoders and
  1e-3 for the new layers, weight decay 0.01.

## Limitations

- **One seed per model.** The bootstrap measures the sampling of questions and images, not the
  variation between training runs.
- **Hyperparameters were not tuned.** In particular, the MLP learning rate is small.
- **Scores are not comparable with other VQAv2 results:** small subset, 70 answers, shifted test set.
- **The deployed model only knows 70 answers** and is confident even when it is wrong
  (see `outputs/results/confident_errors_test.csv`).
- **Attention maps are not explanations.** In a few counting examples the highlighted regions
  did not match the counted objects.

## Repository structure

```
src/         data, preprocessing, EDA, models, training, evaluation, inference, benchmark
serving/     FastAPI service and Dockerfile
demo/        Streamlit client
notebooks/   Colab notebook for GPU training
tests/       unit and API tests
outputs/     figures and result tables (no weights)
```

## Setup

Python 3.11 or newer. Install `torch` and `torchvision` for your machine first
([instructions](https://pytorch.org/get-started/locally/)), then:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dataset is not included. With the course archive (`data/vqav2/` inside the zip):

```bash
python -m src.download --zip path/to/datasets.zip   # extracts to data/vqav2 and checks hashes
python -m src.audit
python -m src.preprocess
python -m src.eda
```

Set `VQA_DATA_DIR` to keep the data elsewhere.

## Train

On Google Colab (T4 GPU): open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb).
On a local machine:

```bash
python -m src.train --model cnn_lstm --smoke   # 64 rows, 1 epoch
python -m src.train --model cnn_lstm
```

## Evaluate

```bash
python -m src.evaluate            # validation only
python -m src.evaluate --final    # validation and test
python -m src.analysis --split test
python -m src.benchmark           # needs the checkpoints in outputs/models
```

The predictions behind the tables are committed, so `src.evaluate` reproduces them without training
(the dataset is still required).

## Serve

Checkpoints are not in the repository: train first, or copy them to `outputs/models`.

```bash
pip install -r serving/requirements.txt
export VQA_CHECKPOINT=outputs/models/best_vit_bert_attn.pt   # PowerShell: $env:VQA_CHECKPOINT="..."
uvicorn serving.app:app
curl -F image=@photo.jpg -F "question=what color is the car" http://127.0.0.1:8000/v1/vqa/predict
```

With Docker (the checkpoint is mounted, not copied into the image):

```bash
docker build -f serving/Dockerfile -t vqa-api .
docker run -p 8000:8000 -v "$PWD/outputs/models/best_vit_bert_attn.pt:/models/model.pt:ro" vqa-api
```

Demo page, with the API running:

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

## Tests

```bash
pip install -r serving/requirements.txt httpx
pytest -q
```

Tests that need the dataset are skipped when it is absent. GitHub Actions runs the others on every push.

## License

The code is under the [MIT License](LICENSE). The dataset is not part of this repository
and keeps its own terms.
