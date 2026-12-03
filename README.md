# VQA benchmark: from MLP to ViT + BERT + Attention

Visual question answering: given an image and a question, choose one of 70 answers.
This project compares four models on the same VQAv2 subset, with the same split, seed,
loss, stopping rule and metric.

| Model | Image | Question | Fusion |
|---|---|---|---|
| `mlp` | flattened pixels | TF-IDF | concatenation |
| `cnn_lstm` | ResNet-50, frozen | Bi-LSTM | concatenation |
| `vit_bert` | ViT-B/16 [CLS] | BERT [CLS] | concatenation |
| `vit_bert_attn` | ViT-B/16 patches | BERT [CLS] | top-down attention |

> **Status:** code, tests and data analysis are ready. Model results will be added after training.

## Repository structure

```
src/         data, preprocessing, EDA, models, training, inference, benchmark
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

## Serve

```bash
pip install -r serving/requirements.txt
export VQA_CHECKPOINT=outputs/models/best_vit_bert.pt   # PowerShell: $env:VQA_CHECKPOINT="..."
uvicorn serving.app:app
curl -F image=@photo.jpg -F "question=what color is the car" http://127.0.0.1:8000/v1/vqa/predict
```

With Docker (the checkpoint is mounted, not copied into the image):

```bash
docker build -f serving/Dockerfile -t vqa-api .
docker run -p 8000:8000 -v "$PWD/outputs/models/best_vit_bert.pt:/models/model.pt:ro" vqa-api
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

Tests that need the dataset are skipped when it is absent.

## License

The code is under the [MIT License](LICENSE). The dataset is not part of this repository
and keeps its own terms.
