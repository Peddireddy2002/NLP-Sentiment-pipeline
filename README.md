# 🧠 NLP Sentiment & Intent Analysis Pipeline

> End-to-end production-grade NLP system for multi-label sentiment analysis and intent classification, with experiment tracking, model registry, REST API serving, and CI/CD.

---

## 🏗️ Architecture

```
Raw Text → Preprocessing → Feature Engineering → Model Training
    → Experiment Tracking (MLflow) → Model Registry → FastAPI Serving → Monitoring
```

## 🚀 Key Features

| Feature | Details |
|---|---|
| **Task** | Multi-class sentiment + intent classification |
| **Models** | Fine-tuned `distilbert-base-uncased`, XGBoost baseline |
| **Tracking** | MLflow experiment tracking & model registry |
| **Serving** | FastAPI REST API with Pydantic validation |
| **Testing** | Pytest unit + integration tests |
| **CI/CD** | GitHub Actions pipeline |
| **Config** | Hydra-based config management |

---

## 📂 Project Structure

```
nlp-sentiment-pipeline/
├── configs/                   # Hydra configs (model, training, serving)
│   ├── config.yaml
│   ├── model/
│   └── training/
├── data/
│   ├── raw/                   # Raw datasets (gitignored)
│   └── processed/             # Preprocessed splits
├── docs/                      # Architecture diagrams, design docs
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory Data Analysis
│   ├── 02_baseline.ipynb      # Baseline model experimentation
│   └── 03_error_analysis.ipynb
├── scripts/
│   ├── download_data.py
│   ├── train.py               # CLI training entry point
│   └── evaluate.py
├── src/
│   ├── data/
│   │   ├── dataset.py         # PyTorch Dataset classes
│   │   └── preprocessing.py   # Text cleaning & normalization
│   ├── features/
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── baseline.py        # TF-IDF + XGBoost
│   │   └── transformer.py     # DistilBERT fine-tuning
│   ├── evaluation/
│   │   └── metrics.py         # Custom metrics & reporting
│   └── api/
│       ├── main.py            # FastAPI app
│       ├── schemas.py         # Pydantic models
│       └── predictor.py       # Inference wrapper
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_api.py
├── .github/workflows/
│   └── ci.yml                 # GitHub Actions CI/CD
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── Makefile
```

---

## ⚡ Quickstart

```bash
# 1. Clone & setup
git clone https://github.com/YOUR_USERNAME/nlp-sentiment-pipeline.git
cd nlp-sentiment-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Download data
python scripts/download_data.py

# 3. Train baseline
make train-baseline

# 4. Fine-tune transformer
make train-transformer

# 5. Launch API
make serve

# 6. Run tests
make test
```

---

## 🐳 Docker

```bash
docker-compose up --build
# API available at http://localhost:8000
# MLflow UI at http://localhost:5000
```

---

## 📊 Results

| Model | Accuracy | F1 (macro) | Latency (p95) |
|---|---|---|---|
| TF-IDF + XGBoost | 81.2% | 0.793 | 12ms |
| DistilBERT (fine-tuned) | 91.7% | 0.911 | 48ms |

---

## 🔌 API Reference

### `POST /predict`

```json
// Request
{
  "text": "The product exceeded all my expectations!",
  "return_probabilities": true
}

// Response
{
  "sentiment": "positive",
  "intent": "review",
  "confidence": 0.97,
  "probabilities": {"positive": 0.97, "neutral": 0.02, "negative": 0.01},
  "latency_ms": 43
}
```

---

## 🧪 Running Experiments

```bash
# Launch MLflow UI
mlflow ui --port 5000

# Train with custom config
python scripts/train.py model=transformer training.epochs=5 training.lr=2e-5
```

---

## 🤝 Contributing

See [CONTRIBUTING.md](docs/CONTRIBUTING.md). PRs welcome.

---

## 📄 License

MIT
