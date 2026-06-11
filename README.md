# 🔍 Image Prediction API

A **production-ready** REST API for AI-powered image classification, built with FastAPI and PyTorch.

---

## ✨ Features

| Feature | Detail |
|---|---|
| **Model** | ResNet-50 pre-trained on ImageNet-1k (1,000 classes) — swap in any PyTorch model |
| **Formats** | JPG · JPEG · PNG · WEBP |
| **Inference** | Single image & batch (up to 10) |
| **Top-K** | Configurable top-K predictions with confidence scores |
| **Auth** | Optional API-key header authentication |
| **Rate limiting** | Per-IP, per-endpoint (SlowAPI) |
| **GPU** | Automatic CUDA acceleration when available |
| **Docs** | Auto-generated Swagger UI (`/docs`) + ReDoc (`/redoc`) |
| **Docker** | Multi-stage Dockerfile + Docker Compose (CPU & GPU profiles) |
| **Tests** | 34 unit & integration tests (pytest) |

---

## 📁 Project Structure

```
image_prediction_api/
├── app.py                  # FastAPI app, routes, middleware
├── model.py                # ModelManager singleton — loads ResNet-50 or custom .pt
├── predictor.py            # Inference engine (single + batch)
├── utils.py                # Image validation, preprocessing, helpers
├── schemas.py              # Pydantic request/response models
├── auth.py                 # API-key authentication dependency
├── config.py               # Pydantic-Settings config from .env
├── requirements.txt        # All Python dependencies
├── Dockerfile              # Multi-stage production image
├── docker-compose.yml      # CPU default + GPU + Nginx profiles
├── .env.example            # Environment variable reference
├── .dockerignore
├── .gitignore
├── pyproject.toml          # pytest config
├── models/
│   ├── model.pt            # ← place your custom model here (optional)
│   └── imagenet_classes.json  # ← run scripts/download_labels.py
├── uploads/                # Persisted uploads (KEEP_UPLOADS=true)
├── logs/                   # Application logs
├── nginx/
│   └── nginx.conf          # Reverse-proxy config
├── scripts/
│   ├── download_labels.py  # Fetch ImageNet-1k class names
│   └── smoke_test.py       # End-to-end API smoke test
└── tests/
    ├── __init__.py
    ├── conftest.py          # Shared pytest fixtures (model mocked)
    └── test_api.py         # 34 unit + integration tests
```

---

## 🚀 Quick Start

### 1 — Clone & configure
```bash
git clone https://github.com/your-org/image-prediction-api.git
cd image-prediction-api
cp .env.example .env        # edit as needed
```

### 2 — Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3 — Download ImageNet labels (recommended)
```bash
python scripts/download_labels.py
```

### 4 — Run
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```
Open **http://localhost:8000/docs** for interactive Swagger UI.

---

## 🐳 Docker

```bash
# CPU (default)
docker compose up --build

# GPU (NVIDIA)
docker compose --profile gpu up --build

# With Nginx reverse proxy
docker compose --profile nginx up --build
```

---

## 🔑 Environment Variables

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | `development` or `production` |
| `MODEL_PATH` | `models/model.pt` | Path to custom PyTorch model |
| `MODEL_VERSION` | `1.0.0` | Shown in `/model-info` |
| `DEVICE` | `cpu` | `cpu` or `cuda` |
| `MAX_IMAGE_SIZE_MB` | `10` | Max upload size |
| `RATE_LIMIT_PER_MINUTE` | `60` | `/predict` rate limit per IP |
| `RATE_LIMIT_BATCH_PER_MINUTE` | `10` | `/predict/batch` rate limit |
| `API_KEY_ENABLED` | `false` | Enable API-key authentication |
| `API_KEYS` | `` | Comma-separated valid keys |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `KEEP_UPLOADS` | `false` | Persist uploaded images to disk |

---

## 📡 API Reference

### `GET /` — Health check
```json
{"status":"ok","version":"1.0.0","model_loaded":true,"uptime_seconds":142.3,"device":"cpu"}
```

### `GET /model-info` — Model metadata
```json
{"name":"ResNet50-ImageNet","version":"1.0.0","device":"cpu","num_classes":1000,
 "input_size":224,"sample_classes":["tench","goldfish",...],
 "loaded_at":1718000000.0,"load_time_ms":1850.4,"gpu_available":false,"gpu_name":null}
```

### `POST /predict` — Single image

**Request** — `multipart/form-data`

| Field | Type | Required | Notes |
|---|---|---|---|
| `file` | binary | ✅ | JPG/JPEG/PNG/WEBP |
| `top_k` | int | ❌ | 1–20, default 5 |

**Response**
```json
{
  "prediction": "golden retriever",
  "confidence": 0.9421,
  "top_predictions": [
    {"class": "golden retriever",   "confidence": 0.9421},
    {"class": "Labrador retriever", "confidence": 0.0312},
    {"class": "cocker spaniel",     "confidence": 0.0089}
  ],
  "processing_time_ms": 38.7,
  "image_info": {"mode":"RGB","width":640,"height":480,"format":"JPEG"},
  "request_id": "a3f91c"
}
```

**cURL**
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/dog.jpg" \
  -F "top_k=5"
```

### `POST /predict/batch` — Batch prediction (up to 10 images)

```bash
curl -X POST http://localhost:8000/predict/batch \
  -F "files=@cat.jpg" \
  -F "files=@dog.jpg" \
  -F "top_k=3"
```

### Error codes

| Code | Meaning |
|---|---|
| `400` | Bad request (empty file, >10 batch) |
| `401` | Missing API key |
| `403` | Invalid API key |
| `413` | File too large |
| `415` | Unsupported image format |
| `422` | Corrupt / unreadable image |
| `429` | Rate limit exceeded |
| `503` | Model not loaded |

---

## 🧪 Tests

```bash
pytest tests/ -v

# With coverage
pip install pytest-cov
pytest tests/ -v --cov=. --cov-report=html
open htmlcov/index.html
```

End-to-end smoke test against a live server:
```bash
python scripts/smoke_test.py http://localhost:8000
python scripts/smoke_test.py http://localhost:8000 /path/to/your/image.jpg
```

---

## 🔌 Bring Your Own Model

```python
import torch
# Save full model
torch.save(my_model, "models/model.pt")
```
Then update `.env`:
```
MODEL_PATH=models/model.pt
MODEL_NAME=MyCustomModel
MODEL_VERSION=2.0.0
```

---

## ☁️ Cloud Deployment

### AWS ECS
```bash
aws ecr get-login-password | docker login --username AWS --password-stdin <ACCOUNT>.dkr.ecr.<REGION>.amazonaws.com
docker build -t <ACCOUNT>.dkr.ecr.<REGION>.amazonaws.com/image-prediction-api:latest .
docker push <ACCOUNT>.dkr.ecr.<REGION>.amazonaws.com/image-prediction-api:latest
# Create ECS task definition + service behind ALB, health check path = /
```

### GCP Cloud Run
```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/image-prediction-api
gcloud run deploy image-prediction-api \
  --image gcr.io/PROJECT_ID/image-prediction-api \
  --platform managed --region us-central1 \
  --memory 4Gi --cpu 2 --concurrency 10 \
  --set-env-vars APP_ENV=production,API_KEY_ENABLED=true,API_KEYS=my-key
```

### Azure Container Apps
```bash
az acr build --registry myregistry --image image-prediction-api:latest .
az containerapp create --name image-prediction-api --resource-group myRG \
  --image myregistry.azurecr.io/image-prediction-api:latest \
  --cpu 2 --memory 4Gi \
  --env-vars APP_ENV=production API_KEY_ENABLED=true
```

---

## 🔒 Security Checklist
- [x] API-key header authentication
- [x] Per-IP rate limiting
- [x] Non-root Docker user
- [x] Image size & format validation before processing
- [x] Safe error messages in production mode
- [ ] HTTPS via Nginx + Let's Encrypt (add certs to `nginx/certs/`)
- [ ] Rotate API keys via environment variables

---

## 📜 License
MIT
