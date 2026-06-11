"""
Image Prediction API — main FastAPI application.

Endpoints:
  GET  /               Health check
  GET  /model-info     Model metadata
  POST /predict        Single-image prediction
  POST /predict/batch  Batch prediction (up to 10 images)
"""

import sys, time, uuid, asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from loguru import logger

from config import settings
from model import model_manager
from predictor import predictor
from utils import read_and_validate_upload, ensure_dir, format_image_info, generate_unique_filename, Timer
from schemas import (PredictionResponse, BatchPredictionResponse, BatchPredictionResult,
                     HealthResponse, ModelInfoResponse, ErrorResponse)
from auth import verify_api_key

# ── Logging ───────────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level=settings.log_level,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level:<8}</level> | "
           "<cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>", colorize=True)
if settings.log_file:
    Path(settings.log_file).parent.mkdir(parents=True, exist_ok=True)
    logger.add(settings.log_file, level=settings.log_level, rotation="10 MB",
               retention="30 days", compression="zip")

_start_time = time.time()

# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    ensure_dir(settings.upload_dir)
    ensure_dir("models")
    ensure_dir("logs")
    try:
        model_manager.load()
    except Exception as exc:
        logger.critical(f"Model failed to load: {exc}")
    yield
    logger.info("Shutting down.")

# ── App ───────────────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "## Image Prediction API\n\n"
        "Production-ready REST API for AI-powered image classification using ResNet-50 (ImageNet-1k).\n\n"
        "### Key Features\n"
        "- Single & batch image prediction\n"
        "- Top-K confidence scores\n"
        "- Supports JPG, JPEG, PNG, WEBP\n"
        "- Optional API-key authentication\n"
        "- Per-IP rate limiting\n"
        "- GPU acceleration when available\n"
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(CORSMiddleware,
    allow_origins=["*"] if not settings.is_production else [],
    allow_methods=["GET", "POST"], allow_headers=["*"])

# ── Middleware ────────────────────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    rid = str(uuid.uuid4())[:8]
    request.state.request_id = rid
    start = time.perf_counter()
    response = await call_next(request)
    logger.info(f"[{rid}] {request.method} {request.url.path} → {response.status_code} "
                f"({(time.perf_counter()-start)*1000:.1f}ms)")
    response.headers["X-Request-ID"] = rid
    return response

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content=ErrorResponse(
        error="Internal Server Error",
        detail=str(exc) if settings.debug else "An unexpected error occurred.",
        status_code=500).model_dump())

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", response_model=HealthResponse, tags=["System"], summary="Health Check")
@limiter.limit("120/minute")
async def health_check(request: Request):
    """Returns API status, model readiness, and uptime."""
    return HealthResponse(
        status="ok" if model_manager.is_loaded else "degraded",
        version=settings.app_version,
        model_loaded=model_manager.is_loaded,
        uptime_seconds=round(time.time() - _start_time, 1),
        device=str(model_manager.device),
    )

@app.get("/model-info", response_model=ModelInfoResponse, tags=["System"], summary="Model Information")
@limiter.limit("60/minute")
async def model_info(request: Request, _key: str = Depends(verify_api_key)):
    """Returns name, version, device, class count, and sample class labels."""
    if not model_manager.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return ModelInfoResponse(**model_manager.get_info())

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"],
    summary="Single Image Prediction",
    responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
               415: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
               503: {"model": ErrorResponse}})
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Image file — JPG, JPEG, PNG, or WEBP"),
    top_k: int = 5,
    _key: str = Depends(verify_api_key),
):
    """
    Upload a single image and receive:
    - Predicted class label
    - Confidence score
    - Top-K predictions
    - Processing time in milliseconds
    """
    if not model_manager.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Try again later.")
    top_k = max(1, min(top_k, 20))
    rid = getattr(request.state, "request_id", None)
    raw_bytes, pil_img = await read_and_validate_upload(file)
    img_info = format_image_info(pil_img)
    if settings.keep_uploads:
        (Path(settings.upload_dir) / generate_unique_filename(file.filename or "upload.jpg")).write_bytes(raw_bytes)
    loop = asyncio.get_event_loop()
    pred_class, confidence, top_preds, elapsed_ms = await loop.run_in_executor(
        None, predictor.predict, pil_img, top_k)
    return PredictionResponse(prediction=pred_class, confidence=confidence,
        top_predictions=top_preds, processing_time_ms=elapsed_ms,
        image_info=img_info, request_id=rid)

@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"],
    summary="Batch Image Prediction")
@limiter.limit(f"{settings.rate_limit_batch_per_minute}/minute")
async def predict_batch(
    request: Request,
    files: List[UploadFile] = File(..., description="Up to 10 image files"),
    top_k: int = 5,
    _key: str = Depends(verify_api_key),
):
    """
    Upload up to 10 images in a single request.
    Images that fail validation are returned with an `error` field;
    successful images include full prediction results.
    """
    if not model_manager.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images per batch.")
    top_k = max(1, min(top_k, 20))
    results: List[BatchPredictionResult] = []
    valid_images, valid_names = [], []
    with Timer() as total_timer:
        for f in files:
            fname = f.filename or "unknown"
            try:
                _, pil_img = await read_and_validate_upload(f)
                valid_images.append(pil_img)
                valid_names.append(fname)
            except HTTPException as exc:
                results.append(BatchPredictionResult(filename=fname, prediction="",
                    confidence=0.0, top_predictions=[], processing_time_ms=0.0, error=exc.detail))
        if valid_images:
            loop = asyncio.get_event_loop()
            batch_results = await loop.run_in_executor(None, predictor.predict_batch, valid_images, top_k)
            for name, (pred_class, conf, top_preds, elapsed) in zip(valid_names, batch_results):
                results.append(BatchPredictionResult(filename=name, prediction=pred_class,
                    confidence=conf, top_predictions=top_preds, processing_time_ms=elapsed))
    successful = sum(1 for r in results if r.error is None)
    return BatchPredictionResponse(total=len(files), successful=successful,
        failed=len(results) - successful, results=results,
        total_processing_time_ms=round(total_timer.elapsed_ms, 2))
