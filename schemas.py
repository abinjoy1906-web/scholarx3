from __future__ import annotations
from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field

class PredictionItem(BaseModel):
    class_name: str = Field(..., alias="class")
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_config = {"populate_by_name": True}

    def model_dump(self, **kwargs) -> Dict[str, Any]:
        d = super().model_dump(**kwargs)
        if "class_name" in d:
            d["class"] = d.pop("class_name")
        return d

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_predictions: List[PredictionItem]
    processing_time_ms: float
    image_info: Optional[Dict[str, Any]] = None
    request_id: Optional[str] = None

class BatchPredictionResult(BaseModel):
    filename: str
    prediction: str
    confidence: float
    top_predictions: List[PredictionItem]
    processing_time_ms: float
    error: Optional[str] = None

class BatchPredictionResponse(BaseModel):
    total: int
    successful: int
    failed: int
    results: List[BatchPredictionResult]
    total_processing_time_ms: float

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    model_loaded: bool
    uptime_seconds: float
    device: str

class ModelInfoResponse(BaseModel):
    name: str
    version: str
    device: str
    num_classes: int
    input_size: int
    sample_classes: List[str]
    loaded_at: Optional[float]
    load_time_ms: float
    gpu_available: bool
    gpu_name: Optional[str]

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    status_code: int
