import io, time, hashlib, uuid
from pathlib import Path
from typing import Tuple
import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import HTTPException, UploadFile
from loguru import logger
from config import settings

def validate_image_format(filename: str) -> str:
    if not filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext not in settings.allowed_extensions_list:
        raise HTTPException(status_code=415,
            detail=f"Unsupported format '.{ext}'. Allowed: {', '.join(settings.allowed_extensions_list)}")
    return ext

def validate_image_size(data: bytes) -> None:
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(data) > settings.max_image_size_bytes:
        raise HTTPException(status_code=413,
            detail=f"Image too large: {len(data)/(1024*1024):.2f} MB. Max: {settings.max_image_size_mb} MB.")

def validate_and_open_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        return Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise HTTPException(status_code=422, detail="Could not identify image. File may be corrupt or not a valid image.")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid image data: {str(e)}")

async def read_and_validate_upload(file: UploadFile) -> Tuple[bytes, Image.Image]:
    validate_image_format(file.filename or "")
    data = await file.read()
    validate_image_size(data)
    img = validate_and_open_image(data)
    logger.debug(f"Validated: file={file.filename}, size={len(data)}B, mode={img.mode}, dims={img.size}")
    return data, img

def preprocess_image(img: Image.Image, target_size: int = 224) -> np.ndarray:
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize((target_size, target_size), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = arr.transpose(2, 0, 1)
    return np.expand_dims(arr, axis=0)

def generate_unique_filename(original: str) -> str:
    return f"{uuid.uuid4().hex}{Path(original).suffix}"

def compute_file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def format_image_info(img: Image.Image) -> dict:
    return {"mode": img.mode, "width": img.size[0], "height": img.size[1],
            "format": getattr(img, "format", None)}

class Timer:
    def __init__(self): self.elapsed_ms = 0.0; self._start = 0.0
    def __enter__(self): self._start = time.perf_counter(); return self
    def __exit__(self, *_): self.elapsed_ms = (time.perf_counter() - self._start) * 1000
