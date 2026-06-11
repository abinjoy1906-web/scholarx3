import json, time
from pathlib import Path
from typing import Optional, Dict, Any
import torch
import torch.nn as nn
import torchvision.models as tv_models
from loguru import logger
from config import settings

def _load_imagenet_labels() -> Dict[int, str]:
    label_file = Path("models/imagenet_classes.json")
    if label_file.exists():
        with open(label_file) as f:
            raw = json.load(f)
        return {int(k): (v[1] if isinstance(v, list) else v) for k, v in raw.items()}
    logger.warning("models/imagenet_classes.json not found — numeric indices will be used as class names.")
    return {}

class ModelManager:
    _instance: Optional["ModelManager"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized: return
        self._initialized = True
        self.model: Optional[nn.Module] = None
        self.device = torch.device(settings.device if torch.cuda.is_available() or settings.device == "cpu" else "cpu")
        self.labels: Dict[int, str] = {}
        self.num_classes = 1000
        self.input_size = settings.input_image_size
        self.model_name = settings.model_name
        self.model_version = settings.model_version
        self.loaded_at: Optional[float] = None
        self.load_time_ms = 0.0

    def load(self):
        start = time.perf_counter()
        logger.info(f"Loading model on device={self.device} ...")
        custom_path = Path(settings.model_path)
        if custom_path.exists():
            logger.info(f"Loading custom model from {custom_path}")
            self.model = self._load_custom_model(custom_path)
        else:
            logger.info("No custom model found. Using pre-trained ResNet-50 (ImageNet).")
            self.model = self._load_pretrained_resnet50()
        self.model.to(self.device)
        self.model.eval()
        self.labels = _load_imagenet_labels()
        self.loaded_at = time.time()
        self.load_time_ms = (time.perf_counter() - start) * 1000
        logger.success(f"Model ready in {self.load_time_ms:.1f} ms | {self.model_name} v{self.model_version} on {self.device}")

    def _load_pretrained_resnet50(self) -> nn.Module:
        self.model_name = "ResNet50-ImageNet"
        return tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)

    def _load_custom_model(self, path: Path) -> nn.Module:
        obj = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(obj, nn.Module):
            return obj
        logger.info("State-dict detected — grafting onto ResNet-50 backbone.")
        backbone = tv_models.resnet50(weights=None)
        backbone.load_state_dict(obj)
        return backbone

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def get_info(self) -> Dict[str, Any]:
        sample = [self.labels.get(i, str(i)) for i in range(min(10, self.num_classes))]
        return {
            "name": self.model_name, "version": self.model_version,
            "device": str(self.device), "num_classes": self.num_classes,
            "input_size": self.input_size, "sample_classes": sample,
            "loaded_at": self.loaded_at, "load_time_ms": round(self.load_time_ms, 2),
            "gpu_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }

model_manager = ModelManager()
