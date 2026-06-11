from typing import List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from model import model_manager
from utils import preprocess_image, Timer
from schemas import PredictionItem

class Predictor:
    def __init__(self):
        self._manager = model_manager

    def predict(self, pil_image, top_k: int = 5) -> Tuple[str, float, List[PredictionItem], float]:
        if not self._manager.is_loaded:
            raise RuntimeError("Model is not loaded.")
        with Timer() as t:
            arr = preprocess_image(pil_image, self._manager.input_size)
            probs = self._forward(arr)
            top_items = self._postprocess(probs, top_k)
        elapsed_ms = round(t.elapsed_ms, 2)
        best = top_items[0]
        logger.debug(f"Prediction: {best.class_name!r} ({best.confidence:.4f}) in {elapsed_ms:.1f}ms")
        return best.class_name, best.confidence, top_items, elapsed_ms

    def predict_batch(self, pil_images: list, top_k: int = 5) -> List[Tuple[str, float, List[PredictionItem], float]]:
        if not self._manager.is_loaded:
            raise RuntimeError("Model is not loaded.")
        with Timer() as t:
            batch = np.concatenate([preprocess_image(img, self._manager.input_size) for img in pil_images], axis=0)
            probs = self._forward(batch)
        elapsed_ms = round(t.elapsed_ms, 2)
        results = []
        for i in range(len(pil_images)):
            items = self._postprocess(probs[i:i+1], top_k)
            results.append((items[0].class_name, items[0].confidence, items, elapsed_ms))
        return results

    def _forward(self, arr: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(arr).to(self._manager.device)
        with torch.no_grad():
            return F.softmax(self._manager.model(tensor), dim=1).cpu().numpy()

    def _postprocess(self, probs: np.ndarray, top_k: int) -> List[PredictionItem]:
        p = probs[0] if probs.ndim == 2 else probs
        indices = np.argsort(p)[::-1][:min(top_k, len(p))]
        return [PredictionItem(class_name=self._manager.labels.get(int(i), str(i)).replace("_", " ").strip(),
                               confidence=float(round(float(p[i]), 6))) for i in indices]

predictor = Predictor()
