"""ONNX model loader for edge inference."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore


class OnnxDetector:
    """Lightweight ONNX Runtime wrapper for defect detection."""

    def __init__(self, model_path: Path, class_names: list[str], input_size: tuple[int, int]):
        self.model_path = model_path
        self.class_names = class_names
        self.input_size = input_size
        self.session = None
        self.available = False

        if ort is None:
            logger.warning("onnxruntime not installed — ONNX mode disabled")
            return

        if not model_path.exists():
            logger.info("ONNX model not found at %s — place trained model here", model_path)
            return

        providers = ["CPUExecutionProvider"]
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")

        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.available = True
        logger.info("Loaded ONNX model from %s", model_path)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        import cv2

        h, w = self.input_size
        resized = cv2.resize(image, (w, h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]

    def predict(self, image: np.ndarray, confidence_threshold: float) -> list[dict]:
        if not self.available or self.session is None:
            return []

        input_tensor = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        return self._parse_yolo_output(outputs, image.shape, confidence_threshold)

    def _parse_yolo_output(
        self, outputs: list, original_shape: tuple, threshold: float
    ) -> list[dict]:
        """Parse YOLOv8-style output [1, 4+num_classes, num_boxes]."""
        if not outputs:
            return []

        preds = outputs[0]
        if preds.ndim == 3:
            preds = preds[0]

        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        orig_h, orig_w = original_shape[:2]
        in_h, in_w = self.input_size
        scale_x, scale_y = orig_w / in_w, orig_h / in_h

        detections = []
        num_classes = len(self.class_names)

        for row in preds:
            if row.shape[0] < 4 + num_classes:
                continue

            cx, cy, bw, bh = row[:4]
            class_scores = row[4 : 4 + num_classes]
            conf = float(np.max(class_scores))
            if conf < threshold:
                continue

            cls_id = int(np.argmax(class_scores))
            label = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"

            x1 = int((cx - bw / 2) * scale_x)
            y1 = int((cy - bh / 2) * scale_y)
            x2 = int((cx + bw / 2) * scale_x)
            y2 = int((cy + bh / 2) * scale_y)

            detections.append({
                "label": label,
                "confidence": conf,
                "bbox": (max(0, x1), max(0, y1), min(orig_w, x2), min(orig_h, y2)),
            })

        return detections
