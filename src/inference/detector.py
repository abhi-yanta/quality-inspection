"""Unified defect detection — ONNX + classical hybrid."""

from __future__ import annotations

import logging
import time

import numpy as np

from src.config import AppConfig
from src.inference.classical import detect_surface_anomalies
from src.inference.model_loader import OnnxDetector
from src.utils.metrics import Defect, InspectionResult, compute_quality_score

logger = logging.getLogger(__name__)


class DefectDetector:
    def __init__(self, config: AppConfig):
        self.config = config
        self.onnx = OnnxDetector(
            model_path=config.resolve_path(config.model.onnx_path),
            class_names=config.model.class_names,
            input_size=(config.model.input_size[1], config.model.input_size[0]),
        )

    def inspect(self, image: np.ndarray) -> InspectionResult:
        start = time.perf_counter()
        mode = self.config.inspection.mode
        raw_detections: list[dict] = []
        mode_used = mode

        if mode in ("onnx", "hybrid") and self.onnx.available:
            onnx_dets = self.onnx.predict(image, self.config.inspection.confidence_threshold)
            for d in onnx_dets:
                d["source"] = "onnx"
            raw_detections.extend(onnx_dets)

        if mode in ("classical", "hybrid") and (not raw_detections or mode == "classical"):
            classical_dets = detect_surface_anomalies(image, self.config.classical)
            raw_detections.extend(classical_dets)
            if mode == "classical":
                mode_used = "classical"
            elif classical_dets:
                mode_used = "hybrid"

        if not self.onnx.available and mode == "onnx":
            mode_used = "classical"
            raw_detections = detect_surface_anomalies(image, self.config.classical)
            logger.warning("ONNX unavailable — falling back to classical CV")

        defects = [
            Defect(
                label=d["label"],
                confidence=d["confidence"],
                bbox=d["bbox"],
                source=d.get("source", "unknown"),
            )
            for d in raw_detections
        ]

        score, passed = compute_quality_score(
            defects, self.config.inspection.pass_threshold
        )

        elapsed_ms = (time.perf_counter() - start) * 1000
        notes = ""
        if not passed and defects:
            notes = f"Rejected: {defects[0].label} detected"

        return InspectionResult(
            passed=passed,
            quality_score=score,
            defects=defects,
            processing_ms=elapsed_ms,
            mode_used=mode_used,
            notes=notes,
        )
