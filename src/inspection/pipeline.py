"""Image annotation and inspection pipeline orchestration."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.camera.capture import ImageSource, decode_uploaded, load_image
from src.config import AppConfig
from src.db.storage import InspectionStore
from src.inference.detector import DefectDetector
from src.utils.metrics import InspectionResult

logger = logging.getLogger(__name__)

DEFECT_COLORS = {
    "scratch": (0, 0, 255),
    "dent": (0, 165, 255),
    "discoloration": (0, 255, 255),
    "missing_part": (255, 0, 0),
    "crack": (255, 0, 255),
}


class InspectionPipeline:
    def __init__(self, config: AppConfig):
        self.config = config
        self.detector = DefectDetector(config)
        self.store = InspectionStore(config.resolve_path(config.storage.db_path))
        self.image_dir = config.resolve_path(config.storage.image_dir)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self._reject_streak = 0

    def inspect_image(self, image: np.ndarray, source_label: str = "upload") -> dict:
        result = self.detector.inspect(image)
        annotated_path = None

        if self.config.inspection.save_images:
            annotated = annotate_frame(image, result) if self.config.inspection.annotate else image
            filename = f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{source_label}.jpg"
            annotated_path = self.image_dir / filename
            cv2.imwrite(str(annotated_path), annotated)

        result_dict = result.to_dict()
        record_id = self.store.save(
            result_dict,
            line_id=self.config.plant.line_id,
            operator=self.config.plant.operator,
            image_path=str(annotated_path) if annotated_path else None,
        )
        result_dict["id"] = record_id
        result_dict["image_path"] = str(annotated_path) if annotated_path else None

        self._check_alerts(result)
        return result_dict

    def inspect_file(self, path: str | Path) -> dict:
        image = load_image(path)
        if image is None:
            raise FileNotFoundError(f"Cannot load image: {path}")
        return self.inspect_image(image, source_label=Path(path).stem)

    def inspect_bytes(self, data: bytes) -> dict:
        image = decode_uploaded(data)
        if image is None:
            raise ValueError("Invalid image data")
        return self.inspect_image(image, source_label="upload")

    def inspect_camera_frame(self) -> dict | None:
        source = ImageSource(self.config.camera)
        if not source.open():
            return None
        frame = source.read()
        source.release()
        if frame is None:
            return None
        return self.inspect_image(frame, source_label="camera")

    def _check_alerts(self, result: InspectionResult) -> None:
        if not self.config.alerts.enabled:
            return

        if result.passed:
            self._reject_streak = 0
            return

        self._reject_streak += 1
        limit = self.config.alerts.reject_streak_limit
        if self._reject_streak >= limit:
            msg = (
                f"{self._reject_streak} consecutive rejects on {self.config.plant.line_id}. "
                f"Latest defect: {result.primary_defect or 'unknown'}"
            )
            self.store.save_alert("reject_streak", msg)
            logger.warning("ALERT: %s", msg)


def annotate_frame(image: np.ndarray, result: InspectionResult) -> np.ndarray:
    output = image.copy()
    status_color = (0, 200, 0) if result.passed else (0, 0, 220)
    status_text = "PASS" if result.passed else "REJECT"

    cv2.rectangle(output, (10, 10), (320, 90), (30, 30, 30), -1)
    cv2.putText(output, status_text, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.4, status_color, 3)
    cv2.putText(
        output,
        f"Score: {result.quality_score:.2f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
    )

    for defect in result.defects:
        x1, y1, x2, y2 = defect.bbox
        color = DEFECT_COLORS.get(defect.label, (200, 200, 200))
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = f"{defect.label} {defect.confidence:.0%}"
        cv2.putText(output, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return output
