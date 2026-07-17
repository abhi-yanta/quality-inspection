"""Classical computer-vision defect heuristics (no ML model required)."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import ClassicalConfig


def detect_surface_anomalies(image: np.ndarray, config: ClassicalConfig) -> list[dict]:
    """Fast edge-based heuristics suitable for MSME edge devices without GPU."""
    h, w = image.shape[:2]
    margin_x, margin_y = int(w * 0.15), int(h * 0.12)
    roi = image[margin_y : h - margin_y, margin_x : w - margin_x]
    rh, rw = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    detections: list[dict] = []

    def to_global_bbox(x: int, y: int, bw: int, bh: int) -> tuple[int, int, int, int]:
        return (margin_x + x, margin_y + y, margin_x + x + bw, margin_y + y + bh)

    # --- Scratch detection: thin high-frequency line artifacts ---
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    high_freq = cv2.absdiff(gray, blurred)
    _, scratch_mask = cv2.threshold(high_freq, 18, 255, cv2.THRESH_BINARY)
    scratch_contours, _ = cv2.findContours(scratch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in scratch_contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        area = cv2.contourArea(cnt)
        if area > 30 and aspect > 2.5 and max(bw, bh) > 25:
            conf = min(0.92, aspect * 0.08 * config.scratch_sensitivity)
            if conf >= 0.45:
                detections.append({
                    "label": "scratch",
                    "confidence": conf,
                    "bbox": to_global_bbox(x, y, bw, bh),
                    "source": "classical",
                })

    # --- Dent detection: smooth elliptical low-texture depressions ---
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = cv2.boxFilter(laplacian ** 2, -1, (15, 15))
    low_texture = (lap_var < config.blur_threshold).astype(np.uint8) * 255
    dent_contours, _ = cv2.findContours(low_texture, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in dent_contours:
        area = cv2.contourArea(cnt)
        if 400 < area < rh * rw * 0.12:
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(bh, 1)
            if 0.4 < aspect < 2.5:
                conf = min(0.88, area / (rh * rw) * 8)
                if conf >= 0.42:
                    detections.append({
                        "label": "dent",
                        "confidence": conf,
                        "bbox": to_global_bbox(x, y, bw, bh),
                        "source": "classical",
                    })

    # --- Discoloration: local hue/saturation deviation from ROI median ---
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    med_sat = float(np.median(sat))
    sat_diff = np.abs(sat - med_sat)
    _, disc_mask = cv2.threshold(sat_diff.astype(np.uint8), 25, 255, cv2.THRESH_BINARY)
    disc_contours, _ = cv2.findContours(disc_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in disc_contours:
        area = cv2.contourArea(cnt)
        if area > 600:
            x, y, bw, bh = cv2.boundingRect(cnt)
            local_var = float(np.std(sat[y : y + bh, x : x + bw]))
            if local_var > config.color_variance_min:
                conf = min(0.9, local_var / 40)
                if conf >= 0.45:
                    detections.append({
                        "label": "discoloration",
                        "confidence": conf,
                        "bbox": to_global_bbox(x, y, bw, bh),
                        "source": "classical",
                    })

    # --- Missing part: uniform bright/dark patches inconsistent with surface ---
    local_mean = cv2.blur(gray, (31, 31))
    diff = cv2.absdiff(gray, local_mean)
    _, void_mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
    void_contours, _ = cv2.findContours(void_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in void_contours:
        area = cv2.contourArea(cnt)
        if 300 < area < rh * rw * 0.08:
            x, y, bw, bh = cv2.boundingRect(cnt)
            circularity = 4 * np.pi * area / (cv2.arcLength(cnt, True) ** 2 + 1)
            if circularity > 0.5:
                conf = min(0.85, area / (rh * rw) * 12)
                if conf >= 0.4:
                    detections.append({
                        "label": "missing_part",
                        "confidence": conf,
                        "bbox": to_global_bbox(x, y, bw, bh),
                        "source": "classical",
                    })

    return _nms_detections(detections)


def _nms_detections(detections: list[dict], iou_threshold: float = 0.5) -> list[dict]:
    if len(detections) <= 1:
        return detections

    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept: list[dict] = []

    for det in sorted_dets:
        if all(_iou(det["bbox"], k["bbox"]) < iou_threshold for k in kept):
            kept.append(det)

    return kept[:10]


def _iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
