"""Generate synthetic manufacturing part images for demo/testing."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np


def _draw_base_part(width: int = 640, height: int = 480) -> np.ndarray:
    img = np.full((height, width, 3), 200, dtype=np.uint8)
    cx, cy = width // 2, height // 2
    cv2.rectangle(img, (cx - 120, cy - 80), (cx + 120, cy + 80), (160, 165, 170), -1)
    cv2.circle(img, (cx - 60, cy - 30), 18, (140, 145, 150), -1)
    cv2.circle(img, (cx + 60, cy - 30), 18, (140, 145, 150), -1)
    cv2.circle(img, (cx, cy + 40), 22, (140, 145, 150), -1)
    return img


def _add_scratch(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    x1, y1 = random.randint(50, w - 100), random.randint(50, h - 100)
    x2, y2 = x1 + random.randint(60, 150), y1 + random.randint(-30, 30)
    cv2.line(img, (x1, y1), (x2, y2), (80, 80, 85), random.randint(2, 4))


def _add_dent(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    cx, cy = random.randint(100, w - 100), random.randint(80, h - 80)
    cv2.ellipse(img, (cx, cy), (random.randint(20, 40), random.randint(15, 30)), 0, 0, 360, (120, 125, 130), -1)


def _add_discoloration(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    overlay = img.copy()
    x, y = random.randint(0, w - 80), random.randint(0, h - 80)
    color = (random.randint(100, 180), random.randint(100, 180), random.randint(80, 160))
    cv2.rectangle(overlay, (x, y), (x + 80, y + 60), color, -1)
    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)


def _add_missing_part(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.circle(img, (cx + random.randint(-40, 40), cy + random.randint(-20, 40)), 22, (200, 200, 200), -1)


def generate_samples(output_dir: Path, count: int = 6) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    defect_fns = [_add_scratch, _add_dent, _add_discoloration, _add_missing_part]
    paths: list[Path] = []

    for i in range(count):
        img = _draw_base_part()
        label = "good"
        if i > 0:
            fn = random.choice(defect_fns)
            fn(img)
            label = fn.__name__.replace("_add_", "")
            if random.random() > 0.5:
                random.choice(defect_fns)(img)

        path = output_dir / f"part_{i:02d}_{label}.jpg"
        cv2.imwrite(str(path), img)
        paths.append(path)

    return paths


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "samples"
    generated = generate_samples(out, count=8)
    print(f"Generated {len(generated)} samples in {out}")
