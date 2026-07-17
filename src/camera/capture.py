"""Camera and image input handling for edge devices."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.config import CameraConfig

logger = logging.getLogger(__name__)

BACKENDS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
}


def resolve_backend(name: str) -> int | None:
    if name == "auto":
        return cv2.CAP_DSHOW if sys.platform == "win32" else None
    return BACKENDS.get(name.lower())


def open_capture(source: int | str, backend: str = "auto") -> cv2.VideoCapture:
    """Open camera with platform-appropriate backend."""
    cap_backend = resolve_backend(backend)
    if cap_backend is not None and isinstance(source, int):
        return cv2.VideoCapture(source, cap_backend)
    return cv2.VideoCapture(source)


def scan_cameras(max_index: int = 5, backend: str = "auto") -> list[dict]:
    """Probe camera indices 0..max_index and return working devices."""
    found: list[dict] = []
    for index in range(max_index + 1):
        cap = open_capture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            continue

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        found.append({
            "index": index,
            "resolution": f"{w}x{h}",
            "fps": round(fps, 1) if fps else 0,
            "backend": backend,
        })

    return found


class ImageSource:
    """Unified source: webcam, video file, or image path."""

    def __init__(self, config: CameraConfig):
        self.config = config
        self._capture: cv2.VideoCapture | None = None
        self._is_file = False

    def open(self) -> bool:
        source = self.config.source
        if isinstance(source, str) and Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            self._is_file = True
            return Path(source).exists()

        self._capture = open_capture(source, self.config.backend)
        if not self._capture.isOpened():
            logger.warning("Camera source %s unavailable (backend=%s)", source, self.config.backend)
            return False

        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._capture.set(cv2.CAP_PROP_FPS, self.config.fps)

        for _ in range(self.config.warmup_frames):
            self._capture.read()

        return True

    def read(self) -> np.ndarray | None:
        if self._is_file:
            return cv2.imread(str(self.config.source))

        if self._capture is None or not self._capture.isOpened():
            return None

        ok, frame = self._capture.read()
        if not ok or frame is None:
            return None

        if self.config.flip_horizontal:
            frame = cv2.flip(frame, 1)
        return frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


def load_image(path: str | Path) -> np.ndarray | None:
    path = Path(path)
    if not path.exists():
        return None
    return cv2.imread(str(path))


def decode_uploaded(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def capture_test_frame(config: CameraConfig) -> tuple[np.ndarray | None, dict]:
    """Capture one frame and return diagnostics for setup validation."""
    source = ImageSource(config)
    t0 = time.perf_counter()

    if not source.open():
        return None, {"ok": False, "error": f"Cannot open camera source {config.source}"}

    frame = source.read()
    source.release()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if frame is None:
        return None, {"ok": False, "error": "Camera opened but no frame received"}

    h, w = frame.shape[:2]
    return frame, {
        "ok": True,
        "resolution": f"{w}x{h}",
        "capture_ms": round(elapsed_ms, 1),
        "source": config.source,
        "backend": config.backend,
    }
