"""Camera discovery, preview, and setup validation for MSME inspection stations."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.camera.capture import capture_test_frame, scan_cameras
from src.config import CameraConfig, load_config


def cmd_scan(max_index: int = 5, backend: str = "auto") -> None:
    print(f"\nScanning cameras 0–{max_index} (backend={backend})...\n")
    devices = scan_cameras(max_index, backend)

    if not devices:
        print("No cameras found.")
        print("\nTips:")
        print("  • Close other apps using the camera (Teams, Zoom, browser)")
        print("  • On Windows, try backend: dshow in config.yaml")
        print("  • Try a different USB port for external cameras")
        return

    print(f"{'Index':<8}{'Resolution':<16}{'FPS':<8}{'Backend'}")
    print("-" * 44)
    for d in devices:
        print(f"{d['index']:<8}{d['resolution']:<16}{d['fps']:<8}{d['backend']}")

    print(f"\nFound {len(devices)} camera(s). Set camera.source in config.yaml to the index you want.")


def cmd_test(config_path: str | None, save: bool = True) -> None:
    config = load_config(config_path)
    frame, info = capture_test_frame(config.camera)

    if not info.get("ok"):
        print(f"\nCamera test FAILED: {info.get('error')}")
        sys.exit(1)

    print("\nCamera test PASSED")
    print(f"  Source:     {info['source']}")
    print(f"  Backend:    {info['backend']}")
    print(f"  Resolution: {info['resolution']}")
    print(f"  Latency:    {info['capture_ms']} ms")

    if save and frame is not None:
        out_dir = config.resolve_path("data/camera_test")
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        out_path = out_dir / filename
        cv2.imwrite(str(out_path), frame)
        print(f"  Saved:      {out_path}")


def cmd_preview(config_path: str | None, seconds: int = 10) -> None:
    config = load_config(config_path)
    from src.camera.capture import ImageSource

    source = ImageSource(config.camera)
    if not source.open():
        print(f"Cannot open camera source {config.camera.source}")
        sys.exit(1)

    print(f"\nLive preview for {seconds}s — press Q to quit early\n")
    window = "Camera Setup Preview [Q=quit]"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    import time
    end = time.time() + seconds
    while time.time() < end:
        frame = source.read()
        if frame is None:
            break
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.putText(
            overlay,
            f"{w}x{h} | source={config.camera.source} | backend={config.camera.backend}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow(window, overlay)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    source.release()
    cv2.destroyAllWindows()
    print("Preview closed.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Camera setup for quality inspection")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    scan_p = sub.add_parser("scan", help="Find available camera indices")
    scan_p.add_argument("--max", type=int, default=5)
    scan_p.add_argument("--backend", default="auto")

    test_p = sub.add_parser("test", help="Capture one test frame")
    test_p.add_argument("--no-save", action="store_true")

    prev_p = sub.add_parser("preview", help="Live preview window")
    prev_p.add_argument("--seconds", type=int, default=10)

    args = parser.parse_args()
    if args.cmd == "scan":
        cmd_scan(args.max, args.backend)
    elif args.cmd == "test":
        cmd_test(args.config, save=not args.no_save)
    elif args.cmd == "preview":
        cmd_preview(args.config, args.seconds)
