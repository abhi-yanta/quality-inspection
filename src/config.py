"""Configuration loader for the inspection system."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class PlantConfig:
    name: str = "MSME Unit"
    line_id: str = "LINE-01"
    operator: str = "Inspector"


@dataclass
class CameraConfig:
    source: int | str = 0
    width: int = 1280
    height: int = 720
    fps: int = 15
    backend: str = "auto"       # auto | dshow | msmf | v4l2
    warmup_frames: int = 5      # discard first N frames after open
    flip_horizontal: bool = False


@dataclass
class InspectionConfig:
    mode: str = "hybrid"
    confidence_threshold: float = 0.55
    defect_classes: list[str] = field(default_factory=list)
    pass_threshold: float = 0.80
    save_images: bool = True
    annotate: bool = True


@dataclass
class ModelConfig:
    onnx_path: str = "models/defect_detector.onnx"
    input_size: list[int] = field(default_factory=lambda: [640, 640])
    class_names: list[str] = field(default_factory=list)


@dataclass
class ClassicalConfig:
    blur_threshold: float = 100.0
    edge_density_max: float = 0.35
    color_variance_min: float = 15.0
    scratch_sensitivity: float = 0.6


@dataclass
class StorageConfig:
    db_path: str = "data/inspections.db"
    image_dir: str = "data/captures"
    retention_days: int = 90


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    cors_origins: list[str] = field(default_factory=lambda: ["*"])


@dataclass
class AlertsConfig:
    enabled: bool = True
    reject_streak_limit: int = 3


@dataclass
class AppConfig:
    plant: PlantConfig = field(default_factory=PlantConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    inspection: InspectionConfig = field(default_factory=InspectionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    classical: ClassicalConfig = field(default_factory=ClassicalConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    alerts: AlertsConfig = field(default_factory=AlertsConfig)

    def resolve_path(self, relative: str) -> Path:
        return ROOT_DIR / relative


def _merge_dict(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: Path | str | None = None) -> AppConfig:
    config_path = Path(path) if path else ROOT_DIR / "config.yaml"
    raw: dict[str, Any] = {}

    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    return AppConfig(
        plant=PlantConfig(**raw.get("plant", {})),
        camera=CameraConfig(**raw.get("camera", {})),
        inspection=InspectionConfig(**raw.get("inspection", {})),
        model=ModelConfig(**raw.get("model", {})),
        classical=ClassicalConfig(**raw.get("classical", {})),
        storage=StorageConfig(**raw.get("storage", {})),
        server=ServerConfig(**raw.get("server", {})),
        alerts=AlertsConfig(**raw.get("alerts", {})),
    )
