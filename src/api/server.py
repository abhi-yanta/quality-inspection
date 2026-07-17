"""FastAPI server for operator dashboard and integrations."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config import AppConfig, load_config
from src.inspection.pipeline import InspectionPipeline

logger = logging.getLogger(__name__)


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    pipeline = InspectionPipeline(cfg)
    web_dir = Path(__file__).resolve().parent.parent.parent / "web"

    app = FastAPI(
        title="Edge-AI Quality Inspection",
        description="MSME manufacturing quality inspection at the edge",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "plant": cfg.plant.name,
            "line": cfg.plant.line_id,
            "mode": cfg.inspection.mode,
            "onnx_available": pipeline.detector.onnx.available,
        }

    @app.get("/api/stats")
    def stats(hours: int = 24):
        return {
            "summary": pipeline.store.stats(hours),
            "defect_breakdown": pipeline.store.defect_breakdown(hours),
        }

    @app.get("/api/inspections")
    def inspections(limit: int = 50):
        return pipeline.store.recent(limit)

    @app.get("/api/alerts")
    def alerts():
        return pipeline.store.get_alerts()

    @app.post("/api/inspect")
    async def inspect_upload(file: UploadFile = File(...)):
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(400, "Upload must be an image file")
        data = await file.read()
        try:
            result = pipeline.inspect_bytes(data)
            return result
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/inspect/camera")
    def inspect_camera():
        result = pipeline.inspect_camera_frame()
        if result is None:
            raise HTTPException(503, "Camera unavailable or no frame captured")
        return result

    @app.get("/api/captures/{filename}")
    def get_capture(filename: str):
        path = pipeline.image_dir / filename
        if not path.exists():
            raise HTTPException(404, "Image not found")
        return FileResponse(path)

    if web_dir.exists():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app
