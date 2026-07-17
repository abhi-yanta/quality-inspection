# Edge-AI Quality Inspection System

An on-premise visual quality inspection system designed for **MSME (Micro, Small & Medium Enterprise) manufacturing units**. Runs entirely at the edge — no cloud dependency, low hardware cost, and operator-friendly dashboard.

## Features

- **Edge inference** — ONNX Runtime + classical CV fallback (works without GPU)
- **Hybrid detection** — combine trained ML models with rule-based heuristics
- **Operator dashboard** — drag-and-drop inspection, live metrics, defect breakdown
- **Local storage** — SQLite database, annotated image captures
- **Alerts** — consecutive reject streak notifications
- **Camera support** — USB webcam or image upload
- **CLI tools** — batch inspect, demo mode, model export

## Quick Start

### 1. Install dependencies

```bash
cd quality-inspection
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run demo (no camera or model needed)

```bash
python src/main.py demo
```

### 3. Start the dashboard

```bash
python src/main.py serve
```

Open **http://localhost:8080** in your browser.

### 4. Inspect a single image (CLI)

```bash
python src/main.py inspect path/to/part.jpg
```

## Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│ USB Camera  │────▶│ Inspection       │────▶│ SQLite DB       │
│ or Upload   │     │ Pipeline         │     │ + Captures      │
└─────────────┘     │                  │     └─────────────────┘
                    │  ┌────────────┐  │
                    │  │ ONNX Model │  │     ┌─────────────────┐
                    │  └────────────┘  │────▶│ Web Dashboard   │
                    │  ┌────────────┐  │     │ (FastAPI)       │
                    │  │ Classical  │  │     └─────────────────┘
                    │  │ CV Heur.   │  │
                    │  └────────────┘  │
                    └──────────────────┘
```

## Configuration

Edit `config.yaml` to match your production line:

| Setting | Description |
|---------|-------------|
| `inspection.mode` | `onnx`, `classical`, or `hybrid` |
| `inspection.pass_threshold` | Minimum quality score (0–1) to pass |
| `camera.source` | `0` for webcam, or image folder path |
| `model.onnx_path` | Path to your trained ONNX model |
| `classical.*` | Tune heuristics for your product surface |

## Training a Custom Model

1. **Collect images** — photograph good and defective parts (200+ per class recommended)
2. **Label defects** — use [LabelImg](https://github.com/HumanSignal/labelImg) or [Roboflow](https://roboflow.com)
3. **Train with YOLOv8**:

```bash
pip install ultralytics
yolo detect train data=your_dataset.yaml model=yolov8n.pt epochs=50 imgsz=640
```

4. **Export to ONNX** for edge deployment:

```bash
python scripts/export_model.py --weights runs/detect/train/weights/best.pt
```

5. Update `config.yaml` with your class names and set `inspection.mode: onnx`

## MSME Deployment Guide

### Minimum Hardware

| Component | Spec | Est. Cost |
|-----------|------|-----------|
| Edge PC | Intel i3 / Raspberry Pi 4 (4GB+) | ₹15,000–40,000 |
| USB Camera | 1080p industrial or webcam | ₹2,000–8,000 |
| Lighting | LED ring/diffused panel | ₹1,500–5,000 |

### Recommended Setup

1. Mount camera fixed above inspection station with consistent lighting
2. Run system on a local mini-PC or Raspberry Pi 4
3. Connect a monitor for the operator dashboard
4. Optionally integrate with PLC via the REST API (`POST /api/inspect`)

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | System status |
| POST | `/api/inspect` | Upload image for inspection |
| POST | `/api/inspect/camera` | Capture and inspect from camera |
| GET | `/api/stats` | Pass/reject metrics |
| GET | `/api/inspections` | Recent inspection history |
| GET | `/api/alerts` | Active alerts |

## Project Structure

```
quality-inspection/
├── config.yaml           # Production line settings
├── requirements.txt
├── src/
│   ├── main.py           # CLI entry point
│   ├── config.py         # Configuration loader
│   ├── camera/           # Image capture
│   ├── inference/        # ONNX + classical detection
│   ├── inspection/       # Pipeline orchestration
│   ├── db/               # SQLite storage
│   └── api/              # FastAPI server
├── web/                  # Operator dashboard
├── scripts/              # Sample generator, model export
├── models/               # Place ONNX models here
└── data/                 # DB and captured images
```

## Defect Classes (Default)

- `scratch` — surface scratches, abrasions
- `dent` — physical deformation
- `discoloration` — color/finish variation
- `missing_part` — absent component or feature
- `crack` — structural cracks

Customize in `config.yaml` under `inspection.defect_classes` and `model.class_names`.

## License

MIT — free for MSME manufacturing use.
