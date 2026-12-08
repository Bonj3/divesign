# Backend (`backend/`)

FastAPI service exposing underwater frame preprocessing, hand ROI detection, MobileNetV3-Small top-k gesture prediction, priority alert evaluation, built-in CADDY/emergency test samples, and SQLite detection history.

## Run Locally

```bash
.venv/Scripts/python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

When `checkpoints/mobilenet_v3_caddy.pt` exists on disk, the service loads it automatically at startup.

## Endpoints

- `GET /health`: Service readiness, loaded model metadata, supported classes, and stored detection count.
- `GET /config`, `PUT /config`: Read or update underwater preprocessing and priority monitor settings (including active priority classes).
- `POST /predict/frame`: Analyze an uploaded frame and return detection status, hand ROI bounding boxes, top-3 class probabilities, processing latency, and optional preprocessed/comparison frames and LAB luminance histograms.
- `POST /monitor/reset`: Clear temporal smoothing and alert cooldown state.
- `GET /samples`, `GET /samples/{sample_id}/frame`: List and serve built-in CADDY underwater frames and emergency/edge-case test frames.
- `GET /history`, `DELETE /history`, `GET /history/export`: Filter, clear, or export recorded detections as JSON or CSV.
