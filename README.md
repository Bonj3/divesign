# DiveSign

Underwater diver hand-gesture recognition, priority alerting, and detection history dashboard (GEMASTIK project, Kelompok 4 - Informatics, Universitas Syiah Kuala).

## Architecture Overview

DiveSign is organized into four modular layers:

- `ml/`: Dataset loading (`dataset.py`), underwater image preprocessing and luminance analytics (`preprocess.py`), OpenCV hand ROI detection (`hand_detector.py`), PyTorch `MobileNetV3-Small` top-k gesture classification (`classifier.py`), priority monitoring rules (`monitor.py`), baseline training (`train.py`), and evaluation benchmarks (`evaluate.py`).
- `backend/`: FastAPI service connecting frame ingestion, CV inference, priority monitoring rules (confidence thresholds, consecutive-frame smoothing, and repeat-alert cooldowns), built-in sample sequences, and SQLite detection history storage.
- `frontend/`: React + TypeScript + Vite web dashboard for live/recorded/sample video monitoring, bounding-box overlays, preprocessing luminance histogram comparison, priority alert banners, and history filtering/CSV export.
- `dataset/`: Local datasets (ignored by Git). Populated with `dataset/caddy_toy/` (1,690 valid stereo camera views across 15 CADDY gesture classes).
- `docs/`: Technical design specs, implementation plans, and baseline model evaluation report (`docs/evaluation_report.md`).

## Local Setup and Execution

### 1. Python Environment (`ml/` and `backend/`)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Train or refresh the local `MobileNetV3-Small` baseline checkpoint (saved to `checkpoints/mobilenet_v3_caddy.pt`):

```powershell
.venv\Scripts\python.exe -m ml.train --dataset-dir dataset/caddy_toy --output checkpoints/mobilenet_v3_caddy.pt --report docs/evaluation_report.md
```

Start the FastAPI backend on `http://127.0.0.1:8000`:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Dashboard (`frontend/`)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` in a modern browser.

### 3. Quality Checks

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .

cd frontend
npm test -- --run
npm run lint
npm run build
```

## Dataset Notes

- Place the CADDY toy dataset under `dataset/caddy_toy/` with `CADDY_gestures_sample_dataset_v2.csv` alongside the scenario folders (`biograd-*`, `brodarski-*`, `genova-A`).
- Note that 15 rows in the upstream toy CSV reference files absent from the sample archive; loaders verify file existence on disk.
- Scuba emergency classes (`distress`, `out_of_air`, `danger`) are supported by `PriorityMonitor`, configurable priority class mapping in dashboard Settings, and built-in emergency test sequences via `/samples`.
