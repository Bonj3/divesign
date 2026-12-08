# DiveSign End-to-End Dashboard, Inference, and Priority Monitoring Design

## 1. Intent and Background

DiveSign is an underwater computer-vision monitoring application developed for GEMASTIK (Universitas Syiah Kuala) to assist dive instructors, surface operators, and trainees in recognizing diver hand gestures from recorded underwater videos or live camera feeds. Underwater environments prevent practical voice or radio communication and degrade visual clarity through red-channel attenuation, low contrast, and air bubbles. Manual observation alone splits an instructor's attention across depth, navigation, and diver safety, and leaves no structured communication log for training evaluation.

The repository currently contains:
- `ml/`: CADDY stereo dataset loading (`dataset.py`), Gray-World white balance and LAB-space CLAHE enhancement (`preprocess.py`), a `MobileNetV3-Small` wrapper (`classifier.py`), stateful priority and cooldown rules (`monitor.py`), and evaluation metrics (`evaluate.py`).
- `backend/`: A FastAPI service (`backend/app/main.py`, `schemas.py`, `history.py`) exposing `/health`, `/config`, `/predict/frame`, `/history`, and `/history/export` backed by SQLite.
- `dataset/caddy_toy/`: 1,690 valid underwater stereo views across 15 CADDY gesture classes and 8 dive scenarios.
- `frontend/`: Only a placeholder `README.md`.

Three functional gaps currently prevent end-to-end operation:
1. `frontend/` has not been initialized or implemented against the interface specification in Proposal Section H (Figures 2 through 7).
2. No trained `.pt` checkpoint exists on disk, causing `POST /predict/frame` to remain in `model_loaded=False` and return `no_hand` for every frame.
3. `POST /predict/frame` does not yet perform hand ROI detection (`bbox`), return top-k class probabilities, provide standalone preprocessed frames or luminance histograms for the comparison view, or support end-to-end priority alert testing alongside the 15 CADDY classes.

This specification defines the complete end-to-end implementation across `ml/`, `backend/`, and `frontend/`.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Train and persist a local baseline `MobileNetV3-Small` checkpoint (`checkpoints/mobilenet_v3_caddy.pt`) on `dataset/caddy_toy/` using scenario-disjoint train/validation/test splits, and load it automatically at FastAPI startup when present.
- Implement an OpenCV underwater hand ROI detector (`ml/hand_detector.py`) so frames without visible hands yield `no_hand` and frames with visible hands yield bounding boxes `(x, y, w, h)` for ROI-cropped classification and UI overlay rendering.
- Extend `ml/classifier.py` and `backend/app/` backwards-compatibly to return bounding boxes, top-3 class probabilities, inference latency, standalone preprocessed frame data, luminance histogram statistics, detection source labels, and configurable priority classes plus built-in sample sequences (including priority gesture simulation frames for `out_of_air` and `danger`).
- Build a modular React + TypeScript + Vite web dashboard in `frontend/` matching the dark underwater monitoring layout and workflows in Proposal Section H (Figures 2 through 7): `Pemantauan`, `Perbandingan Prapemrosesan`, `Sumber Video`, `Riwayat Deteksi`, and `Pengaturan`.
- Verify that backend tests (`pytest`, `ruff`), frontend checks (`eslint`, `vitest`, `vite build`), and live frontend-to-backend HTTP flows run cleanly on Windows.

### Non-Goals
- Direct integration with dive computers, tank pressure transducers, acoustic modems, physiological sensors, or diver localization hardware.
- Cloud storage, external video upload services, or multi-tenant user authentication; all video and frame processing runs locally.
- Whole-body diver pose estimation beyond hand gesture regions.

### Anti-Goals
- Never state or imply that DiveSign measures physical tank pressure or remaining breathing gas; every priority alert display must include the visual-only safety disclaimer.
- Never treat `no_hand` or `unknown_gesture` as confirmation that diving conditions are safe; display explicit safety guidance distinguishing `no_hand` from `unknown_gesture`.
- Never force a gesture label when prediction confidence is below `confidence_threshold`.
- Never emit duplicate alert notifications on every consecutive frame of a sustained priority gesture; smoothing (`consecutive_frames_required`) and suppression (`alert_cooldown_seconds`) must govern alert triggers and persistence.
- Never include decorative icons or emojis in source code comments, docstrings, commit messages, or repository documentation (`CODING_STANDARDS.md`).

## 3. Constraints

- **Layer Separation**: Keep data, preprocessing, ROI detection, training, and monitoring algorithms in `ml/`; HTTP routing, Pydantic schemas, and SQLite persistence in `backend/`; and UI state, canvas rendering, and API client modules in `frontend/`.
- **Backwards Compatibility**: Existing endpoints (`/health`, `/config`, `/history`, `/history/export`, `/predict/frame`) and all existing unit/integration tests in `tests/` must continue to pass without breaking existing request or response fields.
- **Git Hygiene**: Model checkpoints (`checkpoints/*.pt`), datasets (`dataset/`), sample videos, and SQLite databases (`*.db`) remain untracked per `.gitignore`.
- **Environment Compatibility**: Use `pathlib.Path` for all Python file paths. Support execution on the local Windows Python 3.11+ environment and Node.js 22+ toolchain.

## 4. Approaches Considered

### Approach A (Selected): React + Vite SPA with Controlled REST Frame Sampling (`POST /predict/frame`) and Built-in Sample Sequences
- **Description**: The browser renders `<video>` (local video file or `getUserMedia` webcam stream) or built-in sample frame sequences at native frame rate while sampling frames through an offscreen `<canvas>` to `POST /predict/frame` using a single-request in-flight lock (target 4 to 8 inferences per second on CPU). FastAPI runs OpenCV preprocessing, hand ROI detection, `MobileNetV3-Small` top-k inference, and `PriorityMonitor` evaluation, returning JSON metadata plus optional preprocessed/comparison base64 images and luminance histograms.
- **Trade-offs**: Adds minor local HTTP overhead (~3 to 5 ms per request on `127.0.0.1`), but guarantees zero frame-queue buildup on CPU laptops, preserves native HTML5 video scrubbing and browser webcam device selection, and builds directly on existing FastAPI routes and tests.

### Approach B: Bidirectional WebSocket Frame Streaming (`/ws/stream`)
- **Description**: The browser pushes binary JPEG frames over a persistent WebSocket and receives asynchronous detection, alert, and preprocessed image payloads.
- **Trade-offs**: Reduces per-frame HTTP header overhead, but introduces frame backpressure management when CPU inference lags behind capture FPS, complicates reconnection and state synchronization, and duplicates existing REST logic. Rejected because controlled REST sampling achieves smooth local laptop monitoring with lower complexity.

### Approach C: Backend-Owned `cv2.VideoCapture` with MJPEG Video Feed and SSE Events
- **Description**: FastAPI opens the webcam or video file directly via OpenCV, renders an MJPEG stream to an `<img>` element, and pushes detection updates over Server-Sent Events.
- **Trade-offs**: Centralizes frame capture in Python, but sacrifices native browser video timeline scrubbing, client-side webcam enumeration, instant toggle between raw and preprocessed overlays, and reliable camera permissions across Windows process boundaries. Rejected because it conflicts with the interactive source selection and playback controls shown in Proposal Figures 2 and 3.

## 5. System Design

### 5.1 ML Layer (`ml/`)

1. **Hand ROI Detection (`ml/hand_detector.py`)**:
   - Provide `detect_hand_rois(bgr: np.ndarray, *, min_area_ratio: float = 0.008, max_rois: int = 2) -> tuple[tuple[int, int, int, int], ...]`.
   - Combine underwater-compensated skin/glove chromaticity cues (YCrCb Cr/Cb thresholds and LAB contrast salience after Gray-World balance) with morphological cleanup and contour bounding-box filtering (minimum area ratio, aspect ratio bounds, and non-maximum merging of overlapping fragments).
   - Uniform, blank, or low-variance open-water frames (including synthetic blank test frames such as `np.full((64, 64, 3), 120)`) produce zero contours and return `()`, ensuring `hand_detected=False` (`DetectionStatus.NO_HAND`).

2. **Top-K Classifier Extension (`ml/classifier.py`)**:
   - Add `TopKPrediction` (`label: str`, `confidence: float`, `class_id: int`) and `predict_topk_bgr(frame_bgr, rois=None, *, k: int = 3, roi_padding: float = 0.15) -> tuple[TopKPrediction, ...]`.
   - Keep `predict_bgr` unchanged as a convenience wrapper returning the top-1 `GesturePrediction`.

3. **Frame Visual Statistics (`ml/preprocess.py`)**:
   - Add `compute_luminance_stats(bgr: np.ndarray, bins: int = 12) -> dict[str, object]` computing normalized 12-bin LAB L-channel histogram values (`list[float]`), dynamic contrast spread (`p95 - p5` luminance range), and qualitative spread label (`"narrow"` vs `"wide"`) to power the Figure 7 preprocessing comparison panel with real image measurements.

4. **Training Script and Baseline Checkpoint (`ml/train.py`)**:
   - CLI module `python -m ml.train` loading `dataset/caddy_toy/` via `load_caddy_records` and `split_by_scenario`.
   - Uses `MobileNetV3-Small` (pretrained ImageNet backbone when available in cache or internet, with automatic fallback to local initialization + data augmentation if offline), ROI cropping (`crop_to_roi=True`), underwater preprocessing (`preprocess_frame`), AdamW optimizer, class-balanced cross-entropy loss, and validation accuracy tracking.
   - Saves checkpoint to `checkpoints/mobilenet_v3_caddy.pt` and writes an evaluation benchmark summary (`accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, per-class metrics, and CPU per-frame latency) to `docs/evaluation_report.md`.

### 5.2 Backend Layer (`backend/app/`)

1. **Configuration and Schema Extensions (`backend/app/schemas.py`)**:
   - Extend `MonitorSettings` with `priority_classes: list[str] = Field(default_factory=lambda: ["distress", "out_of_air", "danger"])` so operators can inspect or include CADDY gesture classes (for example `end_comm` or `num_delimiter`) as priority triggers during live CADDY video demonstrations while keeping default tests intact.
   - Extend `DetectionRecord` with optional `source: str | None = None` (default `None`).
   - Extend `FrameAnalysisResponse` with:
     - `bboxes: list[tuple[int, int, int, int]] = Field(default_factory=list)`
     - `top_predictions: list[TopPredictionItem] = Field(default_factory=list)`
     - `latency_ms: float = 0.0`
     - `preprocessed_jpeg_base64: str | None = None`
     - `original_stats: LuminanceStats | None = None`
     - `preprocessed_stats: LuminanceStats | None = None`
     - `model_name: str = "MobileNetV3-Small"`
     - Keep `comparison_png_base64: str | None = None` intact for existing callers.
   - Extend `HealthResponse` with `model_name: str | None = None` and `supported_classes: list[str] = Field(default_factory=list)`.

2. **SQLite History Persistence (`backend/app/history.py`)**:
   - Add an idempotent schema migration check (`PRAGMA table_info(detections)`) adding `source TEXT` if absent so existing `divesign_history.db` files upgrade transparently.
   - Extend `list_records` with optional `status: DetectionStatus | None = None` and `search: str | None = None`, and add `clear()` to reset session history when requested from Settings.
   - Include `source` in `export_csv` output while preserving existing column presence (`id,timestamp,status,label,confidence,is_priority,trigger_alert,message,disclaimer,source`).

3. **FastAPI Endpoints (`backend/app/main.py`)**:
   - Auto-discover `checkpoints/mobilenet_v3_caddy.pt` when `checkpoint_path` is not explicitly provided and the file exists on disk.
   - Update `POST /predict/frame`:
     - Accept optional query parameters: `include_comparison: bool = False`, `include_preprocessed: bool = False`, `include_stats: bool = False`, `source: str | None = None`, and `simulate_label: str | None = None` (optional test hook for deterministic priority/emergency demonstration sequences such as `out_of_air` and `danger` through the real `PriorityMonitor` state machine).
     - Measure end-to-end processing duration in `latency_ms`.
     - Run `preprocess_frame`, detect hand ROIs via `detect_hand_rois` (or accept provided sample ROI when running built-in dataset samples), run `classifier.predict_topk_bgr` when a hand is detected and `classifier` is loaded, and evaluate via `state.monitor.evaluate(...)`.
     - Persist records to SQLite when `decision.should_log` is `True` (and optionally log `unknown_gesture` low-confidence events with cooldown so the `Keyakinan rendah` filter in Figure 5 displays real low-confidence occurrences without spamming every frame).
   - Add helper endpoints for out-of-the-box dashboard operation:
     - `POST /monitor/reset`: Reset `PriorityMonitor` smoothing/cooldown buffers (`state.monitor.reset()`).
     - `DELETE /history`: Clear stored detection history rows.
     - `GET /samples`: Return curated built-in test sequences from `dataset/caddy_toy/` (covering normal gestures, multiple scenarios, `no_hand` empty-water frame, low-confidence `unknown_gesture`, and priority emergency simulation sequences `out_of_air` and `danger`).
     - `GET /samples/{sample_id}/frame`: Serve the raw image bytes for a sample item so the frontend can feed real underwater frames directly into its playback canvas and `POST /predict/frame` pipeline.

### 5.3 Frontend Layer (`frontend/`)

Initialize a Vite + React 19 + TypeScript project in `frontend/` structured per `CODING_STANDARDS.md`:

- `frontend/src/api/`:
  - `types.ts`: Strict TypeScript interfaces mirroring FastAPI schemas.
  - `client.ts`: Typed HTTP client (`fetchHealth`, `fetchConfig`, `updateConfig`, `predictFrame`, `fetchHistory`, `getExportCsvUrl`, `clearHistory`, `resetMonitor`, `fetchSamples`, `getSampleFrameUrl`) with configurable `VITE_API_BASE_URL` defaulting to `http://127.0.0.1:8000`.
- `frontend/src/utils/`:
  - `labels.ts`: Canonical class-to-Indonesian display mapping (e.g., `out_of_air` -> `Kehabisan udara`, `danger` -> `Bahaya`, `distress` -> `Darurat`, `up` -> `Naik`, `down` -> `Turun`, `photo` -> `Ambil foto`, `here` -> `Di sini`, `backwards` -> `Mundur`, `boat` -> `Perahu`, `carry` -> `Bawa`, `start_comm` -> `Mulai komunikasi`, `end_comm` -> `OK / Selesai`, `mosaic` -> `Mosaik`, `num_delimiter` -> `Pemisah angka`, `one`..`four` -> `Satu`..`Empat`).
  - `format.ts`: Timestamp (`HH:mm:ss`), duration (`mm:ss`), and percentage formatters.
- `frontend/src/hooks/`:
  - `useDiveSignMonitor.ts`: Manages active video source (`file`, `camera`, or `sample_sequence`), playback loop, single-flight frame capture & `POST /predict/frame` calls, FPS/latency rolling metrics, unacknowledged priority alert banner state, and recent history synchronization.
- `frontend/src/components/`:
  - `Sidebar.tsx`: Brand header, 4 navigation tabs (`Pemantauan`, `Sumber Video`, `Riwayat Deteksi` with priority count badge, `Pengaturan`), and live FastAPI connection/model/threshold footer card.
  - `PriorityAlertBanner.tsx`: Top full-width red alert banner on priority detection with gesture name, timestamp, confidence, and `Tandai sudah ditinjau` button (Figure 4).
  - `VideoStage.tsx`: Video/sample player + HTML5 `<canvas>` bounding-box & label-pill overlay, top status badges (`LIVE`, `Prapemrosesan: aktif/nonaktif`, `FPS`, `ms`), distinct centered `Tangan tidak terdeteksi` overlay card (Figure 6), timeline scrubber, `Mulai / Hentikan Pemantauan`, `Video asli | Diperjelas` toggle, and `Perbandingan` view switch.
  - `RecognitionPanel.tsx`: Current status badge (`Isyarat normal`, `Prioritas tinggi`, `Tangan tidak ditemukan`, `Tidak dikenal`), primary Indonesian gesture title, confidence progress bar, and top-3 class bars.
  - `AlertStatusPanel.tsx`: Displays active priority alert card (with consecutive frame count and mandatory tank-air visual disclaimer), idle clear card with last priority timestamp, or amber safety warning card when `no_hand` / `unknown_gesture`, plus non-blocking camera stream warning toast on media failure.
  - `RecentHistoryCard.tsx`: Latest 5 detections with quick navigation to `Riwayat Deteksi`.
  - `PreprocessComparisonModal.tsx` (or integrated sub-view matching Figure 7): Side-by-side `Frame asli` vs `Setelah prapemrosesan` with bounding-box overlay, 12-bar luminance histograms, confidence comparison, and contrast spread indicator (`Sempit` vs `Lebih luas`).
  - `VideoSourceView.tsx` (Figure 3): Recorded video upload card (file metadata, `Ganti berkas`, plus built-in underwater sample sequence selector), live webcam card (camera device & resolution selectors via `navigator.mediaDevices`), right-side quick preprocessing & threshold controls, and `Mulai Pemantauan` action.
  - `HistoryView.tsx` (Figure 5): 4 summary KPI cards, filter tabs (`Semua`, `Prioritas`, `Keyakinan rendah`), class dropdown, search input, table (`Waktu`, `Isyarat`, `Keyakinan`, `Prioritas`, `Sumber`, `Catatan`), and `Ekspor CSV` button.
  - `SettingsView.tsx`: Full runtime configuration form (`apply_white_balance`, `apply_clahe`, `clahe_clip_limit`, `confidence_threshold`, `consecutive_frames_required`, `alert_cooldown_seconds`, selectable `priority_classes`), session/instructor labels, monitor reset, and history reset.

## 6. Decisions Left to the Builder

- Exact CSS implementation details (custom CSS variables / modular stylesheets vs utility classes) as long as the dark navy underwater palette, high-contrast teal/red status accents, responsive desktop layout, and clean SVG iconography match Proposal Figures 2 through 7 without decorative text emojis.
- Exact training hyperparameters (`epochs`, `batch_size`, `learning_rate`) in `ml/train.py`, tuned to finish training on the local machine within a practical window while achieving meaningful validation accuracy on `dataset/caddy_toy/`.
- Exact low-confidence history throttling interval (defaulting to `alert_cooldown_seconds`) so `unknown_gesture` entries populate the `Keyakinan rendah` history view without flooding SQLite.
