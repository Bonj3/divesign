# DiveSign End-to-End Dashboard and CV Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a working end-to-end DiveSign underwater diver gesture monitoring application combining a trained `MobileNetV3-Small` CADDY baseline, OpenCV hand ROI detection and preprocessing analytics, extended FastAPI endpoints, and a React TypeScript dashboard matching GEMASTIK Proposal Section H (Figures 2 through 7).

**Architecture:** Browser-native video/webcam and built-in sample sequences render smoothly in a React + Vite SPA (`frontend/`) while an offscreen canvas samples frames with a single-flight lock to `POST /predict/frame`. FastAPI (`backend/app/`) orchestrates OpenCV Gray-World/CLAHE preprocessing, contour-based underwater hand ROI detection, PyTorch `MobileNetV3-Small` top-k inference, stateful `PriorityMonitor` smoothing/cooldowns, and SQLite detection persistence.

**Tech Stack:** Python 3.11+, OpenCV, PyTorch, Torchvision, scikit-learn, FastAPI, Pydantic v2, SQLite3, React 19, TypeScript, Vite, Vitest, ESLint.

**Spec:** `docs/superpowers/specs/2026-12-08-divesign-dashboard-end-to-end-design.md`

## Global Constraints

- Keep all repository documentation, code comments, docstrings, and commit messages in formal technical English without decorative icons or emojis (`CODING_STANDARDS.md`).
- Separate concerns strictly across `ml/` (data, preprocessing, ROI detection, model training/evaluation), `backend/` (API, orchestration, monitoring rules, persistence), and `frontend/` (UI rendering and state).
- Never commit datasets, model weights (`checkpoints/*.pt`), local databases (`*.db`), or secrets (`.env`).
- Preserve backwards compatibility for existing routes (`/health`, `/config`, `/history`, `/history/export`, `/predict/frame`) and all existing tests in `tests/`.
- Use `pathlib.Path` for all Python filesystem paths.
- Handle missing video streams, missing hand detections (`no_hand`), and low-confidence predictions (`unknown_gesture`) as explicit states rather than silent failures or forced labels, and always display the visual-only tank-air disclaimer on priority alerts.

## Review Focus

1. Pre-existing SQLite database without `source` column (`divesign_history.db` already exists in repo root): `DetectionHistoryStore` must migrate legacy `detections` tables via `ALTER TABLE detections ADD COLUMN source TEXT` without data loss.
2. Blank, uniform, or tiny frames (such as `np.full((64, 64, 3), 120)` or `2x2` frames): `detect_hand_rois` and `compute_luminance_stats` must never divide by zero or raise OpenCV shape errors, and `/predict/frame` must return `no_hand` on uniform frames even when a trained model is loaded.
3. Runtime `priority_classes` update via `PUT /config`: updating `monitor.priority_classes` must propagate into `PriorityMonitor` so configured CADDY classes trigger `priority_alert` and respect smoothing/cooldowns.
4. Late in-flight frame responses after `stopMonitoring()`: stopping monitoring while a `POST /predict/frame` call is in flight must discard the late response and never re-activate live state or submit overlapping frame requests.
5. Null labels and null confidence values (`no_hand` / `unknown_gesture`) or unmapped gesture slugs in the React UI: formatters and views must display clean fallbacks (`"—"`) without `NaN%` or runtime exceptions.

---

### Task 1: ML Hand ROI Detector, Luminance Stats, Top-K Classifier, and Baseline Training

**Files:**
- Create: `ml/hand_detector.py`
- Modify: `ml/preprocess.py`
- Modify: `ml/classifier.py`
- Create: `ml/train.py`
- Modify: `tests/test_ml_core.py`
- Modify: `tests/test_monitor_and_eval.py`
- Create (untracked artifact): `checkpoints/mobilenet_v3_caddy.pt`
- Create: `docs/evaluation_report.md`

**Interfaces:**
- Consumes: `load_caddy_records`, `split_by_scenario`, `CaddyGestureDataset`, `crop_union_roi` from `ml.dataset`; `preprocess_frame`, `PreprocessConfig` from `ml.preprocess`; `compute_classification_metrics`, `benchmark_latency_ms` from `ml.evaluate`.
- Produces:
  - `ml.hand_detector.detect_hand_rois(bgr: np.ndarray, *, min_area_ratio: float = 0.008, max_rois: int = 2) -> tuple[tuple[int, int, int, int], ...]`
  - `ml.preprocess.LuminanceMetrics` dataclass (`histogram: tuple[float, ...]`, `contrast_span: float`, `spread_label: str`, `mean_luminance: float`) and `compute_luminance_stats(bgr: np.ndarray, *, bins: int = 12) -> LuminanceMetrics`
  - `ml.classifier.GestureClassifier.predict_topk_bgr(self, frame_bgr: np.ndarray, rois: Sequence[tuple[int, int, int, int]] | None = None, *, k: int = 3, roi_padding: float = 0.15) -> tuple[GesturePrediction, ...]`
  - `ml.train.train_baseline_model(dataset_dir: Path, checkpoint_path: Path, *, epochs: int = 8, batch_size: int = 32, lr: float = 1e-3, image_size: int = 160, device: str | None = None) -> dict[str, object]`

- [ ] **Step 1: Write failing unit tests for ROI detection, luminance stats, top-k predictions, and mini training loop**
  - In `tests/test_ml_core.py`, add:
    - `test_detect_hand_rois_empty_on_uniform_and_tiny_frames()` asserting `detect_hand_rois(np.full((64, 64, 3), 120, dtype=np.uint8)) == ()` and `detect_hand_rois(np.zeros((2, 2, 3), dtype=np.uint8)) == ()`.
    - `test_detect_hand_rois_finds_salient_hand_region()` creating a `160x200` blue-green underwater background `(140, 110, 30)` with a central skin/glove rectangle `(95, 145, 205)` at `x=60..130, y=40..120` and asserting at least one `(x, y, w, h)` box overlaps the target region.
    - `test_compute_luminance_stats_quantifies_clahe_expansion()` asserting `len(stats.histogram) == 12`, `sum(stats.histogram) == pytest.approx(1.0)`, and CLAHE widens `contrast_span` on a low-contrast underwater patch.
  - In `tests/test_monitor_and_eval.py`, add:
    - `test_classifier_predict_topk_sorted_probabilities()` asserting `predict_topk_bgr(..., k=3)` returns 3 `GesturePrediction` items ordered by descending `confidence` within `[0.0, 1.0]`.

- [ ] **Step 2: Run pytest to verify the new tests fail (RED)**
  - Run: `python -m pytest tests/test_ml_core.py tests/test_monitor_and_eval.py -v`
  - Expected: FAIL with `ModuleNotFoundError: No module named 'ml.hand_detector'` / `ImportError`.

- [ ] **Step 3: Implement `ml/hand_detector.py`, `compute_luminance_stats`, `predict_topk_bgr`, and `ml/train.py`**
  - Implement `detect_hand_rois` using Gray-World normalization + combined YCrCb skin-chromaticity mask and LAB `a`/`b`/contrast foreground salience thresholding + morphological closing/opening + contour area/aspect filtering so uniform/tiny frames return `()` and skin or gloved hands against water return `(x, y, w, h)` tuples.
  - Implement `LuminanceMetrics` and `compute_luminance_stats` in `ml/preprocess.py` (`spread_label = "wide"` when `p95 - p5 >= 55.0` else `"narrow"`).
  - Implement `predict_topk_bgr` in `ml/classifier.py` and keep `predict_bgr` delegating to `predict_topk_bgr(..., k=1)[0]`.
  - Implement `ml/train.py` with scenario-based splits, ROI-cropped + preprocessed `CaddyGestureDataset`, `MobileNetV3-Small` (using cached/pretrained weights if available, gracefully falling back to scratch initialization + color/flip augmentation if offline), checkpoint saving to `checkpoints/mobilenet_v3_caddy.pt`, and Markdown report generation to `docs/evaluation_report.md`.

- [ ] **Step 4: Run pytest to verify ML tests pass (GREEN) and train the baseline checkpoint**
  - Run: `python -m pytest -v`
  - Expected: PASS (all ML and existing backend tests green).
  - Run: `python -m ml.train --dataset-dir dataset/caddy_toy --output checkpoints/mobilenet_v3_caddy.pt --report docs/evaluation_report.md`
  - Expected: Checkpoint saved to `checkpoints/mobilenet_v3_caddy.pt` and benchmark metrics written to `docs/evaluation_report.md`.

---

### Task 2: FastAPI Backend Extensions, Legacy DB Migration, and Sample Sequences

**Files:**
- Modify: `backend/app/schemas.py`
- Modify: `backend/app/history.py`
- Modify: `backend/app/main.py`
- Modify: `tests/test_backend_api.py`

**Interfaces:**
- Consumes: `detect_hand_rois` from `ml.hand_detector`; `LuminanceMetrics`, `compute_luminance_stats` from `ml.preprocess`; `GestureClassifier.predict_topk_bgr` from `ml.classifier`; `load_caddy_records` from `ml.dataset`.
- Produces (JSON / REST):
  - `GET /health` -> `HealthResponse` (`status`, `model_loaded`, `history_count`, `model_name`, `supported_classes`)
  - `GET /config`, `PUT /config` -> `RuntimeConfig` (with `monitor.priority_classes: list[str]`)
  - `POST /predict/frame` (query: `include_comparison`, `include_preprocessed`, `include_stats`, `source`, `simulate_label`) -> `FrameAnalysisResponse` (`detection`, `preprocessing_applied`, `model_loaded`, `model_name`, `bboxes`, `top_predictions`, `latency_ms`, `comparison_png_base64`, `preprocessed_jpeg_base64`, `original_stats`, `preprocessed_stats`)
  - `GET /history` (query: `priority_only`, `label`, `status`, `search`, `limit`), `DELETE /history`, `GET /history/export`
  - `POST /monitor/reset` -> `{"status": "reset"}`
  - `GET /samples` -> `list[SampleFrameItem]` (`id`, `title`, `category`, `expected_label`, `source_name`, `simulate_label`, `rois`)
  - `GET /samples/{sample_id}/frame` -> PNG/JPEG image bytes

- [ ] **Step 1: Write failing backend API and persistence tests in `tests/test_backend_api.py`**
  - `test_history_store_migrates_legacy_db_without_source_column(tmp_path)`: create an old 8-column `detections` SQLite table without `source`, instantiate `DetectionHistoryStore`, verify existing rows load with `source=None`, new rows persist `source="dive_01.mp4"`, `status`/`search` filtering works, and `clear()` empties the table.
  - `test_predict_frame_returns_roi_topk_stats_and_respects_blank_no_hand(tmp_path)`: load a trained tiny checkpoint into `create_app`, verify blank uniform frame still returns `no_hand` with `bboxes == []`, while a frame with a salient hand patch returns `bboxes`, `top_predictions`, `preprocessed_jpeg_base64`, `original_stats`, and `preprocessed_stats`.
  - `test_runtime_priority_classes_and_simulated_emergency_flow(tmp_path)`: update `/config` with `consecutive_frames_required=2` and custom `priority_classes`, test both custom CADDY priority trigger and `simulate_label=out_of_air`, verify alert triggers on frame 2 with disclaimer, `POST /monitor/reset` clears state, and `GET /samples` + `GET /samples/{id}/frame` serve sample frames.

- [ ] **Step 2: Run pytest on `tests/test_backend_api.py` to verify failure (RED)**
  - Run: `python -m pytest tests/test_backend_api.py -v`
  - Expected: FAIL on missing schema fields / endpoints / migration behavior.

- [ ] **Step 3: Implement schema, SQLite migration, and FastAPI endpoint extensions**
  - Update `backend/app/schemas.py` with `TopPredictionItem`, `LuminanceStatsSchema`, `SampleFrameItem`, extended `MonitorSettings`, `DetectionRecord`, `FrameAnalysisResponse`, and `HealthResponse`.
  - Update `backend/app/history.py` with `PRAGMA table_info(detections)` auto-migration for `source TEXT`, extended `list_records(priority_only, label, status, search, limit)`, `clear()`, and updated `export_csv`.
  - Update `backend/app/main.py` with default checkpoint auto-discovery (`checkpoints/mobilenet_v3_caddy.pt`), low-confidence `unknown_gesture` throttled logging, `detect_hand_rois` + `predict_topk_bgr` integration, `simulate_label` emergency test hook (including synthetic underwater `no_hand` / `out_of_air` / `danger` sample generators alongside real `dataset/caddy_toy/` frames in `/samples`), `/monitor/reset`, and `DELETE /history`.

- [ ] **Step 4: Run full Python test suite and Ruff linter (GREEN)**
  - Run: `python -m pytest -v`
  - Run: `python -m ruff check .`
  - Expected: All pytest tests PASS and Ruff reports 0 issues.

---

### Task 3: Frontend Project Scaffolding, Typed API Client, Label Formatting, and Monitoring Logic

**Files:**
- Create: `frontend/package.json`, `frontend/tsconfig.json`, `frontend/vite.config.ts`, `frontend/eslint.config.js`, `frontend/index.html`
- Create: `frontend/src/api/types.ts`, `frontend/src/api/client.ts`
- Create: `frontend/src/utils/labels.ts`, `frontend/src/utils/format.ts`
- Create: `frontend/src/hooks/monitorController.ts`, `frontend/src/hooks/useDiveSignMonitor.ts`
- Create: `frontend/src/__tests__/monitorLogic.test.ts`

**Interfaces:**
- Consumes: FastAPI REST contract from Task 2.
- Produces:
  - `frontend/src/api/types.ts`: `DetectionStatus`, `RuntimeConfig`, `DetectionRecord`, `FrameAnalysisResponse`, `HealthResponse`, `SampleFrameItem`, `VideoSourceMode` (`"file" | "camera" | "sample"`).
  - `frontend/src/api/client.ts`: `DiveSignApiClient` functions for `/health`, `/config`, `/predict/frame`, `/history`, `/history/export`, `/monitor/reset`, `/samples`.
  - `frontend/src/utils/labels.ts`: `GESTURE_DISPLAY_MAP`, `formatGestureLabel(label: string | null | undefined, status?: DetectionStatus): string`, `formatStatusBadge(status: DetectionStatus): { text: string; tone: "normal" | "priority" | "warning" | "muted" }`.
  - `frontend/src/hooks/monitorController.ts` & `useDiveSignMonitor.ts`: single-flight frame dispatcher that ignores stale responses arriving after `stop()` (session token guard), tracks rolling FPS/latency, active unacknowledged priority alert, and KPI aggregates.

- [ ] **Step 1: Scaffold Vite + React + TypeScript + Vitest + ESLint in `frontend/` and write failing unit tests**
  - Initialize `frontend/` configuration and install dependencies (`react`, `react-dom`, `lucide-react`, `typescript`, `vite`, `@vitejs/plugin-react`, `vitest`, `jsdom`, `@testing-library/react`, `@testing-library/jest-dom`, `eslint`).
  - Write `frontend/src/__tests__/monitorLogic.test.ts` testing:
    - Indonesian gesture label formatting (`out_of_air` -> `"Kehabisan udara"`, `up` -> `"Naik"`, `null` with `no_hand` -> `"—"`, `null` with `unknown_gesture` -> `"Tidak dikenal"`, unknown custom slug `"custom_sign"` -> `"Custom Sign"`).
    - Safe percentage/time formatting with `null` confidence (`formatConfidence(null)` -> `"—"` without `NaN%`).
    - Single-flight frame dispatcher (`createFrameGate`) rejecting overlapping calls while in-flight and discarding late responses after `invalidate()` / `stop()`.

- [ ] **Step 2: Run Vitest to verify tests fail (RED)**
  - Run: `npm --prefix frontend test -- --run`
  - Expected: FAIL due to missing `utils/labels`, `utils/format`, and `hooks/monitorController` modules.

- [ ] **Step 3: Implement `types.ts`, `client.ts`, `labels.ts`, `format.ts`, `monitorController.ts`, and `useDiveSignMonitor.ts`**
  - Implement clean modular TypeScript modules without emojis or `any` types.

- [ ] **Step 4: Run Vitest to verify core client and controller tests pass (GREEN)**
  - Run: `npm --prefix frontend test -- --run`
  - Expected: PASS.

---

### Task 4: DiveSign React Dashboard Views and Dark Underwater Styling (Proposal Figures 2-7)

**Files:**
- Create: `frontend/src/styles/dashboard.css`
- Create: `frontend/src/components/Sidebar.tsx`
- Create: `frontend/src/components/PriorityAlertBanner.tsx`
- Create: `frontend/src/components/VideoStage.tsx`
- Create: `frontend/src/components/RecognitionPanel.tsx`
- Create: `frontend/src/components/AlertStatusPanel.tsx`
- Create: `frontend/src/components/RecentHistoryCard.tsx`
- Create: `frontend/src/components/PreprocessComparisonView.tsx`
- Create: `frontend/src/components/VideoSourceView.tsx`
- Create: `frontend/src/components/HistoryView.tsx`
- Create: `frontend/src/components/SettingsView.tsx`
- Create: `frontend/src/App.tsx`, `frontend/src/main.tsx`
- Create: `frontend/src/__tests__/dashboardViews.test.tsx`

**Interfaces:**
- Consumes: `types.ts`, `client.ts`, `labels.ts`, `format.ts`, `useDiveSignMonitor.ts` from Task 3.
- Produces: Complete 4-tab React application (`Pemantauan` + `Perbandingan Prapemrosesan`, `Sumber Video`, `Riwayat Deteksi`, `Pengaturan`) faithful to Proposal Figures 2 through 7.

- [ ] **Step 1: Write failing component integration tests in `frontend/src/__tests__/dashboardViews.test.tsx`**
  - Test 1: Priority alert state renders the red top `PriorityAlertBanner` (`ISYARAT PRIORITAS TERDETEKSI: Kehabisan udara`), mandatory tank-air disclaimer (`Sistem tidak mengukur tekanan tabung atau sisa udara`), and clicking `Tandai sudah ditinjau` dismisses the banner.
  - Test 2: `no_hand` state displays `Tangan tidak terdeteksi` distinctly from `unknown_gesture` (`Tidak dikenal`) along with the `Catatan Keselamatan` reminder card.
  - Test 3: `HistoryView` filters between `Semua`, `Prioritas`, and `Keyakinan rendah`, handles `null` confidence rows without `NaN`, and exposes the `Ekspor CSV` link.
  - Test 4: `PreprocessComparisonView` renders side-by-side `Frame asli` and `Setelah prapemrosesan` cards with 12-bar luminance histograms and `Sempit` / `Lebih luas` contrast labels.

- [ ] **Step 2: Run Vitest to verify component tests fail (RED)**
  - Run: `npm --prefix frontend test -- --run`
  - Expected: FAIL due to missing dashboard view components.

- [ ] **Step 3: Implement all dashboard presentation components, `App.tsx`, and `dashboard.css`**
  - Craft the dark abyssal-navy underwater palette (`#05101a`, `#0a1926`, `#0f2435`, teal `#14d8c4`, coral-red `#d9383a`, amber `#e6a23c`) using clean Lucide SVG icons, responsive grid cards, canvas bounding-box overlays with corner brackets matching Figure 2/4, side-by-side luminance histogram comparison matching Figure 7, recorded/webcam/built-in-sample source selector matching Figure 3, filterable history table matching Figure 5, and full runtime settings view.

- [ ] **Step 4: Run Vitest, ESLint, and production TypeScript build (GREEN)**
  - Run: `npm --prefix frontend test -- --run`
  - Run: `npm --prefix frontend run lint`
  - Run: `npm --prefix frontend run build`
  - Expected: All unit/component tests PASS, 0 ESLint errors, and `vite build` exits 0.

---

### Task 5: End-to-End Live Verification, Documentation Update, and Code Review

**Files:**
- Modify: `README.md`, `frontend/README.md`, `backend/README.md`

**Interfaces:**
- Consumes: Completed `ml/`, `backend/`, `frontend/`, and `checkpoints/mobilenet_v3_caddy.pt`.
- Produces: Verified end-to-end running application and updated setup/usage documentation.

- [ ] **Step 1: Update `README.md`, `frontend/README.md`, and `backend/README.md` with exact commands to train, run backend, run frontend, and run tests**
- [ ] **Step 2: Run full backend + frontend automated verification suites**
  - Run: `python -m pytest -v`
  - Run: `python -m ruff check .`
  - Run: `npm --prefix frontend test -- --run`
  - Run: `npm --prefix frontend run lint`
  - Run: `npm --prefix frontend run build`
  - Expected: All 5 commands exit 0 with 0 failures.
- [ ] **Step 3: Perform live end-to-end server + UI verification**
  - Launch FastAPI (`uvicorn backend.app.main:app`) and Vite (`npm --prefix frontend run dev`), verify `/health`, `/samples`, `/predict/frame` (both real CADDY sample and `out_of_air` priority alert trigger), `/history`, and `/history/export`, and inspect the rendered UI in the browser across all tabs.
- [ ] **Step 4: Dispatch fresh code-review subagent pass and resolve any Critical/Important findings via TDD**
