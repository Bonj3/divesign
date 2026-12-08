"""FastAPI entry point for DiveSign CV inference, alerts, and history."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.app.history import DetectionHistoryStore
from backend.app.schemas import (
    DetectionRecord,
    FrameAnalysisResponse,
    HealthResponse,
    LuminanceStatsSchema,
    RuntimeConfig,
    SampleFrameItem,
    TopPredictionItem,
)
from ml.classifier import GestureClassifier
from ml.dataset import load_caddy_records, parse_roi_boxes
from ml.hand_detector import detect_hand_rois
from ml.monitor import DetectionStatus, MonitorConfig, PriorityMonitor
from ml.preprocess import (
    LuminanceMetrics,
    PreprocessConfig,
    build_comparison_frame,
    compute_luminance_stats,
    preprocess_frame,
)

DEFAULT_CHECKPOINT_PATH = Path("checkpoints/mobilenet_v3_caddy.pt")
DEFAULT_DATASET_DIR = Path("dataset/caddy_toy")


def _to_stats_schema(metrics: LuminanceMetrics) -> LuminanceStatsSchema:
    return LuminanceStatsSchema(
        histogram=list(metrics.histogram),
        contrast_span=metrics.contrast_span,
        spread_label=metrics.spread_label,
        mean_luminance=metrics.mean_luminance,
    )


def _render_synthetic_sample_png(kind: str) -> bytes:
    """Render deterministic underwater BGR test images for priority and edge-case demos."""
    height, width = 360, 640
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    if kind == "no_hand":
        # Smooth uniform underwater ambient tone with low variance so no hand ROI exists.
        frame[:, :] = (132, 102, 28)
    else:
        y_grid = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        frame[:, :, 0] = np.clip(165 - 45 * y_grid, 0, 255).astype(np.uint8)
        frame[:, :, 1] = np.clip(125 - 40 * y_grid, 0, 255).astype(np.uint8)
        frame[:, :, 2] = np.clip(38 - 14 * y_grid, 0, 255).astype(np.uint8)

        if kind == "out_of_air":
            # Horizontal throat-cut emergency hand gesture silhouette.
            cv2.rectangle(frame, (220, 145), (425, 225), (105, 158, 218), -1)
            cv2.circle(frame, (220, 185), 38, (105, 158, 218), -1)
        elif kind == "danger":
            # Raised open-palm distress hand silhouette.
            cv2.rectangle(frame, (265, 130), (375, 265), (100, 152, 214), -1)
            for offset in (-42, -14, 14, 42):
                cv2.rectangle(
                    frame,
                    (312 + offset, 72),
                    (332 + offset, 138),
                    (105, 158, 218),
                    -1,
                )
        elif kind == "low_confidence":
            # Obscured distant hand silhouette with heavy bubble scatter.
            cv2.rectangle(frame, (280, 150), (355, 220), (118, 138, 152), -1)
            rng = np.random.default_rng(7)
            for _ in range(36):
                bx = int(rng.integers(220, 420))
                by = int(rng.integers(95, 270))
                br = int(rng.integers(5, 16))
                cv2.circle(frame, (bx, by), br, (195, 188, 145), 2)

    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("Failed to encode synthetic sample image.")
    return encoded.tobytes()


class DiveSignServiceState:
    """In-process state container for runtime configuration, model, monitor, and history."""

    def __init__(
        self,
        *,
        db_path: Path = Path("divesign_history.db"),
        checkpoint_path: Path | None = None,
        auto_load_default_checkpoint: bool = True,
        dataset_dir: Path = DEFAULT_DATASET_DIR,
    ) -> None:
        self.config = RuntimeConfig()
        self.history = DetectionHistoryStore(db_path=db_path)
        self.monitor = PriorityMonitor(self._build_monitor_config())
        self.auto_load_default_checkpoint = auto_load_default_checkpoint
        self.explicit_checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.dataset_dir = Path(dataset_dir)
        self.classifier: GestureClassifier | None = None
        self._last_unknown_log_ts: float | None = None
        self._sample_index: dict[str, tuple[SampleFrameItem, Path | None]] = {}

        if self.explicit_checkpoint_path is not None and self.explicit_checkpoint_path.exists():
            self.classifier = GestureClassifier.from_checkpoint(self.explicit_checkpoint_path)
        else:
            self.ensure_model_loaded()

        self._init_samples()

    def ensure_model_loaded(self) -> None:
        """Lazily load the default checkpoint when available and auto-loading is enabled."""
        if (
            self.classifier is None
            and self.explicit_checkpoint_path is None
            and self.auto_load_default_checkpoint
            and DEFAULT_CHECKPOINT_PATH.exists()
        ):
            self.classifier = GestureClassifier.from_checkpoint(DEFAULT_CHECKPOINT_PATH)

    def _build_monitor_config(self) -> MonitorConfig:
        mon = self.config.monitor
        prio_set = frozenset(mon.priority_classes)
        return MonitorConfig(
            confidence_threshold=mon.confidence_threshold,
            priority_classes=prio_set,
            consecutive_frames_required=mon.consecutive_frames_required,
            alert_cooldown_seconds=mon.alert_cooldown_seconds,
        )

    def update_config(self, new_config: RuntimeConfig) -> RuntimeConfig:
        self.config = new_config
        self.monitor = PriorityMonitor(self._build_monitor_config())
        return self.config

    def supported_classes(self) -> list[str]:
        base = set(self.classifier.class_names) if self.classifier is not None else set()
        base.update(self.config.monitor.priority_classes)
        return sorted(base)

    def _init_samples(self) -> None:
        """Populate built-in CADDY underwater frames and priority/edge-case test samples."""
        entries: dict[str, tuple[SampleFrameItem, Path | None]] = {}

        if self.dataset_dir.exists():
            try:
                records, _ = load_caddy_records(self.dataset_dir)
                seen_labels: set[str] = set()
                preferred = (
                    "end_comm",
                    "up",
                    "down",
                    "photo",
                    "here",
                    "boat",
                    "start_comm",
                    "backwards",
                )
                for target in preferred:
                    for rec in records:
                        if rec.label_name == target and target not in seen_labels:
                            seen_labels.add(target)
                            sample_id = f"caddy_{target}"
                            entries[sample_id] = (
                                SampleFrameItem(
                                    id=sample_id,
                                    title=f"CADDY ({rec.scenario}): {target}",
                                    category="normal",
                                    expected_label=target,
                                    source_name=f"{rec.scenario}_{rec.image_path.name}",
                                    rois=list(rec.rois),
                                ),
                                rec.image_path,
                            )
                            break
            except Exception:
                pass

        synthetic_specs = [
            SampleFrameItem(
                id="sim_out_of_air",
                title="Simulasi Prioritas: Kehabisan Udara (out_of_air)",
                category="priority",
                expected_label="out_of_air",
                source_name="simulasi_kehabisan_udara.mp4",
                simulate_label="out_of_air",
                rois=[(200, 140, 235, 95)],
            ),
            SampleFrameItem(
                id="sim_danger",
                title="Simulasi Prioritas: Tanda Bahaya (danger)",
                category="priority",
                expected_label="danger",
                source_name="simulasi_tanda_bahaya.mp4",
                simulate_label="danger",
                rois=[(255, 68, 135, 205)],
            ),
            SampleFrameItem(
                id="sim_no_hand",
                title="Uji Kondisi: Tangan Tidak Terdeteksi (no_hand)",
                category="no_hand",
                expected_label=None,
                source_name="air_terbuka_tanpa_tangan.mp4",
                simulate_label=None,
                rois=[],
            ),
            SampleFrameItem(
                id="sim_low_confidence",
                title="Uji Kondisi: Air Keruh / Keyakinan Rendah (unknown_gesture)",
                category="low_confidence",
                expected_label=None,
                source_name="air_keruh_gelembung.mp4",
                simulate_label="__low_confidence__",
                rois=[(275, 145, 85, 80)],
            ),
        ]
        for spec in synthetic_specs:
            entries[spec.id] = (spec, None)

        self._sample_index = entries

    def list_samples(self) -> list[SampleFrameItem]:
        return [pair[0] for pair in self._sample_index.values()]

    def read_sample_bytes(self, sample_id: str) -> tuple[bytes, str]:
        if sample_id not in self._sample_index:
            raise KeyError(sample_id)
        item, path = self._sample_index[sample_id]
        if path is not None and path.exists():
            suffix = path.suffix.lower()
            media = "image/png" if suffix == ".png" else "image/jpeg"
            return path.read_bytes(), media

        kind = sample_id.removeprefix("sim_")
        return _render_synthetic_sample_png(kind), "image/png"


def create_app(
    *,
    db_path: Path = Path("divesign_history.db"),
    checkpoint_path: Path | None = None,
    auto_load_default_checkpoint: bool = True,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> FastAPI:
    """Create and configure the DiveSign FastAPI application."""
    app = FastAPI(title="DiveSign API", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    state = DiveSignServiceState(
        db_path=db_path,
        checkpoint_path=checkpoint_path,
        auto_load_default_checkpoint=auto_load_default_checkpoint,
        dataset_dir=dataset_dir,
    )
    app.state.divesign = state

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        state.ensure_model_loaded()
        return HealthResponse(
            status="ok",
            model_loaded=state.classifier is not None,
            history_count=state.history.count(),
            model_name="MobileNetV3-Small" if state.classifier is not None else None,
            supported_classes=state.supported_classes(),
        )

    @app.get("/config", response_model=RuntimeConfig)
    def get_config() -> RuntimeConfig:
        return state.config

    @app.put("/config", response_model=RuntimeConfig)
    def update_config(payload: RuntimeConfig) -> RuntimeConfig:
        return state.update_config(payload)

    @app.post("/monitor/reset")
    def reset_monitor() -> dict[str, str]:
        state.monitor.reset()
        state._last_unknown_log_ts = None
        return {"status": "reset"}

    @app.get("/history", response_model=list[DetectionRecord])
    def list_history(
        priority_only: Annotated[bool, Query()] = False,
        label: Annotated[str | None, Query()] = None,
        status: Annotated[DetectionStatus | None, Query()] = None,
        search: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ) -> list[DetectionRecord]:
        return state.history.list_records(
            priority_only=priority_only,
            label=label,
            status=status,
            search=search,
            limit=limit,
        )

    @app.delete("/history")
    def clear_history() -> dict[str, str]:
        state.history.clear()
        return {"status": "cleared"}

    @app.get("/history/export")
    def export_history(
        priority_only: Annotated[bool, Query()] = False,
        label: Annotated[str | None, Query()] = None,
        status: Annotated[DetectionStatus | None, Query()] = None,
        search: Annotated[str | None, Query()] = None,
    ) -> Response:
        csv_text = state.history.export_csv(
            priority_only=priority_only,
            label=label,
            status=status,
            search=search,
        )
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=divesign_history.csv"},
        )

    @app.get("/samples", response_model=list[SampleFrameItem])
    def list_samples() -> list[SampleFrameItem]:
        return state.list_samples()

    @app.get("/samples/{sample_id}/frame")
    def get_sample_frame(sample_id: str) -> Response:
        try:
            raw_bytes, media_type = state.read_sample_bytes(sample_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown sample: {sample_id}") from exc
        return Response(content=raw_bytes, media_type=media_type)

    @app.post("/predict/frame", response_model=FrameAnalysisResponse)
    async def predict_frame(
        file: Annotated[UploadFile, File(...)],
        include_comparison: Annotated[bool, Query()] = False,
        include_preprocessed: Annotated[bool, Query()] = False,
        include_stats: Annotated[bool, Query()] = False,
        source: Annotated[str | None, Query()] = None,
        simulate_label: Annotated[str | None, Query()] = None,
        roi_hint: Annotated[str | None, Query()] = None,
    ) -> FrameAnalysisResponse:
        t0 = time.perf_counter()
        state.ensure_model_loaded()

        raw_bytes = await file.read()
        np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise HTTPException(status_code=400, detail="Unable to decode uploaded image frame.")

        pp_cfg = PreprocessConfig(
            apply_white_balance=state.config.preprocess.apply_white_balance,
            apply_clahe=state.config.preprocess.apply_clahe,
            clahe_clip_limit=state.config.preprocess.clahe_clip_limit,
        )
        processed_bgr = preprocess_frame(frame_bgr, pp_cfg)
        preprocessing_applied = pp_cfg.apply_white_balance or pp_cfg.apply_clahe

        rois: tuple[tuple[int, int, int, int], ...] = ()
        if roi_hint and roi_hint.strip():
            try:
                rois = parse_roi_boxes(f"[{roi_hint.strip()}]")
            except ValueError:
                rois = ()
        if not rois:
            rois = detect_hand_rois(frame_bgr)

        height, width = frame_bgr.shape[:2]
        top_predictions: list[TopPredictionItem] = []
        now = time.time()

        if simulate_label and simulate_label.strip() == "__low_confidence__":
            if not rois:
                rois = ((width // 4, height // 4, width // 2, height // 2),)
            low_score = round(
                min(0.42, max(0.05, state.config.monitor.confidence_threshold - 0.15)),
                4,
            )
            top_predictions = [
                TopPredictionItem(label="up", confidence=low_score),
                TopPredictionItem(label="down", confidence=round(low_score * 0.6, 4)),
                TopPredictionItem(label="photo", confidence=round(low_score * 0.3, 4)),
            ]
            decision = state.monitor.evaluate(
                hand_detected=True,
                predicted_label="up",
                confidence=low_score,
                timestamp=now,
            )
        elif simulate_label and simulate_label.strip():
            sim_cls = simulate_label.strip()
            if not rois:
                rois = ((width // 4, height // 5, width // 2, int(height * 0.6)),)
            alt_cls = "danger" if sim_cls != "danger" else "out_of_air"
            top_predictions = [
                TopPredictionItem(label=sim_cls, confidence=0.93),
                TopPredictionItem(label=alt_cls, confidence=0.05),
                TopPredictionItem(label="end_comm", confidence=0.02),
            ]
            decision = state.monitor.evaluate(
                hand_detected=True,
                predicted_label=sim_cls,
                confidence=0.93,
                timestamp=now,
            )
        elif state.classifier is not None and len(rois) > 0:
            preds = state.classifier.predict_topk_bgr(processed_bgr, rois=rois, k=3)
            top_predictions = [
                TopPredictionItem(label=item.label, confidence=round(item.confidence, 4))
                for item in preds
            ]
            decision = state.monitor.evaluate(
                hand_detected=True,
                predicted_label=preds[0].label,
                confidence=preds[0].confidence,
                timestamp=now,
            )
        else:
            rois = () if state.classifier is not None else rois
            decision = state.monitor.evaluate(
                hand_detected=False,
                predicted_label=None,
                confidence=None,
                timestamp=now,
            )

        record = DetectionRecord(
            timestamp=decision.timestamp,
            status=decision.status,
            label=decision.label,
            confidence=decision.confidence,
            is_priority=decision.is_priority,
            trigger_alert=decision.trigger_alert,
            message=decision.message,
            disclaimer=decision.disclaimer,
            source=source,
        )

        should_persist = decision.should_log
        if (
            not should_persist
            and decision.status == DetectionStatus.UNKNOWN_GESTURE
            and decision.confidence is not None
        ):
            cooldown = state.config.monitor.alert_cooldown_seconds
            if state._last_unknown_log_ts is None or (now - state._last_unknown_log_ts) >= cooldown:
                should_persist = True
                state._last_unknown_log_ts = now

        if should_persist:
            record = state.history.add(record)

        comparison_b64: str | None = None
        if include_comparison:
            compared = build_comparison_frame(frame_bgr, processed_bgr)
            ok, encoded = cv2.imencode(".png", compared)
            if ok:
                comparison_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")

        preprocessed_b64: str | None = None
        if include_preprocessed:
            ok_jpg, enc_jpg = cv2.imencode(
                ".jpg",
                processed_bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), 85],
            )
            if ok_jpg:
                preprocessed_b64 = base64.b64encode(enc_jpg.tobytes()).decode("ascii")

        orig_stats: LuminanceStatsSchema | None = None
        proc_stats: LuminanceStatsSchema | None = None
        raw_confidence: float | None = None
        if include_stats:
            orig_stats = _to_stats_schema(compute_luminance_stats(frame_bgr))
            proc_stats = _to_stats_schema(compute_luminance_stats(processed_bgr))
            if not preprocessing_applied:
                raw_confidence = record.confidence
            elif state.classifier is not None and len(rois) > 0 and not simulate_label:
                raw_pred = state.classifier.predict_bgr(frame_bgr, rois=rois)
                raw_confidence = round(raw_pred.confidence, 4)
            else:
                raw_confidence = record.confidence

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return FrameAnalysisResponse(
            detection=record,
            preprocessing_applied=preprocessing_applied,
            model_loaded=state.classifier is not None,
            model_name="MobileNetV3-Small" if state.classifier is not None else None,
            frame_width=int(width),
            frame_height=int(height),
            raw_confidence=raw_confidence,
            bboxes=list(rois) if decision.status != DetectionStatus.NO_HAND else [],
            top_predictions=top_predictions,
            latency_ms=latency_ms,
            comparison_png_base64=comparison_b64,
            preprocessed_jpeg_base64=preprocessed_b64,
            original_stats=orig_stats,
            preprocessed_stats=proc_stats,
        )

    return app


app = create_app()
