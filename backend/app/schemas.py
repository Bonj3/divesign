"""Pydantic schemas for the DiveSign FastAPI service."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ml.monitor import DEFAULT_PRIORITY_CLASSES, DetectionStatus


class PreprocessSettings(BaseModel):
    """Underwater image preprocessing configuration exposed to the dashboard."""

    apply_white_balance: bool = True
    apply_clahe: bool = True
    clahe_clip_limit: float = Field(default=2.0, ge=0.5, le=10.0)


class MonitorSettings(BaseModel):
    """Priority monitoring and alert suppression settings."""

    confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    consecutive_frames_required: int = Field(default=3, ge=1, le=30)
    alert_cooldown_seconds: float = Field(default=5.0, ge=0.0, le=300.0)
    priority_classes: list[str] = Field(default_factory=lambda: sorted(DEFAULT_PRIORITY_CLASSES))


class RuntimeConfig(BaseModel):
    """Combined runtime configuration for preprocessing and monitoring."""

    preprocess: PreprocessSettings = Field(default_factory=PreprocessSettings)
    monitor: MonitorSettings = Field(default_factory=MonitorSettings)


class TopPredictionItem(BaseModel):
    """Class probability entry for top-k gesture recognition breakdowns."""

    label: str
    confidence: float


class LuminanceStatsSchema(BaseModel):
    """Normalized luminance histogram and dynamic contrast metrics for UI inspection."""

    histogram: list[float]
    contrast_span: float
    spread_label: str
    mean_luminance: float


class DetectionRecord(BaseModel):
    """Persisted or live gesture detection entry."""

    id: int | None = None
    timestamp: float
    status: DetectionStatus
    label: str | None = None
    confidence: float | None = None
    is_priority: bool = False
    trigger_alert: bool = False
    message: str
    disclaimer: str | None = None
    source: str | None = None


class FrameAnalysisResponse(BaseModel):
    """Response returned for a single analyzed frame."""

    detection: DetectionRecord
    preprocessing_applied: bool
    model_loaded: bool
    model_name: str | None = None
    frame_width: int = 0
    frame_height: int = 0
    raw_confidence: float | None = None
    bboxes: list[tuple[int, int, int, int]] = Field(default_factory=list)
    top_predictions: list[TopPredictionItem] = Field(default_factory=list)
    latency_ms: float = 0.0
    comparison_png_base64: str | None = None
    preprocessed_jpeg_base64: str | None = None
    original_stats: LuminanceStatsSchema | None = None
    preprocessed_stats: LuminanceStatsSchema | None = None


class HealthResponse(BaseModel):
    """Service health and readiness payload."""

    status: str
    model_loaded: bool
    history_count: int
    model_name: str | None = None
    supported_classes: list[str] = Field(default_factory=list)


class SampleFrameItem(BaseModel):
    """Built-in underwater or simulation test frame descriptor."""

    id: str
    title: str
    category: str
    expected_label: str | None = None
    source_name: str
    simulate_label: str | None = None
    rois: list[tuple[int, int, int, int]] = Field(default_factory=list)
