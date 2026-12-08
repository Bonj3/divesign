"""Priority monitoring logic, confidence gating, and alert cooldown rules."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum


class DetectionStatus(StrEnum):
    """Explicit DiveSign monitoring states defined in proposal Section F.6."""

    NO_HAND = "no_hand"
    UNKNOWN_GESTURE = "unknown_gesture"
    NORMAL_GESTURE = "normal_gesture"
    PRIORITY_ALERT = "priority_alert"


DEFAULT_PRIORITY_CLASSES: frozenset[str] = frozenset({"distress", "out_of_air", "danger"})

PRIORITY_DISCLAIMER = (
    "Visual gesture alert only; DiveSign does not measure remaining tank air directly."
)


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    """Configuration for gesture confidence gating and repeat-alert suppression."""

    confidence_threshold: float = 0.65
    priority_classes: frozenset[str] = DEFAULT_PRIORITY_CLASSES
    consecutive_frames_required: int = 3
    alert_cooldown_seconds: float = 5.0


@dataclass(frozen=True, slots=True)
class MonitorDecision:
    """Evaluated monitoring output for a single processed frame."""

    timestamp: float
    status: DetectionStatus
    label: str | None
    confidence: float | None
    is_priority: bool
    trigger_alert: bool
    should_log: bool
    message: str
    disclaimer: str | None = None


class PriorityMonitor:
    """Stateful evaluator that enforces confidence thresholds, smoothing, and cooldowns."""

    def __init__(self, config: MonitorConfig | None = None) -> None:
        self.config = config or MonitorConfig()
        if not 0.0 <= self.config.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")
        if self.config.consecutive_frames_required < 1:
            raise ValueError("consecutive_frames_required must be >= 1")
        if self.config.alert_cooldown_seconds < 0.0:
            raise ValueError("alert_cooldown_seconds must be >= 0.0")

        self._recent_labels: deque[str | None] = deque(
            maxlen=self.config.consecutive_frames_required
        )
        self._last_alert_time: dict[str, float] = {}
        self._last_logged: tuple[str, DetectionStatus, float] | None = None

    def reset(self) -> None:
        """Clear temporal smoothing history and cooldown timers."""
        self._recent_labels.clear()
        self._last_alert_time.clear()
        self._last_logged = None

    def evaluate(
        self,
        *,
        hand_detected: bool,
        predicted_label: str | None,
        confidence: float | None,
        timestamp: float,
    ) -> MonitorDecision:
        """Evaluate one frame's detection and classification result."""
        if not hand_detected:
            self._recent_labels.append(None)
            return MonitorDecision(
                timestamp=timestamp,
                status=DetectionStatus.NO_HAND,
                label=None,
                confidence=None,
                is_priority=False,
                trigger_alert=False,
                should_log=False,
                message="No hand detected in frame.",
            )

        if (
            predicted_label is None
            or confidence is None
            or confidence < self.config.confidence_threshold
        ):
            self._recent_labels.append(None)
            return MonitorDecision(
                timestamp=timestamp,
                status=DetectionStatus.UNKNOWN_GESTURE,
                label=None,
                confidence=confidence,
                is_priority=False,
                trigger_alert=False,
                should_log=False,
                message="Gesture unknown or below confidence threshold.",
            )

        self._recent_labels.append(predicted_label)
        is_priority = predicted_label in self.config.priority_classes

        if is_priority:
            is_stable = len(self._recent_labels) == self.config.consecutive_frames_required and all(
                item == predicted_label for item in self._recent_labels
            )
            last_alert = self._last_alert_time.get(predicted_label)
            cooldown_elapsed = (
                last_alert is None or (timestamp - last_alert) >= self.config.alert_cooldown_seconds
            )
            trigger_alert = is_stable and cooldown_elapsed
            if trigger_alert:
                self._last_alert_time[predicted_label] = timestamp

            return MonitorDecision(
                timestamp=timestamp,
                status=DetectionStatus.PRIORITY_ALERT,
                label=predicted_label,
                confidence=confidence,
                is_priority=True,
                trigger_alert=trigger_alert,
                should_log=trigger_alert,
                message=(
                    f"Priority gesture detected: {predicted_label}"
                    if trigger_alert
                    else f"Priority gesture active (cooldown/smoothing): {predicted_label}"
                ),
                disclaimer=PRIORITY_DISCLAIMER,
            )

        should_log = (
            self._last_logged is None
            or self._last_logged[0] != predicted_label
            or self._last_logged[1] != DetectionStatus.NORMAL_GESTURE
            or (timestamp - self._last_logged[2]) >= self.config.alert_cooldown_seconds
        )
        if should_log:
            self._last_logged = (predicted_label, DetectionStatus.NORMAL_GESTURE, timestamp)

        return MonitorDecision(
            timestamp=timestamp,
            status=DetectionStatus.NORMAL_GESTURE,
            label=predicted_label,
            confidence=confidence,
            is_priority=False,
            trigger_alert=False,
            should_log=should_log,
            message=f"Gesture recognized: {predicted_label}",
        )


def summarize_priority_classes(counts: Mapping[str, int]) -> dict[str, int]:
    """Extract counts for configured priority gesture classes."""
    return {cls: counts.get(cls, 0) for cls in sorted(DEFAULT_PRIORITY_CLASSES)}
