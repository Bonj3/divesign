"""Evaluation metrics and latency reporting aligned with proposal Table 7."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    """Precision, recall, F1-score, and support for a single gesture class."""

    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Aggregate classification and per-class evaluation summary."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class: tuple[ClassMetrics, ...]
    priority_recall: dict[str, float]


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    priority_classes: Sequence[str] = ("distress", "out_of_air"),
) -> EvaluationReport:
    """Compute accuracy, macro averages, per-class metrics, and priority recall."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("y_true cannot be empty")

    label_list = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=label_list,
        zero_division=0,
    )

    per_class = tuple(
        ClassMetrics(
            label=label,
            precision=float(p),
            recall=float(r),
            f1=float(f1),
            support=int(s),
        )
        for label, p, r, f1, s in zip(label_list, precisions, recalls, f1s, supports, strict=True)
    )

    present_mask = [idx for idx, m in enumerate(per_class) if m.support > 0]
    if present_mask:
        macro_p = sum(per_class[i].precision for i in present_mask) / len(present_mask)
        macro_r = sum(per_class[i].recall for i in present_mask) / len(present_mask)
        macro_f1 = sum(per_class[i].f1 for i in present_mask) / len(present_mask)
    else:
        macro_p = macro_r = macro_f1 = 0.0

    recall_lookup = {m.label: m.recall for m in per_class}
    priority_recall = {cls: recall_lookup[cls] for cls in priority_classes if cls in recall_lookup}

    return EvaluationReport(
        accuracy=acc,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        per_class=per_class,
        priority_recall=priority_recall,
    )


def benchmark_latency_ms(
    fn: Callable[[], object],
    *,
    iterations: int = 20,
    warmup: int = 3,
) -> dict[str, float]:
    """Measure average per-call latency in milliseconds and effective FPS."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    for _ in range(max(0, warmup)):
        fn()

    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    elapsed = time.perf_counter() - start
    avg_ms = (elapsed / iterations) * 1000.0
    fps = (iterations / elapsed) if elapsed > 0 else 0.0
    return {"avg_ms": avg_ms, "fps": fps}
