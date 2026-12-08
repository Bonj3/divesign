"""Unit tests for DiveSign priority monitor, classifier wrapper, and evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.evaluate import benchmark_latency_ms, compute_classification_metrics
from ml.monitor import DetectionStatus, MonitorConfig, PriorityMonitor


def test_monitor_distinguishes_no_hand_and_unknown_gesture() -> None:
    monitor = PriorityMonitor(MonitorConfig(confidence_threshold=0.7))

    no_hand = monitor.evaluate(
        hand_detected=False,
        predicted_label="up",
        confidence=0.95,
        timestamp=1.0,
    )
    assert no_hand.status == DetectionStatus.NO_HAND
    assert no_hand.trigger_alert is False

    unknown = monitor.evaluate(
        hand_detected=True,
        predicted_label="up",
        confidence=0.45,
        timestamp=2.0,
    )
    assert unknown.status == DetectionStatus.UNKNOWN_GESTURE
    assert unknown.label is None
    assert unknown.trigger_alert is False


def test_monitor_priority_smoothing_and_cooldown() -> None:
    monitor = PriorityMonitor(
        MonitorConfig(
            confidence_threshold=0.6,
            consecutive_frames_required=2,
            alert_cooldown_seconds=5.0,
        )
    )

    first = monitor.evaluate(
        hand_detected=True,
        predicted_label="out_of_air",
        confidence=0.88,
        timestamp=10.0,
    )
    assert first.status == DetectionStatus.PRIORITY_ALERT
    assert first.trigger_alert is False

    second = monitor.evaluate(
        hand_detected=True,
        predicted_label="out_of_air",
        confidence=0.91,
        timestamp=10.2,
    )
    assert second.status == DetectionStatus.PRIORITY_ALERT
    assert second.trigger_alert is True
    assert second.should_log is True
    assert second.disclaimer is not None

    suppressed = monitor.evaluate(
        hand_detected=True,
        predicted_label="out_of_air",
        confidence=0.92,
        timestamp=12.0,
    )
    assert suppressed.trigger_alert is False

    re_alert = monitor.evaluate(
        hand_detected=True,
        predicted_label="out_of_air",
        confidence=0.90,
        timestamp=16.0,
    )
    assert re_alert.trigger_alert is True


def test_compute_classification_metrics_and_latency() -> None:
    report = compute_classification_metrics(
        y_true=["up", "up", "out_of_air", "out_of_air"],
        y_pred=["up", "down", "out_of_air", "out_of_air"],
        labels=["up", "down", "out_of_air"],
    )
    assert report.accuracy == pytest.approx(0.75)
    assert report.priority_recall["out_of_air"] == pytest.approx(1.0)

    stats = benchmark_latency_ms(lambda: 1 + 1, iterations=5, warmup=1)
    assert stats["avg_ms"] >= 0.0
    assert stats["fps"] >= 0.0


def test_classifier_checkpoint_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from ml.classifier import GestureClassifier, build_mobilenet_v3_classifier

    class_names = ["up", "down", "out_of_air"]
    model = build_mobilenet_v3_classifier(num_classes=len(class_names), pretrained=False)
    clf = GestureClassifier(model=model, class_names=class_names, device="cpu", image_size=128)

    ckpt_path = tmp_path / "gesture.pt"
    clf.save_checkpoint(ckpt_path, image_size=128)
    loaded = GestureClassifier.from_checkpoint(ckpt_path, device="cpu")

    dummy_bgr = np.zeros((160, 160, 3), dtype=np.uint8)
    pred = loaded.predict_bgr(dummy_bgr, rois=((20, 20, 80, 80),))
    assert pred.label in class_names
    assert 0.0 <= pred.confidence <= 1.0


def test_classifier_predict_topk_sorted_probabilities() -> None:
    pytest.importorskip("torch")
    from ml.classifier import GestureClassifier, build_mobilenet_v3_classifier

    class_names = ["up", "down", "photo", "boat"]
    model = build_mobilenet_v3_classifier(num_classes=len(class_names), pretrained=False)
    clf = GestureClassifier(model=model, class_names=class_names, device="cpu", image_size=96)

    dummy_bgr = np.full((120, 120, 3), 80, dtype=np.uint8)
    topk = clf.predict_topk_bgr(dummy_bgr, k=3)
    assert len(topk) == 3
    assert topk[0].confidence >= topk[1].confidence >= topk[2].confidence
    assert all(0.0 <= item.confidence <= 1.0 for item in topk)
    assert clf.predict_bgr(dummy_bgr).label == topk[0].label


def test_train_baseline_model_runs_on_mini_dataset(tmp_path: Path) -> None:
    import csv

    import cv2

    from ml.classifier import GestureClassifier
    from ml.train import train_baseline_model

    scenarios = [
        ("biograd-A", "up"),
        ("biograd-A", "down"),
        ("brodarski-C", "up"),
        ("brodarski-C", "down"),
        ("genova-A", "up"),
        ("genova-A", "down"),
    ]
    csv_path = tmp_path / "CADDY_gestures_sample_dataset_v2.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "index",
                "scenario",
                "stereo left",
                "stereo right",
                "label name",
                "label id",
                "roi left",
                "roi right",
                "synthetic",
            ]
        )
        for idx, (scenario, label) in enumerate(scenarios):
            raw_dir = tmp_path / scenario / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            img = np.full((80, 80, 3), 60 + idx * 15, dtype=np.uint8)
            img_file = raw_dir / f"{idx}_left.png"
            cv2.imwrite(str(img_file), img)
            writer.writerow(
                [
                    str(idx),
                    scenario,
                    f"/{scenario}/raw/{idx}_left.png",
                    f"/{scenario}/raw/{idx}_right.png",
                    label,
                    "0",
                    "[10,10,50,50]",
                    "",
                    "0",
                ]
            )

    ckpt_path = tmp_path / "checkpoints" / "mini.pt"
    report_path = tmp_path / "docs" / "eval.md"
    summary = train_baseline_model(
        dataset_dir=tmp_path,
        checkpoint_path=ckpt_path,
        report_path=report_path,
        epochs=1,
        batch_size=2,
        image_size=64,
        pretrained=False,
        device="cpu",
    )
    assert ckpt_path.exists()
    assert report_path.exists()
    assert summary["num_classes"] == 2
    loaded = GestureClassifier.from_checkpoint(ckpt_path, device="cpu")
    assert set(loaded.class_names) == {"down", "up"}
