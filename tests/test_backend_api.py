"""API and persistence tests for the DiveSign FastAPI backend."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.history import DetectionHistoryStore
from backend.app.main import create_app
from backend.app.schemas import DetectionRecord
from ml.monitor import DetectionStatus


def test_history_store_add_filter_and_export(tmp_path: Path) -> None:
    store = DetectionHistoryStore(tmp_path / "history.db")
    store.add(
        DetectionRecord(
            timestamp=1.0,
            status=DetectionStatus.NORMAL_GESTURE,
            label="up",
            confidence=0.91,
            is_priority=False,
            trigger_alert=False,
            message="Gesture recognized: up",
        )
    )
    store.add(
        DetectionRecord(
            timestamp=2.0,
            status=DetectionStatus.PRIORITY_ALERT,
            label="out_of_air",
            confidence=0.94,
            is_priority=True,
            trigger_alert=True,
            message="Priority gesture detected: out_of_air",
            disclaimer="Visual gesture alert only",
        )
    )

    assert store.count() == 2
    priority_rows = store.list_records(priority_only=True)
    assert len(priority_rows) == 1
    assert priority_rows[0].label == "out_of_air"

    csv_text = store.export_csv(priority_only=True)
    assert "out_of_air" in csv_text
    assert "up" not in csv_text


def test_backend_health_config_and_predict_frame(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api.db")
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    cfg_resp = client.put(
        "/config",
        json={
            "preprocess": {
                "apply_white_balance": True,
                "apply_clahe": True,
                "clahe_clip_limit": 2.5,
            },
            "monitor": {
                "confidence_threshold": 0.7,
                "consecutive_frames_required": 2,
                "alert_cooldown_seconds": 4.0,
            },
        },
    )
    assert cfg_resp.status_code == 200
    assert cfg_resp.json()["preprocess"]["clahe_clip_limit"] == 2.5

    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", img)
    assert ok

    pred_resp = client.post(
        "/predict/frame?include_comparison=true",
        files={"file": ("frame.png", encoded.tobytes(), "image/png")},
    )
    assert pred_resp.status_code == 200
    payload = pred_resp.json()
    assert payload["preprocessing_applied"] is True
    assert payload["detection"]["status"] == DetectionStatus.NO_HAND.value
    assert payload["comparison_png_base64"] is not None

    bad_resp = client.post(
        "/predict/frame",
        files={"file": ("bad.png", b"not-an-image", "image/png")},
    )
    assert bad_resp.status_code == 400


def test_history_store_migrates_legacy_db_without_source_column(tmp_path: Path) -> None:
    import sqlite3

    legacy_db = tmp_path / "legacy_history.db"
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            """
            CREATE TABLE detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                status TEXT NOT NULL,
                label TEXT,
                confidence REAL,
                is_priority INTEGER NOT NULL,
                trigger_alert INTEGER NOT NULL,
                message TEXT NOT NULL,
                disclaimer TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO detections (
                timestamp, status, label, confidence,
                is_priority, trigger_alert, message, disclaimer
            ) VALUES (1.0, 'normal_gesture', 'up', 0.91, 0, 0, 'Gesture recognized: up', NULL)
            """
        )
        conn.commit()

    store = DetectionHistoryStore(legacy_db)
    assert store.count() == 1
    existing = store.list_records()
    assert existing[0].label == "up"
    assert existing[0].source is None

    store.add(
        DetectionRecord(
            timestamp=2.0,
            status=DetectionStatus.NORMAL_GESTURE,
            label="photo",
            confidence=0.89,
            is_priority=False,
            trigger_alert=False,
            message="Gesture recognized: photo",
            source="dive_sesi_03.mp4",
        )
    )
    store.add(
        DetectionRecord(
            timestamp=3.0,
            status=DetectionStatus.UNKNOWN_GESTURE,
            label=None,
            confidence=0.42,
            is_priority=False,
            trigger_alert=False,
            message="Gesture unknown or below confidence threshold.",
            source="dive_sesi_03.mp4",
        )
    )

    low_conf = store.list_records(status=DetectionStatus.UNKNOWN_GESTURE)
    assert len(low_conf) == 1
    assert low_conf[0].confidence == 0.42
    assert low_conf[0].source == "dive_sesi_03.mp4"

    searched = store.list_records(search="dive_sesi_03")
    assert len(searched) == 2

    csv_out = store.export_csv()
    assert "dive_sesi_03.mp4" in csv_out

    store.clear()
    assert store.count() == 0


def test_predict_frame_returns_roi_topk_stats_and_respects_blank_no_hand(tmp_path: Path) -> None:
    from ml.classifier import GestureClassifier, build_mobilenet_v3_classifier

    class_names = ["boat", "down", "photo", "up"]
    model = build_mobilenet_v3_classifier(num_classes=len(class_names), pretrained=False)
    clf = GestureClassifier(model=model, class_names=class_names, device="cpu", image_size=96)
    ckpt_path = tmp_path / "test_model.pt"
    clf.save_checkpoint(ckpt_path, image_size=96)

    app = create_app(db_path=tmp_path / "api_roi.db", checkpoint_path=ckpt_path)
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["model_loaded"] is True
    assert health["model_name"] == "MobileNetV3-Small"
    assert "up" in health["supported_classes"]

    # Blank uniform frame must still yield NO_HAND even when classifier is loaded
    blank = np.full((64, 64, 3), 120, dtype=np.uint8)
    ok_blank, enc_blank = cv2.imencode(".png", blank)
    assert ok_blank
    blank_resp = client.post(
        "/predict/frame",
        files={"file": ("blank.png", enc_blank.tobytes(), "image/png")},
    )
    assert blank_resp.status_code == 200
    assert blank_resp.json()["detection"]["status"] == DetectionStatus.NO_HAND.value
    assert blank_resp.json()["bboxes"] == []

    # Salient hand frame returns ROI bounding box, top-k, preprocessed frame, and luminance stats
    hand_frame = np.zeros((160, 200, 3), dtype=np.uint8)
    hand_frame[:, :] = (140, 110, 30)
    hand_frame[40:120, 60:130] = (95, 145, 205)
    ok_hand, enc_hand = cv2.imencode(".png", hand_frame)
    assert ok_hand

    hand_resp = client.post(
        "/predict/frame?include_preprocessed=true&include_stats=true&source=test_clip.mp4",
        files={"file": ("hand.png", enc_hand.tobytes(), "image/png")},
    )
    assert hand_resp.status_code == 200
    body = hand_resp.json()
    assert len(body["bboxes"]) >= 1
    assert len(body["top_predictions"]) == 3
    assert body["frame_width"] == 200
    assert body["frame_height"] == 160
    assert body["raw_confidence"] is not None
    assert 0.0 <= body["raw_confidence"] <= 1.0
    assert body["preprocessed_jpeg_base64"] is not None
    assert len(body["original_stats"]["histogram"]) == 12
    assert len(body["preprocessed_stats"]["histogram"]) == 12
    assert body["latency_ms"] >= 0.0


def test_runtime_priority_classes_samples_and_emergency_simulation(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api_prio.db", auto_load_default_checkpoint=False)
    client = TestClient(app)

    cfg_resp = client.put(
        "/config",
        json={
            "preprocess": {
                "apply_white_balance": True,
                "apply_clahe": True,
                "clahe_clip_limit": 2.0,
            },
            "monitor": {
                "confidence_threshold": 0.65,
                "consecutive_frames_required": 2,
                "alert_cooldown_seconds": 5.0,
                "priority_classes": ["distress", "out_of_air", "danger", "end_comm"],
            },
        },
    )
    assert cfg_resp.status_code == 200
    assert "end_comm" in cfg_resp.json()["monitor"]["priority_classes"]

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :] = (130, 100, 30)
    frame[30:90, 50:110] = (90, 140, 200)
    ok, encoded = cv2.imencode(".png", frame)
    assert ok

    r1 = client.post(
        "/predict/frame?simulate_label=out_of_air&source=simulasi_darurat",
        files={"file": ("f1.png", encoded.tobytes(), "image/png")},
    )
    assert r1.status_code == 200
    assert r1.json()["detection"]["status"] == DetectionStatus.PRIORITY_ALERT.value
    assert r1.json()["detection"]["trigger_alert"] is False

    r2 = client.post(
        "/predict/frame?simulate_label=out_of_air&source=simulasi_darurat",
        files={"file": ("f2.png", encoded.tobytes(), "image/png")},
    )
    assert r2.status_code == 200
    d2 = r2.json()["detection"]
    assert d2["status"] == DetectionStatus.PRIORITY_ALERT.value
    assert d2["trigger_alert"] is True
    assert d2["disclaimer"] is not None

    prio_hist = client.get("/history?priority_only=true").json()
    assert len(prio_hist) == 1
    assert prio_hist[0]["label"] == "out_of_air"
    assert prio_hist[0]["source"] == "simulasi_darurat"

    assert client.post("/monitor/reset").status_code == 200

    # Custom CADDY class 'end_comm' configured in priority_classes must trigger priority_alert
    ec1 = client.post(
        "/predict/frame?simulate_label=end_comm&source=caddy_custom_prio",
        files={"file": ("e1.png", encoded.tobytes(), "image/png")},
    )
    assert ec1.json()["detection"]["status"] == DetectionStatus.PRIORITY_ALERT.value
    assert ec1.json()["detection"]["trigger_alert"] is False

    ec2 = client.post(
        "/predict/frame?simulate_label=end_comm&source=caddy_custom_prio",
        files={"file": ("e2.png", encoded.tobytes(), "image/png")},
    )
    assert ec2.json()["detection"]["status"] == DetectionStatus.PRIORITY_ALERT.value
    assert ec2.json()["detection"]["trigger_alert"] is True

    # Explicitly empty priority_classes=[] must disable priority alerts rather than reverting
    empty_cfg = client.put(
        "/config",
        json={
            "preprocess": {
                "apply_white_balance": True,
                "apply_clahe": True,
                "clahe_clip_limit": 2.0,
            },
            "monitor": {
                "confidence_threshold": 0.65,
                "consecutive_frames_required": 2,
                "alert_cooldown_seconds": 5.0,
                "priority_classes": [],
            },
        },
    )
    assert empty_cfg.status_code == 200
    assert empty_cfg.json()["monitor"]["priority_classes"] == []

    no_prio = client.post(
        "/predict/frame?simulate_label=out_of_air&source=disabled_prio",
        files={"file": ("np.png", encoded.tobytes(), "image/png")},
    )
    assert no_prio.json()["detection"]["status"] == DetectionStatus.NORMAL_GESTURE.value
    assert no_prio.json()["detection"]["is_priority"] is False

    samples_resp = client.get("/samples")
    assert samples_resp.status_code == 200
    samples = samples_resp.json()
    assert len(samples) >= 3
    first_id = samples[0]["id"]
    frame_resp = client.get(f"/samples/{first_id}/frame")
    assert frame_resp.status_code == 200
    assert len(frame_resp.content) > 50

    assert client.delete("/history").status_code == 200
    assert client.get("/history").json() == []
