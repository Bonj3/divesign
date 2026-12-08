"""Unit and integration tests for DiveSign ML dataset and preprocessing."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from ml.dataset import (
    CaddyGestureDataset,
    CaddySample,
    crop_union_roi,
    load_caddy_records,
    parse_roi_boxes,
    split_by_scenario,
    summarize_samples,
)
from ml.preprocess import (
    PreprocessConfig,
    apply_clahe_lab,
    build_comparison_frame,
    gray_world_white_balance,
    preprocess_frame,
)

TOY_DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset" / "caddy_toy"


def test_parse_roi_boxes_variants() -> None:
    assert parse_roi_boxes("") == ()
    assert parse_roi_boxes("[]") == ()
    assert parse_roi_boxes("[388,202,99,144]") == ((388, 202, 99, 144),)
    assert parse_roi_boxes("[473,201,107,115;296,214,83,100]") == (
        (473, 201, 107, 115),
        (296, 214, 83, 100),
    )
    with pytest.raises(ValueError, match=r"Expected 4 ROI coordinates"):
        parse_roi_boxes("[1,2,3]")


def test_load_caddy_records_filters_missing_and_derives_canonical_ids(tmp_path: Path) -> None:
    img_dir = tmp_path / "biograd-A" / "raw"
    img_dir.mkdir(parents=True)
    left_img = img_dir / "a_left.jpg"
    right_img = img_dir / "a_right.jpg"
    left_img.write_bytes(b"fake-jpg")
    right_img.write_bytes(b"fake-jpg")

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
        # Valid stereo row; right camera has empty ROI
        writer.writerow(
            [
                "0",
                "biograd-A",
                "/biograd-A/raw/a_left.jpg",
                "/biograd-A/raw/a_right.jpg",
                "start_comm",
                "99",
                "[10,20,30,40]",
                "",
                "1",
            ]
        )
        # Missing files on disk should be skipped
        writer.writerow(
            [
                "1",
                "genova-A",
                "/genova-A/raw/missing_left.jpg",
                "/genova-A/raw/missing_right.jpg",
                "end_comm",
                "1",
                "[10,20,30,40]",
                "[15,20,30,40]",
                "0",
            ]
        )

    samples, label_map = load_caddy_records(tmp_path)
    assert len(samples) == 1
    assert samples[0].camera == "left"
    assert samples[0].label_name == "start_comm"
    assert label_map == {"start_comm": 0}
    assert samples[0].label_id == 0


def test_split_by_scenario_is_disjoint() -> None:
    samples = [
        CaddySample(0, "biograd-A", "left", Path("a.jpg"), "up", 0, ((0, 0, 10, 10),), False),
        CaddySample(1, "brodarski-C", "left", Path("b.jpg"), "down", 1, ((0, 0, 10, 10),), False),
        CaddySample(2, "genova-A", "left", Path("c.jpg"), "up", 0, ((0, 0, 10, 10),), False),
    ]
    splits = split_by_scenario(samples)
    assert [s.scenario for s in splits["train"]] == ["biograd-A"]
    assert [s.scenario for s in splits["val"]] == ["brodarski-C"]
    assert [s.scenario for s in splits["test"]] == ["genova-A"]


def test_preprocess_and_crop_shapes() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :, 0] = 180  # strong blue cast
    frame[:, :, 1] = 110
    frame[:, :, 2] = 40

    balanced = gray_world_white_balance(frame)
    enhanced = apply_clahe_lab(balanced)
    processed = preprocess_frame(frame, PreprocessConfig())
    compared = build_comparison_frame(frame, processed)

    assert balanced.shape == frame.shape and balanced.dtype == np.uint8
    assert enhanced.shape == frame.shape and enhanced.dtype == np.uint8
    assert processed.shape == frame.shape and processed.dtype == np.uint8
    assert compared.shape == (120, 320, 3)

    cropped = crop_union_roi(frame, ((20, 30, 40, 20), (50, 25, 30, 35)), padding_ratio=0.0)
    assert cropped.shape == (35, 60, 3)


@pytest.mark.skipif(not TOY_DATASET_DIR.exists(), reason="CADDY toy dataset not installed")
def test_caddy_toy_dataset_integration() -> None:
    samples, label_map = load_caddy_records(TOY_DATASET_DIR)
    # 850 stereo rows -> 1700 camera views minus 10 single-camera-empty-ROI views = 1690
    assert len(samples) == 1690
    assert len(label_map) == 15

    splits = split_by_scenario(samples)
    assert len(splits["train"]) > 0
    assert len(splits["val"]) > 0
    assert len(splits["test"]) > 0

    summary = summarize_samples(samples)
    assert summary["num_classes"] == 15

    ds = CaddyGestureDataset(samples[:4], crop_to_roi=True, preprocessor=preprocess_frame)
    img, label_id = ds[0]
    assert img.size[0] > 0 and img.size[1] > 0
    assert 0 <= label_id < 15


def test_detect_hand_rois_empty_on_uniform_and_tiny_frames() -> None:
    from ml.hand_detector import detect_hand_rois

    uniform = np.full((64, 64, 3), 120, dtype=np.uint8)
    tiny = np.zeros((2, 2, 3), dtype=np.uint8)
    assert detect_hand_rois(uniform) == ()
    assert detect_hand_rois(tiny) == ()


def test_detect_hand_rois_finds_salient_hand_region() -> None:
    from ml.hand_detector import detect_hand_rois

    frame = np.zeros((160, 200, 3), dtype=np.uint8)
    frame[:, :] = (140, 110, 30)  # BGR blue-green underwater background
    frame[40:120, 60:130] = (95, 145, 205)  # Warm skin/glove foreground patch

    boxes = detect_hand_rois(frame)
    assert len(boxes) >= 1
    x, y, w, h = boxes[0]
    assert x < 100 and (x + w) > 90
    assert y < 90 and (y + h) > 70


def test_compute_luminance_stats_quantifies_clahe_expansion() -> None:
    from ml.preprocess import compute_luminance_stats

    low_contrast = np.zeros((120, 160, 3), dtype=np.uint8)
    low_contrast[:, :] = (135, 115, 55)
    low_contrast[30:90, 40:120] = (150, 130, 70)

    raw_stats = compute_luminance_stats(low_contrast, bins=12)
    proc_stats = compute_luminance_stats(preprocess_frame(low_contrast), bins=12)

    assert len(raw_stats.histogram) == 12
    assert sum(raw_stats.histogram) == pytest.approx(1.0, abs=1e-4)
    assert raw_stats.spread_label == "narrow"
    assert proc_stats.contrast_span > raw_stats.contrast_span
