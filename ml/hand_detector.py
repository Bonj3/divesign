"""Underwater hand region-of-interest (ROI) detection using OpenCV."""

from __future__ import annotations

import cv2
import numpy as np

from ml.preprocess import gray_world_white_balance


def _merge_overlapping_boxes(
    boxes: list[tuple[int, int, int, int]],
    iou_threshold: float = 0.25,
) -> list[tuple[int, int, int, int]]:
    """Merge overlapping or nested bounding boxes sorted by descending area."""
    ordered = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    merged: list[tuple[int, int, int, int]] = []

    for candidate in ordered:
        cx1, cy1, cw, ch = candidate
        cx2, cy2 = cx1 + cw, cy1 + ch
        absorbed = False
        for idx, existing in enumerate(merged):
            ex1, ey1, ew, eh = existing
            ex2, ey2 = ex1 + ew, ey1 + eh

            ix1, iy1 = max(cx1, ex1), max(cy1, ey1)
            ix2, iy2 = min(cx2, ex2), min(cy2, ey2)
            inter_w = max(0, ix2 - ix1)
            inter_h = max(0, iy2 - iy1)
            inter_area = inter_w * inter_h
            if inter_area == 0:
                continue

            min_area = max(1, min(cw * ch, ew * eh))
            union_area = max(1, cw * ch + ew * eh - inter_area)
            if (inter_area / union_area) >= iou_threshold or (inter_area / min_area) >= 0.6:
                nx1, ny1 = min(cx1, ex1), min(cy1, ey1)
                nx2, ny2 = max(cx2, ex2), max(cy2, ey2)
                merged[idx] = (nx1, ny1, nx2 - nx1, ny2 - ny1)
                absorbed = True
                break
        if not absorbed:
            merged.append(candidate)

    return sorted(merged, key=lambda b: b[2] * b[3], reverse=True)


def detect_hand_rois(
    bgr: np.ndarray,
    *,
    min_area_ratio: float = 0.008,
    max_area_ratio: float = 0.85,
    max_rois: int = 2,
) -> tuple[tuple[int, int, int, int], ...]:
    """Detect salient bare or gloved diver hand bounding boxes ``(x, y, w, h)``.

    Returns an empty tuple when the frame is blank, uniform, too small, or contains
    no foreground region matching underwater-compensated skin or foreground salience.
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        return ()

    height, width = bgr.shape[:2]
    if height < 16 or width < 16 or max_rois < 1:
        return ()

    if float(bgr.std()) < 6.0:
        return ()

    balanced = gray_world_white_balance(bgr)

    # Cue 1: Underwater-compensated YCrCb skin chromaticity mask.
    ycrcb = cv2.cvtColor(balanced, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, (35, 133, 77), (255, 182, 135))

    # Cue 2: Chromatic/luminance salience relative to outer water border median in LAB.
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_y = max(2, int(round(height * 0.1)))
    border_x = max(2, int(round(width * 0.1)))
    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[:border_y, :] = True
    border_mask[-border_y:, :] = True
    border_mask[:, :border_x] = True
    border_mask[:, -border_x:] = True

    bg_median = np.median(lab[border_mask], axis=0)
    diff = lab - bg_median
    salience_dist = np.sqrt((0.45 * diff[:, :, 0]) ** 2 + diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
    salience_mask = np.where(salience_dist >= 22.0, 255, 0).astype(np.uint8)

    combined = cv2.bitwise_or(skin_mask, salience_mask)
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, open_k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(height * width)
    candidates: list[tuple[int, int, int, int]] = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        box_area = float(w * h)
        area_ratio = box_area / frame_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue

        aspect = w / max(1.0, float(h))
        if aspect < 0.2 or aspect > 4.5:
            continue

        if w >= int(width * 0.96) and h >= int(height * 0.96):
            continue

        candidates.append((int(x), int(y), int(w), int(h)))

    if not candidates:
        return ()

    merged = _merge_overlapping_boxes(candidates)
    return tuple(merged[:max_rois])
