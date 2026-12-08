"""Underwater image preprocessing utilities using OpenCV."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    """Configuration for underwater color and contrast correction."""

    apply_white_balance: bool = True
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)


@dataclass(frozen=True, slots=True)
class LuminanceMetrics:
    """Normalized luminance histogram and contrast spread metrics for a frame."""

    histogram: tuple[float, ...]
    contrast_span: float
    spread_label: str
    mean_luminance: float


def gray_world_white_balance(bgr: np.ndarray) -> np.ndarray:
    """Apply Gray-World white balance to reduce underwater color cast."""
    if bgr.size == 0:
        return bgr

    img_float = bgr.astype(np.float32)
    channel_means = img_float.mean(axis=(0, 1))
    overall_mean = float(channel_means.mean())
    if overall_mean <= 1e-6:
        return bgr.copy()

    gains = np.where(channel_means > 1e-6, overall_mean / channel_means, 1.0)
    balanced = np.clip(img_float * gains, 0, 255).astype(np.uint8)
    return balanced


def apply_clahe_lab(
    bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast via CLAHE on the L channel in LAB color space."""
    if bgr.size == 0:
        return bgr

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_frame(
    bgr: np.ndarray,
    config: PreprocessConfig | None = None,
) -> np.ndarray:
    """Run configured underwater color and contrast enhancement on a BGR frame."""
    cfg = config or PreprocessConfig()
    result = bgr.copy()
    if cfg.apply_white_balance:
        result = gray_world_white_balance(result)
    if cfg.apply_clahe:
        result = apply_clahe_lab(
            result,
            clip_limit=cfg.clahe_clip_limit,
            tile_grid_size=cfg.clahe_tile_grid_size,
        )
    return result


def build_comparison_frame(
    original_bgr: np.ndarray,
    processed_bgr: np.ndarray,
    left_label: str = "Original",
    right_label: str = "Preprocessed",
) -> np.ndarray:
    """Create a side-by-side BGR comparison image for inspection and UI display."""
    if original_bgr.shape != processed_bgr.shape:
        processed_bgr = cv2.resize(
            processed_bgr,
            (original_bgr.shape[1], original_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    left = original_bgr.copy()
    right = processed_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(left, left_label, (12, 28), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(right, right_label, (12, 28), font, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return np.hstack((left, right))


def compute_luminance_stats(
    bgr: np.ndarray,
    *,
    bins: int = 12,
    wide_threshold: float = 55.0,
) -> LuminanceMetrics:
    """Compute normalized LAB luminance histogram and dynamic contrast range."""
    safe_bins = max(2, int(bins))
    if bgr.size == 0 or bgr.ndim < 2:
        return LuminanceMetrics(
            histogram=tuple(0.0 for _ in range(safe_bins)),
            contrast_span=0.0,
            spread_label="narrow",
            mean_luminance=0.0,
        )

    if bgr.ndim == 3 and bgr.shape[2] == 3:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
    else:
        l_channel = bgr

    counts, _ = np.histogram(l_channel, bins=safe_bins, range=(0, 256))
    total = float(counts.sum())
    hist = (
        tuple(round(float(c) / total, 6) for c in counts)
        if total > 0
        else tuple(0.0 for _ in range(safe_bins))
    )
    p5, p95 = np.percentile(l_channel, [5, 95])
    span = float(p95 - p5)
    spread = "wide" if span >= wide_threshold else "narrow"
    return LuminanceMetrics(
        histogram=hist,
        contrast_span=round(span, 2),
        spread_label=spread,
        mean_luminance=round(float(l_channel.mean()), 2),
    )
