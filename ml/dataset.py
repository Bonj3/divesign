"""CADDY underwater gesture dataset loader and scenario-based splitter."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

DEFAULT_VAL_SCENARIOS: tuple[str, ...] = ("brodarski-C", "brodarski-D")
DEFAULT_TEST_SCENARIOS: tuple[str, ...] = ("genova-A",)


@dataclass(frozen=True, slots=True)
class CaddySample:
    """Single camera sample parsed from a CADDY metadata CSV."""

    index: int
    scenario: str
    camera: str
    image_path: Path
    label_name: str
    label_id: int
    rois: tuple[tuple[int, int, int, int], ...]
    synthetic: bool


def parse_roi_boxes(raw: str) -> tuple[tuple[int, int, int, int], ...]:
    """Parse CADDY ROI string into ``(x, y, w, h)`` integer tuples.

    Supports empty strings, single boxes ``[x,y,w,h]``, and multi-hand
    semicolon-delimited boxes ``[x1,y1,w1,h1;x2,y2,w2,h2]``.
    """
    text = raw.strip()
    if not text or text == "[]":
        return ()

    inner = text.strip("[]").strip()
    if not inner:
        return ()

    boxes: list[tuple[int, int, int, int]] = []
    for part in inner.split(";"):
        part_clean = part.strip()
        if not part_clean:
            continue
        coords = [int(token.strip()) for token in part_clean.split(",") if token.strip()]
        if len(coords) != 4:
            raise ValueError(f"Expected 4 ROI coordinates (x, y, w, h), got {raw!r}")
        x, y, w, h = coords
        boxes.append((x, y, w, h))
    return tuple(boxes)


def build_label_map(label_names: Sequence[str]) -> dict[str, int]:
    """Build a deterministic alphabetical ``label_name -> class_id`` mapping."""
    unique_names = sorted(set(label_names))
    return {name: idx for idx, name in enumerate(unique_names)}


def _resolve_image_path(dataset_dir: Path, csv_rel_path: str) -> Path:
    cleaned = csv_rel_path.strip().lstrip("/\\")
    return dataset_dir / Path(cleaned)


def load_caddy_records(
    dataset_dir: Path,
    csv_filename: str = "CADDY_gestures_sample_dataset_v2.csv",
    cameras: tuple[str, ...] = ("left", "right"),
    require_rois: bool = True,
    verify_exists: bool = True,
    include_synthetic: bool = True,
) -> tuple[list[CaddySample], dict[str, int]]:
    """Load camera-level samples from a CADDY CSV directory.

    Filters missing files on disk and derives canonical class IDs from
    ``label name`` so upstream synthetic ID inconsistencies are avoided.
    """
    dataset_dir = Path(dataset_dir)
    csv_path = dataset_dir / csv_filename
    if not csv_path.exists():
        raise FileNotFoundError(f"CADDY CSV not found: {csv_path}")

    raw_rows: list[dict[str, str]] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            is_synth = row.get("synthetic", "0").strip() == "1"
            if not include_synthetic and is_synth:
                continue
            raw_rows.append(row)

    valid_entries: list[
        tuple[int, str, str, Path, str, tuple[tuple[int, int, int, int], ...], bool]
    ] = []
    for row in raw_rows:
        index = int(row["index"])
        scenario = row["scenario"].strip()
        label_name = row["label name"].strip()
        is_synth = row.get("synthetic", "0").strip() == "1"

        for camera in cameras:
            if camera == "left":
                path_col, roi_col = "stereo left", "roi left"
            elif camera == "right":
                path_col, roi_col = "stereo right", "roi right"
            else:
                raise ValueError(f"Unsupported camera {camera!r}; expected 'left' or 'right'")

            image_path = _resolve_image_path(dataset_dir, row[path_col])
            if verify_exists and not image_path.exists():
                continue

            rois = parse_roi_boxes(row.get(roi_col, ""))
            if require_rois and not rois:
                continue

            valid_entries.append((index, scenario, camera, image_path, label_name, rois, is_synth))

    label_map = build_label_map([entry[4] for entry in valid_entries])
    samples = [
        CaddySample(
            index=index,
            scenario=scenario,
            camera=camera,
            image_path=image_path,
            label_name=label_name,
            label_id=label_map[label_name],
            rois=rois,
            synthetic=is_synth,
        )
        for index, scenario, camera, image_path, label_name, rois, is_synth in valid_entries
    ]
    return samples, label_map


def split_by_scenario(
    samples: Sequence[CaddySample],
    val_scenarios: Sequence[str] = DEFAULT_VAL_SCENARIOS,
    test_scenarios: Sequence[str] = DEFAULT_TEST_SCENARIOS,
) -> dict[str, list[CaddySample]]:
    """Split samples into ``train``, ``val``, and ``test`` by dive scenario.

    Scenario-level splitting prevents adjacent stereo video frames from leaking
    across training and evaluation sets.
    """
    val_set = set(val_scenarios)
    test_set = set(test_scenarios)
    overlap = val_set & test_set
    if overlap:
        raise ValueError(f"Scenarios cannot appear in both val and test: {sorted(overlap)}")

    splits: dict[str, list[CaddySample]] = {"train": [], "val": [], "test": []}
    for sample in samples:
        if sample.scenario in test_set:
            splits["test"].append(sample)
        elif sample.scenario in val_set:
            splits["val"].append(sample)
        else:
            splits["train"].append(sample)
    return splits


def summarize_samples(samples: Sequence[CaddySample]) -> dict[str, object]:
    """Return class and scenario counts for a list of samples."""
    class_counts = Counter(sample.label_name for sample in samples)
    scenario_counts = Counter(sample.scenario for sample in samples)
    return {
        "total": len(samples),
        "num_classes": len(class_counts),
        "classes": dict(sorted(class_counts.items())),
        "scenarios": dict(sorted(scenario_counts.items())),
    }


def crop_union_roi(
    image_bgr: np.ndarray,
    rois: Sequence[tuple[int, int, int, int]],
    padding_ratio: float = 0.15,
) -> np.ndarray:
    """Crop the padded bounding union of one or more ``(x, y, w, h)`` hand ROIs."""
    if not rois:
        return image_bgr

    img_h, img_w = image_bgr.shape[:2]
    x1 = min(x for x, _, _, _ in rois)
    y1 = min(y for _, y, _, _ in rois)
    x2 = max(x + w for x, _, w, _ in rois)
    y2 = max(y + h for _, y, _, h in rois)

    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad_x = int(round(box_w * padding_ratio))
    pad_y = int(round(box_h * padding_ratio))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(img_w, x2 + pad_x)
    cy2 = min(img_h, y2 + pad_y)

    if cx2 <= cx1 or cy2 <= cy1:
        return image_bgr
    return image_bgr[cy1:cy2, cx1:cx2]


class CaddyGestureDataset:
    """Map-style dataset returning preprocessed BGR/RGB images and gesture labels."""

    def __init__(
        self,
        samples: Sequence[CaddySample],
        crop_to_roi: bool = True,
        roi_padding: float = 0.15,
        preprocessor: Callable[[np.ndarray], np.ndarray] | None = None,
        transform: Callable[[object], object] | None = None,
    ) -> None:
        self.samples = list(samples)
        self.crop_to_roi = crop_to_roi
        self.roi_padding = roi_padding
        self.preprocessor = preprocessor
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[object, int]:
        import cv2
        from PIL import Image

        sample = self.samples[idx]
        image_bgr = cv2.imread(str(sample.image_path))
        if image_bgr is None:
            raise OSError(f"Failed to read image: {sample.image_path}")

        if self.crop_to_roi and sample.rois:
            image_bgr = crop_union_roi(image_bgr, sample.rois, padding_ratio=self.roi_padding)

        if self.preprocessor is not None:
            image_bgr = self.preprocessor(image_bgr)

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        output: object = self.transform(pil_image) if self.transform is not None else pil_image
        return output, sample.label_id
