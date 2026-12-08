"""PyTorch gesture classifier model and inference wrapper."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from ml.dataset import crop_union_roi

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True, slots=True)
class GesturePrediction:
    """Single gesture classification prediction with confidence."""

    label: str
    confidence: float
    class_id: int


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Create deterministic preprocessing transform for model inference/validation."""
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_mobilenet_v3_classifier(num_classes: int, pretrained: bool = False) -> nn.Module:
    """Build a lightweight MobileNetV3-Small classifier for real-time laptop inference."""
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


class GestureClassifier:
    """Inference wrapper around a PyTorch gesture classification model."""

    def __init__(
        self,
        model: nn.Module,
        class_names: Sequence[str],
        *,
        device: str | torch.device | None = None,
        image_size: int = 224,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.class_names = list(class_names)
        self.model = model.to(self.device)
        self.model.eval()
        self.transform = build_eval_transform(image_size=image_size)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        *,
        device: str | torch.device | None = None,
    ) -> GestureClassifier:
        """Load a saved model checkpoint containing ``state_dict`` and ``class_names``."""
        payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        class_names: list[str] = payload["class_names"]
        image_size: int = int(payload.get("image_size", 224))
        model = build_mobilenet_v3_classifier(num_classes=len(class_names), pretrained=False)
        model.load_state_dict(payload["state_dict"])
        return cls(model=model, class_names=class_names, device=device, image_size=image_size)

    def save_checkpoint(self, checkpoint_path: Path, *, image_size: int = 224) -> None:
        """Persist model weights and class metadata to disk."""
        target = Path(checkpoint_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "class_names": self.class_names,
                "image_size": image_size,
            },
            target,
        )

    @torch.inference_mode()
    def predict_topk_bgr(
        self,
        frame_bgr: np.ndarray,
        rois: Sequence[tuple[int, int, int, int]] | None = None,
        *,
        k: int = 3,
        roi_padding: float = 0.15,
    ) -> tuple[GesturePrediction, ...]:
        """Predict top-k gesture labels and softmax probabilities sorted descending."""
        crop_bgr = crop_union_roi(frame_bgr, rois, padding_ratio=roi_padding) if rois else frame_bgr
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=-1)[0]
        top_k = max(1, min(int(k), len(self.class_names)))
        scores, indices = torch.topk(probs, k=top_k, dim=0)
        return tuple(
            GesturePrediction(
                label=self.class_names[int(idx.item())],
                confidence=float(score.item()),
                class_id=int(idx.item()),
            )
            for score, idx in zip(scores, indices, strict=True)
        )

    @torch.inference_mode()
    def predict_bgr(
        self,
        frame_bgr: np.ndarray,
        rois: Sequence[tuple[int, int, int, int]] | None = None,
        *,
        roi_padding: float = 0.15,
    ) -> GesturePrediction:
        """Predict gesture label and softmax confidence from a BGR frame or hand ROI."""
        return self.predict_topk_bgr(
            frame_bgr,
            rois=rois,
            k=1,
            roi_padding=roi_padding,
        )[0]
