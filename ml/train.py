"""Training and evaluation pipeline for the DiveSign MobileNetV3-Small baseline."""

from __future__ import annotations

import argparse
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from ml.classifier import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    GestureClassifier,
    build_mobilenet_v3_classifier,
)
from ml.dataset import CaddyGestureDataset, load_caddy_records, split_by_scenario
from ml.evaluate import EvaluationReport, benchmark_latency_ms, compute_classification_metrics
from ml.preprocess import preprocess_frame


def build_train_pil_transform(image_size: int = 160) -> transforms.Compose:
    """Build training augmentation pipeline operating on PIL RGB images."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_pil_transform(image_size: int = 160) -> transforms.Compose:
    """Build deterministic evaluation transform operating on PIL RGB images."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _predict_loader_labels(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    class_names: list[str],
    device: torch.device,
) -> tuple[list[str], list[str]]:
    model.eval()
    y_true: list[str] = []
    y_pred: list[str] = []
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=-1).cpu().tolist()
            for true_id, pred_id in zip(targets.tolist(), preds, strict=True):
                y_true.append(class_names[int(true_id)])
                y_pred.append(class_names[int(pred_id)])
    return y_true, y_pred


def _write_evaluation_markdown(
    report_path: Path,
    *,
    report: EvaluationReport,
    val_accuracy: float,
    latency_stats: dict[str, float],
    num_train: int,
    num_val: int,
    num_test: int,
    epochs: int,
    image_size: int,
    used_pretrained: bool,
    device_name: str,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# DiveSign Baseline Model Evaluation Report",
        "",
        "## Training Summary",
        "",
        "- Architecture: `MobileNetV3-Small`",
        f"- Pretrained Backbone Loaded: `{used_pretrained}`",
        f"- Input Resolution: `{image_size}x{image_size}` (ROI-cropped + Gray-World & LAB CLAHE)",
        f"- Execution Device: `{device_name}`",
        f"- Epochs: `{epochs}`",
        f"- Scenario-Disjoint Splits: train=`{num_train}`, val=`{num_val}`, test=`{num_test}`",
        f"- Best Validation Accuracy: `{val_accuracy:.4f}`",
        "",
        "## Test Split Classification Metrics (`genova-A`)",
        "",
        f"- Overall Accuracy: `{report.accuracy:.4f}`",
        f"- Macro Precision: `{report.macro_precision:.4f}`",
        f"- Macro Recall: `{report.macro_recall:.4f}`",
        f"- Macro F1-Score: `{report.macro_f1:.4f}`",
        f"- Average Single-Frame Inference Latency: `{latency_stats['avg_ms']:.2f} ms` "
        f"(`{latency_stats['fps']:.1f} FPS`)",
        "",
        "## Per-Class Breakdown",
        "",
        "| Gesture Class | Precision | Recall | F1-Score | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for item in report.per_class:
        lines.append(
            f"| `{item.label}` | {item.precision:.4f} | {item.recall:.4f} "
            f"| {item.f1:.4f} | {item.support} |"
        )
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def train_baseline_model(
    dataset_dir: Path,
    checkpoint_path: Path,
    *,
    report_path: Path | None = None,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    image_size: int = 160,
    pretrained: bool = True,
    device: str | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Train MobileNetV3-Small on CADDY scenario splits and save checkpoint + report."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    samples, label_map = load_caddy_records(Path(dataset_dir))
    if not samples:
        raise ValueError(f"No valid CADDY samples found in {dataset_dir}")

    class_names = [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    splits = split_by_scenario(samples)
    train_samples = splits["train"]
    val_samples = splits["val"] or train_samples
    test_samples = splits["test"] or val_samples

    train_ds = CaddyGestureDataset(
        train_samples,
        crop_to_roi=True,
        preprocessor=preprocess_frame,
        transform=build_train_pil_transform(image_size),
    )
    val_ds = CaddyGestureDataset(
        val_samples,
        crop_to_roi=True,
        preprocessor=preprocess_frame,
        transform=build_eval_pil_transform(image_size),
    )
    test_ds = CaddyGestureDataset(
        test_samples,
        crop_to_roi=True,
        preprocessor=preprocess_frame,
        transform=build_eval_pil_transform(image_size),
    )

    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False
    )
    test_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False
    )

    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    used_pretrained = False
    if pretrained:
        try:
            model = build_mobilenet_v3_classifier(len(class_names), pretrained=True)
            used_pretrained = True
        except Exception:
            model = build_mobilenet_v3_classifier(len(class_names), pretrained=False)
    else:
        model = build_mobilenet_v3_classifier(len(class_names), pretrained=False)

    model = model.to(resolved_device)

    counts = Counter(sample.label_id for sample in train_samples)
    total_train = max(1, len(train_samples))
    weights = torch.tensor(
        [
            total_train / max(1, len(class_names) * counts.get(idx, 1))
            for idx in range(len(class_names))
        ],
        dtype=torch.float32,
        device=resolved_device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for _epoch in range(max(1, epochs)):
        model.train()
        for images, targets in train_loader:
            images = images.to(resolved_device)
            targets = targets.to(resolved_device, dtype=torch.long)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_true, val_pred = _predict_loader_labels(model, val_loader, class_names, resolved_device)
        val_acc = sum(t == p for t, p in zip(val_true, val_pred, strict=True)) / max(
            1, len(val_true)
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    classifier = GestureClassifier(
        model=model,
        class_names=class_names,
        device=resolved_device,
        image_size=image_size,
    )
    classifier.save_checkpoint(Path(checkpoint_path), image_size=image_size)

    test_true, test_pred = _predict_loader_labels(model, test_loader, class_names, resolved_device)
    eval_report = compute_classification_metrics(test_true, test_pred, labels=class_names)

    dummy_frame = np.full((image_size, image_size, 3), 120, dtype=np.uint8)
    latency_stats = benchmark_latency_ms(
        lambda: classifier.predict_topk_bgr(dummy_frame, k=3),
        iterations=10,
        warmup=2,
    )

    if report_path is not None:
        _write_evaluation_markdown(
            Path(report_path),
            report=eval_report,
            val_accuracy=best_val_acc,
            latency_stats=latency_stats,
            num_train=len(train_samples),
            num_val=len(val_samples),
            num_test=len(test_samples),
            epochs=epochs,
            image_size=image_size,
            used_pretrained=used_pretrained,
            device_name=str(resolved_device),
        )

    return {
        "num_classes": len(class_names),
        "class_names": class_names,
        "val_accuracy": best_val_acc,
        "test_accuracy": eval_report.accuracy,
        "macro_f1": eval_report.macro_f1,
        "latency_ms": latency_stats["avg_ms"],
        "used_pretrained": used_pretrained,
    }


def main() -> None:
    """Command-line entry point for training the CADDY gesture baseline."""
    parser = argparse.ArgumentParser(description="Train DiveSign MobileNetV3-Small baseline.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset/caddy_toy"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/mobilenet_v3_caddy.pt"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/evaluation_report.md"),
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    summary = train_baseline_model(
        dataset_dir=args.dataset_dir,
        checkpoint_path=args.output,
        report_path=args.report,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        pretrained=not args.no_pretrained,
    )
    print(
        f"Saved checkpoint to {args.output} | "
        f"val_acc={summary['val_accuracy']:.4f} | "
        f"test_acc={summary['test_accuracy']:.4f} | "
        f"macro_f1={summary['macro_f1']:.4f} | "
        f"latency={summary['latency_ms']:.2f}ms"
    )


if __name__ == "__main__":
    main()
