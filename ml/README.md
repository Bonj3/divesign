# ML & Computer Vision (`ml/`)

Contains dataset loaders, underwater image preprocessing, gesture classification models, priority monitoring rules, and evaluation scripts.

## Modules

- `dataset.py`: CADDY stereo CSV loader with missing-file filtering, semicolon multi-hand ROI parsing, canonical class mapping, and scenario-based train/val/test splits.
- `preprocess.py`: Underwater Gray-World white balance, LAB-space CLAHE contrast enhancement, and side-by-side comparison builder.
- `classifier.py`: Lightweight PyTorch `MobileNetV3-Small` gesture classifier and checkpoint wrapper.
- `monitor.py`: Stateful priority alert evaluator enforcing confidence thresholds, temporal smoothing, repeat-alert cooldowns, and explicit `no_hand` / `unknown_gesture` states.
- `evaluate.py`: Accuracy, macro/per-class precision/recall/F1, priority-class recall, and per-frame latency benchmarking.
