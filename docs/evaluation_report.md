# DiveSign Baseline Model Evaluation Report

## Training Summary

- Architecture: `MobileNetV3-Small`
- Pretrained Backbone Loaded: `True`
- Input Resolution: `160x160` (ROI-cropped + Gray-World & LAB CLAHE)
- Execution Device: `cpu`
- Epochs: `8`
- Scenario-Disjoint Splits: train=`1033`, val=`360`, test=`297`
- Best Validation Accuracy: `0.7861`

## Test Split Classification Metrics (`genova-A`)

- Overall Accuracy: `0.7744`
- Macro Precision: `0.8046`
- Macro Recall: `0.7719`
- Macro F1-Score: `0.7576`
- Average Single-Frame Inference Latency: `9.69 ms` (`103.2 FPS`)

## Per-Class Breakdown

| Gesture Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `backwards` | 0.5312 | 0.8500 | 0.6538 | 20 |
| `boat` | 1.0000 | 0.8000 | 0.8889 | 20 |
| `carry` | 0.6538 | 0.8500 | 0.7391 | 20 |
| `down` | 0.8333 | 1.0000 | 0.9091 | 20 |
| `end_comm` | 0.7826 | 0.9000 | 0.8372 | 20 |
| `four` | 0.6333 | 0.9500 | 0.7600 | 20 |
| `here` | 0.8333 | 1.0000 | 0.9091 | 20 |
| `mosaic` | 1.0000 | 0.9500 | 0.9744 | 20 |
| `num_delimiter` | 1.0000 | 0.8000 | 0.8889 | 20 |
| `one` | 1.0000 | 0.4737 | 0.6429 | 19 |
| `photo` | 0.7500 | 0.7500 | 0.7500 | 20 |
| `start_comm` | 0.7200 | 0.9474 | 0.8182 | 19 |
| `three` | 0.7143 | 0.5000 | 0.5882 | 20 |
| `two` | 0.7500 | 0.1579 | 0.2609 | 19 |
| `up` | 0.8667 | 0.6500 | 0.7429 | 20 |
