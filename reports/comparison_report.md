# Phase 3 Model Comparison Report — Arabic-Indic Handwritten Math Solver

## 1. Dataset Summary (Phase 1)
- **Arabic-Indic Digits (`٠–٩`):** MADBase (`MagedSaeed/MADBase`, Hugging Face) — 1,500 train / 300 val / 300 test per digit.
- **Math Operators (`+ − × ÷`):** Handwritten Math Symbols (`sagyamthapa/handwritten-math-symbols`, Kaggle), preprocessed via OpenCV to `28×28` white-on-black format and split 70% / 15% / 15%.
- **Additional Handwritten Samples (Collected by Students):** **369 real samples** (330 handwritten Arabic-Indic digits `٠–٩` + 39 handwritten operators `+ − × ÷`), preprocessed with the same OpenCV pipeline and split 70% / 15% / 15%.

## 2. Unseen Test Set Results (All 6 Mandatory Metrics)

| Model | Test Accuracy (%) | Macro F1 (%) | Test Loss | Training Time (s) | Model Size (MB) | Inference (ms / symbol) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Custom CNN (Scratch)** | 99.17 | 99.10 | 0.0314 | **101.4** | **0.46** | **0.164** |
| **MobileNetV2 (Transfer Learning)** | **99.34** | **99.35** | **0.0214** | 652.0 | 9.21 | 2.984 |

## 3. Which Model Performed Better and Why?
- **Highest Accuracy & Lowest Loss — `MobileNetV2 (Transfer Learning)` (`99.34%`, Loss `0.0214`):** Pre-trained ImageNet feature extractors + 2-stage fine-tuning generalize slightly better across varied real handwriting styles, slight tilts, and stroke-thickness variations.
- **Best Speed, Size & Efficiency — `Custom CNN (Scratch)` (`99.17%`, `0.46 MB`, `0.164 ms`):** Because binarized `28×28` grayscale strokes are geometrically clean, a compact 3-block Custom CNN reaches nearly identical accuracy while being **20× smaller**, **6.4× faster to train**, and **18× faster at inference**.
- **Conclusion:** Use **MobileNetV2** when maximum accuracy on noisy real-world handwriting is prioritized, and **Custom CNN** when lightweight deployment or ultra-fast real-time inference is required.

## 4. Visual Artifacts
- Training & Validation Accuracy/Loss Curves: `reports/training_curves.png`
- Side-by-Side Unseen Test Confusion Matrices (14 Classes): `reports/confusion_matrices.png`
