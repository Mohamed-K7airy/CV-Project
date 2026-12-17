# Arabic-Indic Handwritten Number & Math Equation Recognition (`٠–٩` & `+ − × ÷`)

A complete, self-contained Computer Vision project that recognizes handwritten **Arabic-Indic multi-digit numbers (`٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩`) and arithmetic equations (`+ − × ÷`)** from an image or camera using **OpenCV `findContours()`** segmentation (with automatic vertical merging for multi-part `÷` without confusing Arabic zero `٠`), compares a **Custom CNN** trained from scratch against a **Transfer Learning MobileNetV2** model on the exact same test set and pipeline, and provides a live **Streamlit** web & camera application.

---

## 1. Project Structure

```text
CV-Project/
├── Arabic_Math_Solver_Colab.ipynb   # Phases 1–3: Datasets, OpenCV preprocessing, Training & Comparison
├── app.py                           # Phase 4: Standalone Streamlit Web & Camera Application
├── auto_crop_samples.py             # OpenCV script to crop handwritten sheets into 28×28 samples
├── requirements.txt                 # Required Python libraries
├── README.md
├── models/
│   ├── custom_cnn_math.pth          # Saved Custom CNN weights (99.17% Test Acc, 0.46 MB)
│   └── mobilenetv2_math.pth         # Saved MobileNetV2 weights (99.34% Test Acc, 9.21 MB)
├── reports/
│   ├── Comparison_Report.pdf        # Print-ready 2-page PDF comparison report (Phase 3)
│   ├── comparison_report.md         # Markdown comparison report & analysis
│   ├── training_curves.png          # Accuracy & Loss curves for both models
│   └── confusion_matrices.png       # Unseen Test Confusion Matrices (14 classes)
└── data/
    ├── custom_samples/              # 369 collected & labeled handwritten samples (14 folders)
    ├── custom_samples.zip           # Ready-to-upload ZIP of custom_samples/ for Colab
    ├── raw_sheets/                  # Original raw photos of handwritten operator sheets
    └── unseen_equations/            # 5 unseen handwritten demo equations (not used in training)
```

---

## 2. Dataset & Pre-Trained Model Sources (Phase 1)

- **Arabic-Indic Handwritten Digits (`٠–٩`):** **MADBase** (El-Sherif & Abdleazeem, AUC — 60,000 train + 10,000 test `28×28` grayscale digits), loaded automatically from Hugging Face ([`MagedSaeed/MADBase`](https://huggingface.co/datasets/MagedSaeed/MADBase)).
- **Handwritten Math Operators (`+ − × ÷`):** [Handwritten Math Symbols](https://www.kaggle.com/datasets/sagyamthapa/handwritten-math-symbols) (`sagyamthapa/handwritten-math-symbols` on Kaggle), standardized with OpenCV (`to_28x28`) into identical `28×28` white-on-black format.
- **Additional Student-Collected Samples (`data/custom_samples/`):** **369 real handwritten samples** — 330 handwritten Arabic-Indic digits (`33` per digit `0–9`) + 39 handwritten math operators (`10` `+`, `10` `-`, `10` `×`, `9` `÷`), combined with the base datasets and split **70% Train / 15% Validation / 15% Unseen Test**.
- **Pre-Trained Model (Phase 3):** ImageNet pre-trained **MobileNetV2** from `torchvision.models`.

---

## 3. Phase 3 Model Comparison Results (Unseen Test Set)

Both models were evaluated on the exact same unseen test split and deployed inside the exact same OpenCV recognition pipeline.

| Model | Test Accuracy (%) | Macro F1 (%) | Test Loss | Training Time (s) | Model Size (MB) | Inference (ms / symbol) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Custom CNN (Scratch)** | 99.17 | 99.10 | 0.0314 | **101.4** | **0.46** | **0.164** |
| **MobileNetV2 (Transfer Learning)** | **99.34** | **99.35** | **0.0214** | 652.0 | 9.21 | 2.984 |

- **Real Unseen Demo Performance (`data/unseen_equations/`):** **5 / 5 (100%)** exact equation & result match on both models (`١+٤=٥`, `٧+٨=١٥`, `٥+١=٦`, `٦+١=٧`, `٣+٥=٨`).
- **Full Report:** Download the formatted 2-page PDF report at [reports/Comparison_Report.pdf](reports/Comparison_Report.pdf) (or read [reports/comparison_report.md](reports/comparison_report.md)).

![Training and Validation Curves](reports/training_curves.png)

![Unseen Test Confusion Matrices](reports/confusion_matrices.png)

---

## 4. Installation & Running the Application Locally (Phase 4)

```bash
# 1. Clone the repository
git clone https://github.com/Mohamed-K7airy/CV-Project.git
cd CV-Project

# 2. (Optional) Create & activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit web & camera application
python -m streamlit run app.py
```

Upload any image from `data/unseen_equations/` (or take a photo with the Camera tab) to inspect the OpenCV binary mask, detected bounding boxes, `28×28` crops, recognized Arabic/Western equation + solved result, and side-by-side comparison between **Custom CNN** and **MobileNetV2**.

---

## 5. Reproducing the Experiments on Google Colab (Phases 1–3)

1. Open `Arabic_Math_Solver_Colab.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Enable GPU: `Runtime -> Change runtime type -> T4 GPU`.
3. Upload `data/custom_samples.zip` into `/content/` in Colab's Files sidebar.
4. Click **Run all** to download MADBase + Kaggle operators automatically, merge the 369 custom samples, train both **Custom CNN** and **MobileNetV2**, generate the comparison table & charts, and download the `.pth` weights.
