"""Arabic-Indic Handwritten Math Solver (٠–٩ & + − × ÷) — Streamlit App.

Simple, self-contained Phase 4 application (section-style clean code).
Run locally:
    python -m streamlit run Arabic_Math_Solver/app.py
"""

import os
import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms

# ==========================================
# 1. إعدادات الفئات الـ 14 (0-9 + العمليات الـ 4)
# ==========================================
CLASS_NAMES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "plus", "minus", "times", "div"]
ARABIC_SYMBOLS = ["٠", "١", "٢", "٣", "٤", "٥", "٦", "٧", "٨", "٩", "+", "-", "×", "÷"]
WESTERN_SYMBOLS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "-", "×", "÷"]
MATH_TOKENS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "-", "*", "/"]

TO_ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
APP_DIR = os.path.dirname(os.path.abspath(__file__))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. تعريف الموديلين (نفس معمارية نوتبوك Colab)
# ==========================================
class CustomMathCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 1x28x28 -> 32x14x14
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: 32x14x14 -> 64x7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: 64x7x7 -> 128x3x3 -> 128x1x1
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, 14),  # 14 كلاس: 10 أرقام + 4 عمليات
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# تحويلات الصور لكل موديل (نفس تحويلات التقييم في Colab)
cnn_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

mobilenet_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_models():
    cnn, mobilenet = None, None
    cnn_path = os.path.join(APP_DIR, "models", "custom_cnn_math.pth")
    mob_path = os.path.join(APP_DIR, "models", "mobilenetv2_math.pth")

    if os.path.exists(cnn_path):
        cnn = CustomMathCNN().to(device)
        cnn.load_state_dict(torch.load(cnn_path, map_location=device))
        cnn.eval()

    if os.path.exists(mob_path):
        mobilenet = models.mobilenet_v2(weights=None)
        mobilenet.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(mobilenet.classifier[1].in_features, 14),
        )
        mobilenet.load_state_dict(torch.load(mob_path, map_location=device))
        mobilenet = mobilenet.to(device)
        mobilenet.eval()

    return cnn, mobilenet


# ==========================================
# 3. تقطيع المعادلة بـ OpenCV (مثل TASK 2 + دمج ÷)
# ==========================================
def merge_division_parts(boxes, drop_equals=True):
    """دمج أجزاء علامة القسمة (÷) الرأسية في مربع واحد بدون لمس الصفر العربي (٠)."""
    if len(boxes) <= 1:
        return boxes

    used = [False] * len(boxes)
    merged = []
    is_equals = []

    # نبحث عن الشرطات الأفقية (مرشحة تكون جزء من ÷ أو =)
    for i, (bx, by, bw, bh) in enumerate(boxes):
        if used[i] or bw < 1.65 * max(bh, 1) or bw < 12:
            continue

        group = [i]
        dots, bars = 0, 1
        for j, (ox, oy, ow, oh) in enumerate(boxes):
            if j == i or used[j]:
                continue
            center_x = ox + ow / 2.0
            v_gap = max(by - (oy + oh), oy - (by + bh), 0)
            if not (bx - 0.18 * bw <= center_x <= bx + 1.18 * bw) or v_gap > 1.25 * bw:
                continue

            if ow <= 0.65 * bw and oh <= 0.65 * bw:
                group.append(j)
                dots += 1
            elif ow >= 1.5 * max(oh, 1) and v_gap <= 0.85 * bw:
                group.append(j)
                bars += 1

        if dots >= 1 or bars >= 2:
            xs = [boxes[k][0] for k in group]
            ys = [boxes[k][1] for k in group]
            x2s = [boxes[k][0] + boxes[k][2] for k in group]
            y2s = [boxes[k][1] + boxes[k][3] for k in group]
            for k in group:
                used[k] = True
            merged.append((min(xs), min(ys), max(x2s) - min(xs), max(y2s) - min(ys)))
            is_equals.append(bars >= 2 and dots == 0)

    # باقي الرموز (الأرقام بما فيها ٠، وعلامات + - ×) تبقى كما هي
    for i, b in enumerate(boxes):
        if not used[i]:
            merged.append(b)
            is_equals.append(False)

    # ترتيب من اليسار لليمين
    paired = sorted(zip(merged, is_equals), key=lambda p: p[0][0])
    if drop_equals and paired and paired[-1][1]:
        paired.pop()
    return [p[0] for p in paired]


def segment_symbols(image_bgr, use_adaptive=True, dilate_iters=1, merge_div=True):
    """تحويل الصورة إلى Binary -> findContours -> ترتيب -> قص وتوسيط 28×28."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    if use_adaptive:
        binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14)
    else:
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # تنظيف الشوائب الصغيرة وتقوية الخط الرفيع
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    if dilate_iters > 0:
        binary = cv2.dilate(binary, kernel, iterations=dilate_iters)

    # استخراج المربعات بـ findContours (مثل TASK 2 بالظبط)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = binary.shape
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > w_img * 0.9 or h > h_img * 0.9 or w * h < 40:
            continue
        boxes.append((x, y, w, h))

    boxes = merge_division_parts(boxes) if merge_div else sorted(boxes, key=lambda b: b[0])

    # قص كل رمز وتوسيطه في مربع ثم تصغيره إلى 28×28
    crops_28 = []
    for (x, y, w, h) in boxes:
        crop = binary[y : y + h, x : x + w]
        size = max(w, h)
        pad = max(4, int(size * 0.30))
        total = size + 2 * pad
        square = np.zeros((total, total), dtype=np.uint8)
        square[pad + (size - h) // 2 : pad + (size - h) // 2 + h,
               pad + (size - w) // 2 : pad + (size - w) // 2 + w] = crop
        crops_28.append(cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA))

    return binary, boxes, crops_28


def draw_boxes(image_bgr, boxes, pred_ids, confs):
    """رسم المربعات والنتائج بحجم خط متناسب تلقائياً مع مقاس الصورة (بدون تداخل)."""
    vis = image_bgr.copy()
    h_img, w_img = vis.shape[:2]

    # تكبير الصورة الصغيرة قبل الرسم عشان النص يطلع واضح ونضيف
    if max(h_img, w_img) < 500:
        scale = 500.0 / max(h_img, w_img)
        vis = cv2.resize(vis, (int(w_img * scale), int(h_img * scale)), interpolation=cv2.INTER_CUBIC)
    else:
        scale = 1.0

    font_scale = max(0.45, min(0.8, vis.shape[0] / 360.0))
    thickness = 1 if font_scale < 0.6 else 2

    for (x, y, w, h), pid, conf in zip(boxes, pred_ids, confs):
        sx, sy, sw, sh = int(x * scale), int(y * scale), int(w * scale), int(h * scale)
        cv2.rectangle(vis, (sx, sy), (sx + sw, sy + sh), (34, 197, 94), 2)

        tag = f"{WESTERN_SYMBOLS[pid]} {int(conf * 100)}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = sy - 6 if sy - th - 10 > 0 else sy + sh + th + 8
        tx = min(sx, max(2, vis.shape[1] - tw - 8))
        cv2.rectangle(vis, (tx, ty - th - 5), (tx + tw + 6, ty + 3), (34, 197, 94), -1)
        cv2.putText(vis, tag, (tx + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


# ==========================================
# 4. التوقع وحساب المعادلة بشكل آمن وبسيط
# ==========================================
def solve_predictions(pred_ids):
    """تجميع الرموز المتوقعة في معادلة وحساب ناتجها."""
    arabic_expr = "".join(f" {ARABIC_SYMBOLS[p]} " if p >= 10 else ARABIC_SYMBOLS[p] for p in pred_ids).strip()
    western_expr = "".join(f" {WESTERN_SYMBOLS[p]} " if p >= 10 else WESTERN_SYMBOLS[p] for p in pred_ids).strip()
    has_operator = any(p >= 10 for p in pred_ids)

    # لو رقم عربي عادي بدون عمليات حسابية (زي ٢٠٢٦)
    if not has_operator:
        return arabic_expr, western_expr, None, None, None

    # تجهيز المعادلة للحساب مع إزالة الأصفار الزائدة على اليسار (مثل 05 -> 5)
    parts, num = [], ""
    for p in pred_ids:
        if p >= 10:
            if num:
                parts.append(str(int(num)))
                num = ""
            parts.append(MATH_TOKENS[p])
        else:
            num += MATH_TOKENS[p]
    if num:
        parts.append(str(int(num)))
    math_str = " ".join(parts)

    # أمان: نتأكد إن النص فيه أرقام وعمليات حسابية فقط قبل الحساب
    if not all(ch in "0123456789+-*/ " for ch in math_str):
        return arabic_expr, western_expr, None, None, "معادلة غير صالحة"

    try:
        val = eval(math_str, {"__builtins__": None}, {})
        res_west = str(int(round(val))) if abs(val - round(val)) < 1e-9 else f"{val:.4f}".rstrip("0").rstrip(".")
        res_ar = res_west.translate(TO_ARABIC_DIGITS)
        return arabic_expr, western_expr, res_ar, res_west, None
    except ZeroDivisionError:
        return arabic_expr, western_expr, None, None, "لا يمكن القسمة على صفر"
    except Exception:
        return arabic_expr, western_expr, None, None, "صيغة المعادلة غير مكتملة"


def predict_equation(crops_28, model, transform):
    """تمرير كل رمز 28×28 للموديل وقياس زمن التنبؤ."""
    pred_ids, confs = [], []
    t0 = time.time()
    with torch.no_grad():
        for crop in crops_28:
            x = transform(Image.fromarray(crop, mode="L")).unsqueeze(0).to(device)
            probs = torch.softmax(model(x), dim=1)
            conf, idx = probs.max(1)
            pred_ids.append(idx.item())
            confs.append(conf.item())
    ms = (time.time() - t0) * 1000
    return pred_ids, confs, ms


def show_model_result(title, img_bgr, boxes, crops_28, model, transform):
    st.subheader(title)
    pred_ids, confs, ms = predict_equation(crops_28, model, transform)
    ar_expr, west_expr, res_ar, res_west, err = solve_predictions(pred_ids)

    # عرض المعادلة باتجاه LTR عشان متتقلبش ٥ = ٤ + ١ في المتصفح
    if res_west is not None:
        st.markdown(
            f"""<div dir="ltr" style="background:#133a27;padding:16px 20px;border-radius:8px;color:#eafff2;margin-bottom:10px;">
            <div style="font-size:30px;font-weight:700;letter-spacing:2px;">{ar_expr} = {res_ar}</div>
            <div style="font-size:15px;opacity:0.85;margin-top:4px;">Western: <code>{west_expr} = {res_west}</code></div>
            </div>""",
            unsafe_allow_html=True,
        )
    elif err is None:
        st.markdown(
            f"""<div dir="ltr" style="background:#133a27;padding:16px 20px;border-radius:8px;color:#eafff2;margin-bottom:10px;">
            <div style="font-size:30px;font-weight:700;letter-spacing:2px;">{ar_expr}</div>
            <div style="font-size:15px;opacity:0.85;margin-top:4px;">Western Number: <code>{west_expr}</code></div>
            </div>""",
            unsafe_allow_html=True,
        )
    else:
        st.warning(f"Recognized: `{west_expr}` — {err}")

    c1, c2 = st.columns(2)
    c1.metric("Symbols Detected", len(pred_ids))
    c2.metric("Inference Time", f"{ms:.2f} ms")

    st.image(draw_boxes(img_bgr, boxes, pred_ids, confs), caption=f"Detected ({title})", width="stretch")

    cols = st.columns(min(len(crops_28), 8))
    for i, (crop, pid, conf) in enumerate(zip(crops_28, pred_ids, confs)):
        with cols[i % len(cols)]:
            st.image(crop, caption=f"{ARABIC_SYMBOLS[pid]} ({WESTERN_SYMBOLS[pid]}) {int(conf * 100)}%", width="stretch")


# ==========================================
# 5. واجهة Streamlit
# ==========================================
st.set_page_config(page_title="Arabic-Indic Math Solver", page_icon="🧮", layout="wide")
st.title("Arabic-Indic Handwritten Math Solver (٠–٩ & + − × ÷)")

cnn_model, mobilenet_model = load_models()

model_choice = st.sidebar.radio(
    "Choose Model",
    ["Compare Both Side-by-Side", "Custom CNN (Scratch)", "MobileNetV2 (Transfer Learning)"],
)
use_adaptive = st.sidebar.checkbox("Adaptive Threshold (only for heavy shadows)", value=False)
dilate_iters = st.sidebar.slider("Thicken Pen Strokes", 0, 3, 0)
merge_div = st.sidebar.checkbox("Auto-Merge Division Sign (÷)", value=True)

tab_app, tab_report = st.tabs(["Math Solver", "Phase 3 Comparison Report"])

with tab_app:
    source = st.radio("Input Source", ["Upload Image", "Use Camera"], horizontal=True)
    uploaded = (
        st.file_uploader("Upload a handwritten Arabic-Indic number or equation", type=["png", "jpg", "jpeg"])
        if source == "Upload Image"
        else st.camera_input("Capture an equation on white paper")
    )

    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        binary, boxes, crops_28 = segment_symbols(img_bgr, use_adaptive, dilate_iters, merge_div)

        col1, col2 = st.columns(2)
        col1.image(pil_img, caption="Original Image", width="stretch")
        col2.image(binary, caption=f"OpenCV Binary Image ({len(boxes)} symbols)", width="stretch")

        if not crops_28:
            st.warning("No symbols detected. Try toggling Adaptive Threshold in the sidebar.")
        elif model_choice == "Custom CNN (Scratch)" and cnn_model:
            show_model_result("Custom CNN (Scratch)", img_bgr, boxes, crops_28, cnn_model, cnn_transform)
        elif model_choice == "MobileNetV2 (Transfer Learning)" and mobilenet_model:
            show_model_result("MobileNetV2 (Transfer Learning)", img_bgr, boxes, crops_28, mobilenet_model, mobilenet_transform)
        elif cnn_model and mobilenet_model:
            left, right = st.columns(2)
            with left:
                show_model_result("Custom CNN (Scratch)", img_bgr, boxes, crops_28, cnn_model, cnn_transform)
            with right:
                show_model_result("MobileNetV2 (Transfer Learning)", img_bgr, boxes, crops_28, mobilenet_model, mobilenet_transform)
        else:
            st.error("Model weights missing in `models/` folder.")

with tab_report:
    report_path = os.path.join(APP_DIR, "reports", "comparison_report.md")
    curves_path = os.path.join(APP_DIR, "reports", "training_curves.png")
    cm_path = os.path.join(APP_DIR, "reports", "confusion_matrices.png")

    if os.path.exists(report_path):
        st.markdown(open(report_path, encoding="utf-8").read())
    c1, c2 = st.columns(2)
    if os.path.exists(curves_path):
        c1.image(curves_path, caption="Training Curves", width="stretch")
    if os.path.exists(cm_path):
        c2.image(cm_path, caption="Confusion Matrices (14 Classes)", width="stretch")
