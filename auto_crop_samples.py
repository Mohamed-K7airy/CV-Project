"""Simple OpenCV Auto-Cropper for your handwritten Arabic digits (0-9) and operators (+ - x ÷).

1. Put photos of handwritten symbols in `data/raw_sheets/<class>/`.
2. Run: python Arabic_Math_Solver/auto_crop_samples.py
"""

import os
import cv2
import numpy as np

CLASS_NAMES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "plus", "minus", "times", "div"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw_sheets")
OUT_DIR = os.path.join(BASE_DIR, "data", "custom_samples")

total = 0
for cls in CLASS_NAMES:
    in_dir = os.path.join(RAW_DIR, cls)
    out_dir = os.path.join(OUT_DIR, cls)
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    saved = 0
    for fname in sorted(os.listdir(in_dir)):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        img = cv2.imread(os.path.join(in_dir, fname))
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours]
        boxes = [(x, y, w, h) for (x, y, w, h) in boxes if w * h >= 40 and w < img.shape[1] * 0.9]

        # لورقة علامة القسمة (÷): ندمج النقطتين مع الشرطة الأفقية في مربع واحد
        if cls == "div" and len(boxes) > 1:
            used = [False] * len(boxes)
            merged = []
            for i, (bx, by, bw, bh) in enumerate(boxes):
                if used[i] or bw < 1.5 * max(bh, 1):
                    continue
                grp = [i]
                for j, (ox, oy, ow, oh) in enumerate(boxes):
                    if j != i and not used[j]:
                        cx = ox + ow / 2.0
                        v_gap = max(by - (oy + oh), oy - (by + bh), 0)
                        if bx - 0.2 * bw <= cx <= bx + 1.2 * bw and v_gap <= 1.3 * bw:
                            grp.append(j)
                for k in grp:
                    used[k] = True
                xs = [boxes[k][0] for k in grp]; ys = [boxes[k][1] for k in grp]
                x2s = [boxes[k][0] + boxes[k][2] for k in grp]; y2s = [boxes[k][1] + boxes[k][3] for k in grp]
                merged.append((min(xs), min(ys), max(x2s) - min(xs), max(y2s) - min(ys)))
            boxes = merged

        boxes.sort(key=lambda b: b[0])

        stem = os.path.splitext(fname)[0]
        for i, (x, y, w, h) in enumerate(boxes, start=1):
            crop = binary[y : y + h, x : x + w]
            size = max(w, h)
            pad = max(4, int(size * 0.30))
            square = np.zeros((size + 2 * pad, size + 2 * pad), dtype=np.uint8)
            square[pad + (size - h) // 2 : pad + (size - h) // 2 + h,
                   pad + (size - w) // 2 : pad + (size - w) // 2 + w] = crop
            crop_28 = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(out_dir, f"{stem}_{i:02d}.png"), crop_28)
            saved += 1

    total += saved
    print(f"{cls:6s} -> {saved} samples")

print(f"Done! Total custom samples saved: {total}")
