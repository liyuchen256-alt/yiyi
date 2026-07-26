#!/usr/bin/env python3
"""Industrial robustness preprocessing: CLAHE, denoise, sharpen."""
import cv2
import numpy as np

def apply_clahe(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)

def apply_denoise(img_bgr, h=10):
    return cv2.fastNlMeansDenoisingColored(img_bgr, None, h, 10, 7, 21)

def apply_sharpen(img_bgr):
    blur = cv2.GaussianBlur(img_bgr, (0, 0), 3)
    return cv2.addWeighted(img_bgr, 1.5, blur, -0.5, 0)

def auto_preprocess(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    mean_val = gray.mean()
    std_val = gray.std()
    result = img_bgr
    applied = []
    if lap_var < 100:
        result = apply_sharpen(result)
        applied.append("sharpen")
    if 60 < mean_val < 180 and std_val < 40:
        result = apply_clahe(result)
        applied.append("clahe")
    if lap_var > 500:
        result = apply_denoise(result)
        applied.append("denoise")
    return result, applied
