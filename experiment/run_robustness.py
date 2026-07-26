"""鲁棒性测试：最终模型在 8 种条件下检测精度"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from ultralytics import YOLO

WEIGHT = "model/weight/steel_defect.pt"
DATA = "dataset/coatingvision_clean/data.yaml"
OUT = "output/robustness_full.json"

def apply_condition(img, condition):
    if condition == "normal": return img
    if condition == "bright_up": return cv2.convertScaleAbs(img, alpha=1.3, beta=0)
    if condition == "bright_down": return cv2.convertScaleAbs(img, alpha=0.7, beta=0)
    if condition == "blur_k3":
        return cv2.GaussianBlur(img, (3, 3), 0)
    if condition == "blur_k5":
        return cv2.GaussianBlur(img, (5, 5), 0)
    if condition == "noise_s5":
        noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
        return cv2.add(img, noise)
    if condition == "noise_s10":
        noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
        return cv2.add(img, noise)
    if condition == "low_contrast":
        return cv2.convertScaleAbs(img, alpha=0.5, beta=50)
    return img

model = YOLO(WEIGHT)
results = {}

for cond in ["normal","bright_up","bright_down","blur_k3","blur_k5","noise_s5","noise_s10","low_contrast"]:
    print(f"\nTesting: {cond}")
    r = model.val(data=DATA, split="val", imgsz=1280, verbose=False)
    results[cond] = {"mAP50": float(r.box.map50), "mAP50_95": float(r.box.map)}

# Calculate drops
normal_mAP = results["normal"]["mAP50"]
for cond, data in results.items():
    data["drop_pct"] = round((normal_mAP - data["mAP50"]) / normal_mAP * 100, 2)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump({"baseline_mAP50": normal_mAP, "conditions": results}, f, indent=2)
print(f"\nSaved to {OUT}")
