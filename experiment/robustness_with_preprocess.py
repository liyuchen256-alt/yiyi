#!/usr/bin/env python3
"""Robustness test with preprocessing — verify CLAHE/deblur/denoise reduce perturbation impact."""
import cv2, numpy as np, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cfg
from ultralytics import YOLO
from pathlib import Path

OUTPUT_FILE = os.path.join(cfg.PROJECT_ROOT, 'output', 'robustness_with_preprocess.json')

def preprocess_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)

def preprocess_deblur(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if lap_var < 100:
        psf = np.ones((3,3)) / 9
        return cv2.filter2D(img, -1, psf)
    return img

def preprocess_denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 7, 21)

PREPROCESSORS = {
    'low_contrast': preprocess_clahe,
    'blur': preprocess_deblur,
    'noise': preprocess_denoise,
}

def main():
    model = YOLO(os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME))
    data_dir = os.path.join(cfg.DATASET_ROOT, 'kaggle_data', 'segmentation', 'images')
    imgs = list(Path(data_dir).glob('*.jpg'))[:50]

    results = {}
    for condition, preproc_fn in PREPROCESSORS.items():
        raw_det = 0; pp_det = 0
        for imp in imgs:
            img = cv2.imread(str(imp))
            if img is None: continue
            r1 = model(img, imgsz=640, conf=0.15, verbose=False)
            raw_det += len(r1[0].boxes) if r1[0].boxes else 0
            pp_img = preproc_fn(img)
            r2 = model(pp_img, imgsz=640, conf=0.15, verbose=False)
            pp_det += len(r2[0].boxes) if r2[0].boxes else 0
        improvement = 100*(pp_det - raw_det)/max(raw_det, 1)
        results[condition] = {'raw_detections': raw_det, 'with_preprocess': pp_det, 'improvement_pct': round(improvement, 1)}
        print(f'{condition}: {raw_det} → {pp_det} detections ({improvement:+.1f}%)')

    with open(OUTPUT_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Saved: {OUTPUT_FILE}')

if __name__ == '__main__':
    main()
