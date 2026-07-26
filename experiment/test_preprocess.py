#!/usr/bin/env python3
"""Robustness preprocessing comparison test."""
import os, sys, json, cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg

from engine.preprocess_robust import auto_preprocess


def add_low_contrast(img):
    return cv2.convertScaleAbs(img, alpha=0.4, beta=0)


def add_noise(img, std=30):
    noise = np.random.randn(*img.shape).astype(np.float32) * std
    noisy = img.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy


def add_blur(img, kernel=7):
    return cv2.GaussianBlur(img, (kernel, kernel), 0)


def main():
    # Find a test image
    test_img_dir = os.path.join(PROJECT_ROOT, "dataset", "NEU-DET_download", "NEU-DET", "test", "images")
    test_imgs = [f for f in os.listdir(test_img_dir) if f.lower().endswith(('.jpg', '.png', '.bmp'))][:5]

    # Load detector
    from engine.inference_engine import DefectInferEngine
    weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME)
    if not os.path.exists(weight_path):
        weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline.pt")
    print(f"Using weight: {weight_path}")
    detector = DefectInferEngine(weight_path=weight_path)

    perturbations = [
        ("low_contrast", lambda x: add_low_contrast(x)),
        ("noise_30", lambda x: add_noise(x, 30)),
        ("blur_7", lambda x: add_blur(x, 7)),
    ]

    all_results = []

    for img_name in test_imgs:
        img_path = os.path.join(test_img_dir, img_name)
        test_img = cv2.imread(img_path)
        if test_img is None:
            continue

        for pert_name, pert_fn in perturbations:
            perturbed = pert_fn(test_img)

            # Without preprocessing
            raw_result = detector.infer(perturbed)
            raw_count = len(raw_result.get("defect_info", []))

            # With auto preprocessing
            processed, ops = auto_preprocess(perturbed)
            proc_result = detector.infer(processed)
            proc_count = len(proc_result.get("defect_info", []))

            entry = {
                "image": img_name,
                "perturbation": pert_name,
                "no_preprocess_detections": raw_count,
                "with_preprocess_detections": proc_count,
                "applied_ops": ops,
                "improvement": f"{proc_count - raw_count:+d}",
            }
            all_results.append(entry)
            print(f"  {img_name} | {pert_name:12s}: {raw_count}→{proc_count} ({ops})")

    # Summary
    summary = {}
    for pert_name, _ in perturbations:
        pert_results = [r for r in all_results if r["perturbation"] == pert_name]
        raw_avg = np.mean([r["no_preprocess_detections"] for r in pert_results])
        proc_avg = np.mean([r["with_preprocess_detections"] for r in pert_results])
        summary[pert_name] = {
            "avg_no_preprocess": round(float(raw_avg), 2),
            "avg_with_preprocess": round(float(proc_avg), 2),
            "avg_improvement_pct": f"{(proc_avg - raw_avg) / max(raw_avg, 1) * 100:+.1f}%",
        }

    output = {
        "description": "Robustness test: 5 images × 3 perturbations, with/without auto preprocessing",
        "per_image_results": all_results,
        "summary": summary,
    }

    os.makedirs(os.path.join(PROJECT_ROOT, "output"), exist_ok=True)
    save_path = os.path.join(PROJECT_ROOT, "output", "robustness_preprocessed.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n=== Summary ===")
    for pert, s in summary.items():
        print(f"  {pert:12s}: {s['avg_no_preprocess']} → {s['avg_with_preprocess']} ({s['avg_improvement_pct']})")
    print(f"\nSaved: {save_path}")


if __name__ == "__main__":
    main()
