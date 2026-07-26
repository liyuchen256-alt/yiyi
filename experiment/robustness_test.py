#!/usr/bin/env python3
"""Stage O: Robustness testing under 8 conditions."""
import os, sys, json, time
import numpy as np
import cv2

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
import cfg

OUTPUT = "output/robustness_full.json"

CONDITIONS = {
    "normal": lambda img: img,
    "bright_plus30": lambda img: np.clip(img.astype(np.float32) * 1.3, 0, 255).astype(np.uint8),
    "dark_minus30": lambda img: np.clip(img.astype(np.float32) * 0.7, 0, 255).astype(np.uint8),
    "blur_k3": lambda img: cv2.GaussianBlur(img, (3, 3), 0),
    "blur_k5": lambda img: cv2.GaussianBlur(img, (5, 5), 0),
    "noise_s5": lambda img: np.clip(img.astype(np.float32) + np.random.randn(*img.shape) * 5, 0, 255).astype(np.uint8),
    "noise_s10": lambda img: np.clip(img.astype(np.float32) + np.random.randn(*img.shape) * 10, 0, 255).astype(np.uint8),
    "low_contrast": lambda img: np.clip((img.astype(np.float32) - 128) * 0.5 + 128, 0, 255).astype(np.uint8),
}


def test_robustness(weight_path, data_yaml, conditions=None):
    """Test model robustness under all conditions."""
    from ultralytics import YOLO

    if conditions is None:
        conditions = CONDITIONS

    model = YOLO(weight_path)
    results = {}

    # Baseline (normal)
    print("Testing: normal...")
    metrics_normal = model.val(data=data_yaml, split="val", imgsz=640, device="0", workers=0, plots=False)
    normal_map50 = float(metrics_normal.box.map50)

    results["normal"] = {
        "mAP50": normal_map50,
        "mAP50_95": float(metrics_normal.box.map),
        "precision": float(metrics_normal.box.mp),
        "recall": float(metrics_normal.box.mr),
    }

    # Test each condition by modifying validation images
    val_img_dir = data_yaml.replace("data.yaml", "val/images")
    if not os.path.isdir(val_img_dir):
        val_img_dir = os.path.join(os.path.dirname(data_yaml), "val", "images")

    if os.path.isdir(val_img_dir):
        for cond_name, cond_fn in conditions.items():
            if cond_name == "normal":
                continue

            print(f"Testing: {cond_name}...")
            # Create temp val directory with augmented images
            tmp_dir = f"dataset/_robustness_tmp/{cond_name}"
            tmp_img = f"{tmp_dir}/images"
            tmp_lbl = f"{tmp_dir}/labels"
            os.makedirs(tmp_img, exist_ok=True)
            os.makedirs(tmp_lbl, exist_ok=True)

            val_lbl_dir = data_yaml.replace("data.yaml", "val/labels")
            for img_f in os.listdir(val_img_dir):
                if not img_f.lower().endswith((".jpg", ".png", ".jpeg")):
                    continue
                img = cv2.imread(os.path.join(val_img_dir, img_f))
                if img is None:
                    continue
                aug_img = cond_fn(img)
                cv2.imwrite(os.path.join(tmp_img, img_f), aug_img)
                # Copy label
                base = os.path.splitext(img_f)[0]
                lbl_src = os.path.join(val_lbl_dir, f"{base}.txt")
                if os.path.exists(lbl_src):
                    import shutil
                    shutil.copy2(lbl_src, os.path.join(tmp_lbl, f"{base}.txt"))

            # Create temp data.yaml
            import shutil
            tmp_yaml = f"{tmp_dir}/data.yaml"
            abs_tmp = os.path.abspath(tmp_dir).replace("\\", "/")
            with open(tmp_yaml, "w") as f:
                f.write(f"path: {abs_tmp}\ntrain: {abs_tmp}/images\nval: {abs_tmp}/images\nnc: 5\nnames:\n")
                for i, n in enumerate(cfg.CLASS_NAMES):
                    f.write(f"  {i}: {n}\n")

            metrics = model.val(data=tmp_yaml, split="val", imgsz=640, device="0", workers=0, plots=False)
            cond_map50 = float(metrics.box.map50)

            results[cond_name] = {
                "mAP50": cond_map50,
                "mAP50_95": float(metrics.box.map),
                "drop_mAP50": round(normal_map50 - cond_map50, 4),
                "drop_percent": round((normal_map50 - cond_map50) / max(normal_map50, 0.01) * 100, 1),
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
            }

            # Cleanup
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Summary
    max_drop = max(r.get("drop_mAP50", 0) for r in results.values() if "drop_mAP50" in r)
    results["summary"] = {
        "normal_mAP50": normal_map50,
        "max_drop_mAP50": max_drop,
        "max_drop_percent": round(max_drop / max(normal_map50, 0.01) * 100, 1),
    }

    os.makedirs("output", exist_ok=True)
    json.dump(results, open(OUTPUT, "w"), indent=2)
    print(f"\nSaved: {OUTPUT}")
    print(f"Normal: mAP50={normal_map50:.4f}, Max drop: {max_drop:.4f} ({results['summary']['max_drop_percent']}%)")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight", default=None, help="Model weight path")
    parser.add_argument("--data", default="dataset/yolo_v3/data.yaml")
    args = parser.parse_args()

    weight = args.weight or os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME)
    if not os.path.exists(weight):
        weight = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline_v2_best.pt")
    if not os.path.exists(weight):
        print(f"No weight found")
        sys.exit(1)

    test_robustness(weight, args.data)
