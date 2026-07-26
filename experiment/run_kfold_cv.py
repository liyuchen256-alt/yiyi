#!/usr/bin/env python3
"""
3-Fold Cross-Validation for YOLO11n baseline on NEU-DET.
Produces kfold_results.json with per-fold mAP for statistical testing.

Usage: python experiment/run_kfold_cv.py --epochs 100 --batch 8
"""

import os, sys, json, shutil, argparse
from datetime import datetime

import yaml
import numpy as np
from sklearn.model_selection import KFold

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg

NEU_DET_DIR = os.path.join(PROJECT_ROOT, "dataset", "NEU-DET_download", "NEU-DET")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
KFOLD_DIR = os.path.join(PROJECT_ROOT, "runs", "kfold")


def prepare_fold(fold_idx, train_indices, val_indices):
    """Build per-fold data dirs with copy (symlinks don't work well with ultralytics on Windows)."""
    fold_dir = os.path.join(KFOLD_DIR, f"fold_{fold_idx}")
    # Clean if exists
    if os.path.exists(fold_dir):
        shutil.rmtree(fold_dir)
    os.makedirs(fold_dir, exist_ok=True)

    all_img_dir = os.path.join(NEU_DET_DIR, "train", "images")
    all_lbl_dir = os.path.join(NEU_DET_DIR, "train", "labels")
    all_images = sorted([f for f in os.listdir(all_img_dir) if f.lower().endswith(('.jpg', '.png', '.bmp'))])

    for split, indices in [("train", train_indices), ("val", val_indices)]:
        img_dir = os.path.join(fold_dir, split, "images")
        lbl_dir = os.path.join(fold_dir, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        for idx in indices:
            fname = all_images[idx]
            base = os.path.splitext(fname)[0]
            shutil.copy2(os.path.join(all_img_dir, fname), os.path.join(img_dir, fname))
            lbl_file = os.path.join(all_lbl_dir, base + ".txt")
            if os.path.exists(lbl_file):
                shutil.copy2(lbl_file, os.path.join(lbl_dir, base + ".txt"))

    data_yaml = {
        "path": os.path.abspath(fold_dir).replace("\\", "/"),
        "train": "train/images",
        "val": "val/images",
        "nc": 6,
        "names": ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"],
    }
    yaml_path = os.path.join(fold_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    return yaml_path, len(train_indices), len(val_indices)


def run_fold(fold_idx, yaml_path, epochs, batch, device="0"):
    """Train one fold and return best mAP50."""
    from ultralytics import YOLO
    import torch

    torch.cuda.empty_cache()

    model = YOLO("yolo11n.pt")

    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch,
        imgsz=640,
        device=device,
        workers=0,
        project=KFOLD_DIR,
        name=f"fold_{fold_idx}",
        exist_ok=True,
        verbose=False,
        plots=False,
        save=True,
        pretrained=True,
        optimizer="AdamW",
        cos_lr=True,
        close_mosaic=10,
        seed=cfg.SEED,
        deterministic=True,
        amp=True,
    )

    # Read best metrics from results CSV
    import pandas as pd
    csv_path = os.path.join(KFOLD_DIR, f"fold_{fold_idx}", "results.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        best_idx = df['metrics/mAP50(B)'].idxmax()
        best = df.loc[best_idx]
        best_map50 = round(float(best['metrics/mAP50(B)']), 4)
        best_map50_95 = round(float(best['metrics/mAP50-95(B)']), 4)
    else:
        # Fallback to results_dict
        best_map50 = float(results.results_dict.get("metrics/mAP50(B)", 0))
        best_map50_95 = float(results.results_dict.get("metrics/mAP50-95(B)", 0))

    torch.cuda.empty_cache()
    return best_map50, best_map50_95


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--n-folds", type=int, default=3)
    args = parser.parse_args()

    print("=" * 70)
    print(f"  {args.n_folds}-Fold CV on NEU-DET | {args.epochs} epochs x {args.n_folds} folds")
    print(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    all_img_dir = os.path.join(NEU_DET_DIR, "train", "images")
    all_images = sorted([f for f in os.listdir(all_img_dir) if f.lower().endswith(('.jpg', '.png', '.bmp'))])
    n_total = len(all_images)
    print(f"  Total images: {n_total}")

    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=cfg.SEED)
    indices = list(range(n_total))

    fold_results = []
    total_start = datetime.now()

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"\n{'─' * 60}")
        print(f"  Fold {fold_idx + 1}/{args.n_folds}")
        print(f"    Train: {len(train_idx)} | Val: {len(val_idx)}")
        print(f"    Start: {datetime.now().strftime('%H:%M:%S')}")

        yaml_path, n_train, n_val = prepare_fold(fold_idx, train_idx, val_idx)

        try:
            map50, map50_95 = run_fold(fold_idx, yaml_path, args.epochs, args.batch, args.device)
            fold_results.append({
                "fold": fold_idx,
                "train_n": n_train,
                "val_n": n_val,
                "mAP50": round(map50, 4),
                "mAP50_95": round(map50_95, 4),
                "status": "completed",
            })
            print(f"    Fold {fold_idx} mAP50={map50:.4f}, mAP50_95={map50_95:.4f}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            fold_results.append({
                "fold": fold_idx,
                "train_n": n_train,
                "val_n": n_val,
                "status": "failed",
                "error": str(e),
            })
            print(f"    Fold {fold_idx} FAILED: {e}")

    total_time = (datetime.now() - total_start).total_seconds() / 3600

    completed = [r for r in fold_results if r["status"] == "completed"]
    maps = [r["mAP50"] for r in completed] if completed else []

    summary = {
        "task": f"{args.n_folds}-fold CV, YOLO11n, NEU-DET",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_hours": round(total_time, 2),
        "folds": fold_results,
        "mean_mAP50": round(float(np.mean(maps)), 4) if maps else None,
        "std_mAP50": round(float(np.std(maps)), 4) if len(maps) > 1 else None,
        "n_completed": len(completed),
        "n_failed": len(fold_results) - len(completed),
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, "kfold_results.json")
    with open(save_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"  K-Fold CV Complete | {summary['total_hours']:.1f}h")
    print(f"  Mean mAP50: {summary['mean_mAP50']}")
    print(f"  Std:        {summary['std_mAP50']}")
    print(f"  Saved: {save_path}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
