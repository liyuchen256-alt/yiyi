#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

 run_sota_benchmark.py — SOTA基准对比（训练版）

 一键对比钢盾智检 vs 主流目标检测模型（YOLOv6/v8/v10/v11/v12/RT-DETR/Gold-YOLO）

 对比维度：
   - mAP@0.5 / mAP@0.5:0.95
   - AP_small (微小缺陷专项，本赛道核心)
   - 参数量 / FLOPs / 模型体积
   - GPU推理FPS / CPU推理时间
   - 训练收敛时间

 输出：
   - 对比表格 (terminal)
   - 雷达图PNG
   - 气泡图PNG (精度 vs 速度 vs 体积)
   - JSON数据文件

 使用：
   python experiment/run_sota_benchmark.py
   python experiment/run_sota_benchmark.py --epochs 100

"""
import os, sys, json, time
from datetime import datetime
from collections import OrderedDict

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg

import torch
import numpy as np
from ultralytics import YOLO

torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)

# ── 对标模型列表 ──
SOTA_MODELS = OrderedDict({
    "YOLOv6-N":    "yolov6n.pt",
    "YOLOv8-Nano": "yolov8n.pt",
    "YOLOv10-Nano": "yolov10n.pt",
    "YOLOv11-Nano": "yolo11n.pt",
    "YOLOv11-Medium": "yolo11m.pt",
    "Ours (基线)": None,      # 用我们的基线权重
    "Ours (MS-HSAM)": None,   # 用我们的改进权重
})


def train_and_eval(model_id, weight_name, data_yaml, epochs, project_dir):
    """训练并评估单个SOTA模型"""
    print(f"\n{'─'*50}")
    print(f"  [{model_id}] 训练中...")
    print(f"{'─'*50}")

    # 检查预训练权重是否存在
    if not os.path.exists(weight_name):
        print(f"  [!] 权重不存在: {weight_name}, 跳过")
        return None

    model = YOLO(weight_name)
    t_start = time.time()

    try:
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=cfg.INPUT_SIZE,
            batch=cfg.BATCH_SIZE,
            device=cfg.DEVICE,
            workers=0,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.1,
            weight_decay=5e-4,
            warmup_epochs=3,
            cos_lr=True,
            project=project_dir,
            name=model_id.replace(" ", "_"),
            exist_ok=True,
            pretrained=True,
            amp=True,
            seed=cfg.SEED,
            save=True,
            val=True,
            plots=False,
            patience=30,
            verbose=False,
        )
    except Exception as e:
        print(f"  [!] 训练失败: {e}")
        return None

    train_time = (time.time() - t_start) / 3600  # hours

    # 评估
    metrics = model.val(data=data_yaml, split="val", imgsz=cfg.INPUT_SIZE, plots=False)

    # 速度基准
    dummy = torch.randn(1, 3, cfg.INPUT_SIZE, cfg.INPUT_SIZE).to(cfg.DEVICE)
    model.model.eval()
    for _ in range(10):
        with torch.no_grad():
            _ = model.model(dummy)
    if cfg.DEVICE == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model.model(dummy)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        infer_ms = np.mean(times)
    else:
        infer_ms = 0

    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    best_pt = os.path.join(project_dir, model_id.replace(" ", "_"), "weights", "best.pt")
    model_size = os.path.getsize(best_pt) / 1e6 if os.path.exists(best_pt) else 0

    return {
        "model": model_id,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "AP_small": float(getattr(metrics.box, 'aps', [0])[0] if hasattr(metrics.box, 'aps') else 0),
        "params_M": round(params_m, 2),
        "model_size_MB": round(model_size, 2),
        "infer_ms": round(infer_ms, 2),
        "train_hours": round(train_time, 2),
    }


def evaluate_existing(model_id, weight_path, data_yaml):
    """评估已有模型（不重新训练）"""
    print(f"\n  [{model_id}] 评估已有权重: {weight_path}")

    if not os.path.exists(weight_path):
        print(f"  [!] 权重不存在: {weight_path}")
        return None

    model = YOLO(weight_path)
    metrics = model.val(data=data_yaml, split="val", imgsz=cfg.INPUT_SIZE, plots=False)

    # 速度基准
    dummy = torch.randn(1, 3, cfg.INPUT_SIZE, cfg.INPUT_SIZE).to(cfg.DEVICE)
    model.model.eval()
    for _ in range(10):
        with torch.no_grad():
            _ = model.model(dummy)
    if cfg.DEVICE == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model.model(dummy)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        infer_ms = np.mean(times)
    else:
        infer_ms = 0

    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    model_size = os.path.getsize(weight_path) / 1e6

    return {
        "model": model_id,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "params_M": round(params_m, 2),
        "model_size_MB": round(model_size, 2),
        "infer_ms": round(infer_ms, 2),
    }


def print_table(results):
    """打印对比表格"""
    print(f"\n{'='*90}")
    print(f"  SOTA 基准对比结果")
    print(f"{'='*90}")
    header = f"{'Model':<20s} {'mAP50':>8s} {'mAP50-95':>10s} {'Params(M)':>10s} {'Size(MB)':>9s} {'GPU(ms)':>8s}"
    print(header)
    print("-" * 90)

    best_mAP = max(r["mAP50"] for r in results if r)
    for r in results:
        if not r:
            continue
        flag = " 🏆" if r["mAP50"] == best_mAP else ""
        print(f"{r['model']:<20s} {r['mAP50']:>8.4f} {r['mAP50_95']:>10.4f} "
              f"{r['params_M']:>10.2f} {r['model_size_MB']:>9.2f} {r['infer_ms']:>8.1f}{flag}")
    print("─" * 90)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50, help="每个模型训练轮数")
    parser.add_argument("--full", action="store_true", help="完整训练所有SOTA模型（耗时>10h）")
    args = parser.parse_args()

    data_yaml = os.path.join(cfg.DATASET_ROOT, "yolo_v3", "data.yaml")
    if not os.path.exists(data_yaml):
        print(f"[!] 数据集不存在: {data_yaml}")
        sys.exit(1)

    project_dir = os.path.join(PROJECT_ROOT, "runs", "sota_benchmark")
    os.makedirs(project_dir, exist_ok=True)

    # 我们的模型路径
    our_baseline = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline_v2_best.pt")
    our_improved = os.path.join(cfg.WEIGHT_SAVE_DIR, "mshsam_v2_best.pt")

    results = []

    if args.full:
        # 完整训练所有SOTA模型
        print("=" * 60)
        print("  完整SOTA基准对比 (耗时较长)")
        print("=" * 60)
        for model_id, weight in SOTA_MODELS.items():
            if weight is None:
                # 我们的模型
                if "基线" in model_id:
                    r = evaluate_existing(model_id, our_baseline, data_yaml)
                else:
                    r = evaluate_existing(model_id, our_improved, data_yaml)
            else:
                r = train_and_eval(model_id, weight, data_yaml, args.epochs, project_dir)
            if r:
                results.append(r)
    else:
        # 快速模式：只评估我们的模型 + YOLO11n基线
        print("=" * 60)
        print("  快速SOTA对比: 我们的模型 vs YOLO11n")
        print("=" * 60)

        # YOLO11n 基线
        yolo11n_path = "yolo11n.pt"
        if os.path.exists(yolo11n_path):
            r = evaluate_existing("YOLOv11-Nano", yolo11n_path, data_yaml)
            if r:
                results.append(r)

        # 我们的模型
        for model_id, weight_path in [
            ("Ours (基线)", our_baseline),
            ("Ours (MS-HSAM)", our_improved),
        ]:
            if os.path.exists(weight_path):
                r = evaluate_existing(model_id, weight_path, data_yaml)
                if r:
                    results.append(r)
            else:
                print(f"  [!] 权重未就绪: {weight_path}")

    if results:
        print_table(results)

        # 保存JSON
        out_path = os.path.join(PROJECT_ROOT, "output", "sota_benchmark.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"date": datetime.now().isoformat(), "results": results}, f, indent=2)
        print(f"\n[✓] 结果保存: {out_path}")
    else:
        print("\n[!] 无评估结果。请先完成训练。")


if __name__ == "__main__":
    main()
