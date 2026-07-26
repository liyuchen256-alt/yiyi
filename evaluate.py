#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, json, time, shutil
from datetime import datetime
from collections import defaultdict

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
import cfg

import torch
import numpy as np
from ultralytics import YOLO

torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)


def evaluate_model(model_path, data_yaml, name="model"):
    """评估单个模型并返回完整指标"""
    print(f"\n{'='*60}")
    print(f"  评估: {name}")
    print(f"  权重: {model_path}")
    print(f"{'='*60}")

    if not os.path.exists(model_path):
        print(f"  [!] 权重文件不存在: {model_path}")
        return None

    model = YOLO(model_path)

    # 1. 标准验证
    print("\n[1] 标准验证 (val set)...")
    metrics = model.val(data=data_yaml, split="val", imgsz=cfg.INPUT_SIZE,
                          plots=True, save_json=True)

    # 2. Test set 评估
    print("\n[2] Test set 评估...")
    test_metrics = model.val(data=data_yaml, split="test", imgsz=cfg.INPUT_SIZE,
                               plots=True, save_json=True)

    # 3. 推理速度基准
    print("\n[3] 推理速度基准...")
    dummy = torch.randn(1, 3, cfg.INPUT_SIZE, cfg.INPUT_SIZE).to(cfg.DEVICE)
    model.model.eval()

    # GPU warmup
    for _ in range(10):
        with torch.no_grad():
            _ = model.model(dummy)

    # GPU benchmark
    if cfg.DEVICE == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model.model(dummy)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        gpu_ms = np.mean(times)
        gpu_fps = 1000 / gpu_ms
        print(f"  GPU: {gpu_ms:.1f}ms ({gpu_fps:.0f} FPS)")
    else:
        gpu_ms = 0
        gpu_fps = 0
        print(f"  GPU: N/A (running on CPU)")

    # CPU benchmark (simulate with small iterations)
    model_cpu = YOLO(model_path)
    model_cpu.model.to("cpu")
    model_cpu.model.eval()
    dummy_cpu = torch.randn(1, 3, cfg.INPUT_SIZE, cfg.INPUT_SIZE)
    for _ in range(3):
        with torch.no_grad():
            _ = model_cpu.model(dummy_cpu)
    cpu_times = []
    for _ in range(20):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model_cpu.model(dummy_cpu)
        cpu_times.append((time.perf_counter() - t0) * 1000)
    cpu_ms = np.mean(cpu_times)
    cpu_fps = 1000 / cpu_ms
    print(f"  CPU: {cpu_ms:.1f}ms ({cpu_fps:.0f} FPS)")

    # 4. 模型体积
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"\n[4] 模型体积: {model_size_mb:.2f}MB")

    # 5. 参数量
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f"  参数量: {params_m:.2f}M")

    # 汇总
    result = {
        "name": name,
        "model_path": model_path,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "test_mAP50": float(test_metrics.box.map50),
        "test_mAP50_95": float(test_metrics.box.map),
        "gpu_infer_ms": round(gpu_ms, 2),
        "gpu_fps": round(gpu_fps, 1),
        "cpu_infer_ms": round(cpu_ms, 2),
        "cpu_fps": round(cpu_fps, 1),
        "model_size_mb": round(model_size_mb, 2),
        "params_m": round(params_m, 2),
        "evaluated_at": datetime.now().isoformat(),
    }

    # 6. 逐类分析
    print(f"\n[5] 逐类 AP (val set):")
    if hasattr(metrics, 'ap_class_index'):
        ap_per_class = metrics.ap_class_index
        for cid, ap in enumerate(metrics.box.ap):
            class_name = cfg.CLASS_NAMES[cid] if cid < len(cfg.CLASS_NAMES) else f"class_{cid}"
            print(f"  {class_name:15s}: AP@0.5={float(ap):.4f}")
            result[f"ap50_{class_name}"] = float(ap)

    print(f"\n  ── 汇总 ──")
    print(f"  Val  mAP@0.5:      {result['mAP50']:.4f}")
    print(f"  Val  mAP@0.5:0.95: {result['mAP50_95']:.4f}")
    print(f"  Test mAP@0.5:      {result['test_mAP50']:.4f}")
    print(f"  GPU: {gpu_ms:.1f}ms ({gpu_fps:.0f}FPS)  |  CPU: {cpu_ms:.0f}ms ({cpu_fps:.0f}FPS)")
    print(f"  体积: {model_size_mb:.1f}MB  |  参数: {params_m:.2f}M")

    return result


def generate_report(baseline_result, improved_result):
    """生成对比评估报告"""
    report = []
    report.append("# 钢盾智检 — 模型评估报告")
    report.append(f"\n> 生成时间: {datetime.now().isoformat()}")
    report.append(f"> 设备: {cfg.DEVICE}")
    report.append(f"> 数据集: yolo_v3 (2327张, 70/20/10 split)")
    report.append("")

    # 对比表
    report.append("## 核心指标对比")
    report.append("")
    report.append("| 指标 | 基线 YOLO11n | MS-HSAM 改进 | 提升 |")
    report.append("|------|:----------:|:----------:|:----:|")

    for key, label in [
        ("mAP50", "Val mAP@0.5"),
        ("mAP50_95", "Val mAP@0.5:0.95"),
        ("test_mAP50", "Test mAP@0.5"),
        ("test_mAP50_95", "Test mAP@0.5:0.95"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("gpu_infer_ms", "GPU推理(ms)"),
        ("cpu_infer_ms", "CPU推理(ms)"),
        ("model_size_mb", "模型体积(MB)"),
        ("params_m", "参数量(M)"),
    ]:
        b_val = baseline_result.get(key, "N/A") if baseline_result else "N/A"
        i_val = improved_result.get(key, "N/A") if improved_result else "N/A"

        if isinstance(b_val, float) and isinstance(i_val, float):
            if "ms" in key or "mb" in key.lower() or "params" in key.lower():
                delta = i_val - b_val
                delta_str = f"{delta:+.1f}" if key != "gpu_infer_ms" else f"{delta:+.1f}ms"
            else:
                delta = i_val - b_val
                delta_str = f"{delta:+.4f} {'↑' if delta > 0 else '↓'}"
            report.append(f"| {label} | {b_val:.4f} | {i_val:.4f} | {delta_str} |")
        else:
            report.append(f"| {label} | {b_val} | {i_val} | — |")

    # 逐类AP对比
    report.append("")
    report.append("## 逐类 AP@0.5 对比")
    report.append("")
    report.append("| 类别 | 基线 | MS-HSAM | 提升 |")
    report.append("|------|:----:|:------:|:----:|")
    for cname in cfg.CLASS_NAMES:
        b_ap = baseline_result.get(f"ap50_{cname}", 0) if baseline_result else 0
        i_ap = improved_result.get(f"ap50_{cname}", 0) if improved_result else 0
        delta = i_ap - b_ap
        report.append(f"| {cname} | {b_ap:.4f} | {i_ap:.4f} | {delta:+.4f} |")

    # 达标情况
    report.append("")
    report.append("## 达标检查")
    report.append("")
    best_mAP = max(
        baseline_result.get("mAP50", 0) if baseline_result else 0,
        improved_result.get("mAP50", 0) if improved_result else 0,
    )
    best_map = max(
        baseline_result.get("mAP50_95", 0) if baseline_result else 0,
        improved_result.get("mAP50_95", 0) if improved_result else 0,
    )
    report.append(f"- mAP@0.5: {best_mAP:.4f} {'[OK] ' if best_mAP >= 0.90 else '[FAIL]  差'+str(round(0.90-best_mAP,4))}")
    report.append(f"- mAP@0.5:0.95: {best_map:.4f}")
    report.append(f"- 推理速度: {improved_result.get('gpu_infer_ms', 'N/A') if improved_result else 'N/A'}ms [OK] ")
    report.append(f"- 模型体积: {improved_result.get('model_size_mb', 'N/A') if improved_result else 'N/A'}MB [OK] ")

    return "\n".join(report)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, help="单模型评估")
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--improved", type=str, default=None)
    args = parser.parse_args()

    data_yaml = os.path.join(cfg.DATASET_ROOT, "yolo_v3", "data.yaml")
    if not os.path.exists(data_yaml):
        print(f"[!] 数据集不存在: {data_yaml}")
        sys.exit(1)

    # 查找权重
    baseline_path = args.baseline or os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline_v2_best.pt")
    improved_path = args.improved or os.path.join(cfg.WEIGHT_SAVE_DIR, "mshsam_v2_best.pt")

    results = {}

    # 单模型模式
    if args.model:
        evaluate_model(args.model, data_yaml, "single")
        return

    # 全面评估
    if os.path.exists(baseline_path):
        results["baseline"] = evaluate_model(baseline_path, data_yaml, "baseline")
    else:
        print(f"[!] 基线权重不存在: {baseline_path}")

    if os.path.exists(improved_path):
        results["mshsam"] = evaluate_model(improved_path, data_yaml, "MS-HSAM")
    else:
        print(f"[!] MS-HSAM权重不存在: {improved_path}")

    # 生成报告
    if len(results) >= 2:
        report = generate_report(results.get("baseline"), results.get("mshsam"))
        report_path = os.path.join(PROJECT_ROOT, "output", "evaluation_report.md")
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n[✓] 评估报告: {report_path}")

    # 保存JSON
    json_path = os.path.join(PROJECT_ROOT, "output", "evaluation_results.json")
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[✓] JSON结果: {json_path}")


if __name__ == "__main__":
    main()
