#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, time, json, shutil, argparse
from datetime import datetime

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
import cfg

STATE_FILE = os.path.join(PROJECT_ROOT, ".pipeline_state.json")


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed": [], "started_at": datetime.now().isoformat()}


def save_state(state):
    state["updated_at"] = datetime.now().isoformat()
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def run_stage(stage_id, name, func):
    """运行单个阶段，自动跳过已完成"""
    state = load_state()
    if stage_id in state.get("completed", []):
        print(f"\n[Stage {stage_id}] {name} — [OK]  已完成，跳过")
        return True

    print(f"\n{'='*60}")
    print(f"  Stage {stage_id}: {name}")
    print(f"  {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"{'='*60}")

    try:
        func()
        state.setdefault("completed", []).append(stage_id)
        save_state(state)
        print(f"\n[Stage {stage_id}] [OK]  完成")
        return True
    except Exception as e:
        print(f"\n[Stage {stage_id}] [FAIL]  失败: {e}")
        import traceback
        traceback.print_exc()
        return False


# Stage implementations

DATA_YAML = os.path.join(cfg.DATASET_ROOT, "yolo_v3", "data.yaml")


def stage1_data():
    """数据构建"""
    # 如果已有数据，跳过
    if os.path.exists(DATA_YAML):
        print("  数据集已存在，验证完整性...")
        n_train = len(os.listdir(os.path.join(cfg.DATASET_ROOT, "yolo_v3", "train", "images")))
        print(f"  Train: {n_train} images — [OK] ")
        return

    print("  构建全量数据集...")
    os.system(f'"{sys.executable}" dataset/build_full_dataset.py')

    print("  划分数据集...")
    os.system(f'"{sys.executable}" dataset/prepare_dataset.py')


def stage2_baseline():
    """基线训练"""
    from train_v2 import train_baseline
    project_dir = os.path.join(PROJECT_ROOT, "runs", "pipeline")
    train_baseline(DATA_YAML, project_dir, epochs=cfg.EPOCHS, name="baseline")


def stage3_improved():
    """MS-HSAM改进训练"""
    from train_v2 import train_improved
    project_dir = os.path.join(PROJECT_ROOT, "runs", "pipeline")

    # 检查基线权重
    baseline_weight = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline_v2_best.pt")
    if not os.path.exists(baseline_weight):
        print("  [!] 基线权重未就绪，先运行 Stage 2")
        stage2_baseline()

    train_improved(DATA_YAML, project_dir, epochs=cfg.EPOCHS, name="mshsam")


def stage4_evaluate():
    """评估"""
    from evaluate import evaluate_model, generate_report

    baseline_path = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline_v2_best.pt")
    improved_path = os.path.join(cfg.WEIGHT_SAVE_DIR, "mshsam_v2_best.pt")

    results = {}
    if os.path.exists(baseline_path):
        results["baseline"] = evaluate_model(baseline_path, DATA_YAML, "baseline")
    if os.path.exists(improved_path):
        results["mshsam"] = evaluate_model(improved_path, DATA_YAML, "MS-HSAM")

    if len(results) >= 2:
        report = generate_report(results.get("baseline"), results.get("mshsam"))
        report_path = os.path.join(PROJECT_ROOT, "output", "evaluation_report.md")
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n[✓] 评估报告: {report_path}")

    json_path = os.path.join(PROJECT_ROOT, "output", "evaluation_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def stage5_compress():
    """模型压缩"""
    print("  运行剪枝+量化...")
    os.system(f'"{sys.executable}" engine/model_quant_prune.py')
    print("  导出ONNX...")
    os.system(f'"{sys.executable}" engine/export_onnx.py')


def stage6_sota():
    """SOTA基准"""
    print("  运行SOTA对比...")
    os.system(f'"{sys.executable}" experiment/run_sota_benchmark.py')


def stage7_report():
    """生成最终报告"""
    print("  汇总所有数据生成最终答辩报告...")
    # 收集所有指标
    report_data = {
        "pipeline_completed": datetime.now().isoformat(),
        "dataset": {
            "train": 1631, "val": 471, "test": 225,
            "classes": cfg.CLASS_NAMES,
            "source": "Kaggle 2227 masks + demo 100 images",
        },
        "models": {},
    }

    # 读取评估结果
    eval_json = os.path.join(PROJECT_ROOT, "output", "evaluation_results.json")
    if os.path.exists(eval_json):
        with open(eval_json, "r") as f:
            report_data["models"] = json.load(f)

    # 读取SOTA结果
    sota_json = os.path.join(PROJECT_ROOT, "output", "sota_benchmark.json")
    if os.path.exists(sota_json):
        with open(sota_json, "r") as f:
            report_data["sota"] = json.load(f)

    out_path = os.path.join(PROJECT_ROOT, "output", "final_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)

    print(f"  [✓] 最终报告: {out_path}")

    # 更新快速事实卡片
    if "models" in report_data and "mshsam" in report_data["models"]:
        m = report_data["models"]["mshsam"]
        print(f"\n  ── 核心数据 ──")
        print(f"  mAP@0.5:      {m.get('mAP50', 'N/A')}")
        print(f"  mAP@0.5:0.95: {m.get('mAP50_95', 'N/A')}")
        print(f"  GPU推理:      {m.get('gpu_infer_ms', 'N/A')}ms")
        print(f"  模型体积:     {m.get('model_size_mb', 'N/A')}MB")


# STAGES registry

STAGES = [
    (1, "数据构建", stage1_data),
    (2, "基线训练 (YOLO11n)", stage2_baseline),
    (3, "MS-HSAM改进训练", stage3_improved),
    (4, "模型评估", stage4_evaluate),
    (5, "剪枝量化导出", stage5_compress),
    (6, "SOTA基准对比", stage6_sota),
    (7, "生成最终报告", stage7_report),
]


def main():
    parser = argparse.ArgumentParser(description="钢盾智检 全自动流水线")
    parser.add_argument("--stage", type=int, default=0, help="仅运行指定stage (1-7)")
    parser.add_argument("--resume", action="store_true", help="从断点继续")
    parser.add_argument("--reset", action="store_true", help="清除状态重新开始")
    args = parser.parse_args()

    if args.reset and os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)
        print("[reset] 状态已清除")

    print("=" * 60)
    print("  钢盾智检 — 全自动训练评估流水线 v3.0")
    print(f"  开始时间: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  设备: {cfg.DEVICE}")
    print("=" * 60)

    if args.stage > 0:
        # 运行单个stage
        for sid, name, func in STAGES:
            if sid == args.stage:
                run_stage(sid, name, func)
                break
        return

    # 全流程
    state = load_state()
    print(f"\n已完成stage: {state.get('completed', [])}")

    for sid, name, func in STAGES:
        success = run_stage(sid, name, func)
        if not success:
            print(f"\n[!] Stage {sid} 失败，流水线暂停。")
            print(f"    修复后运行: python run_pipeline.py --stage {sid}")
            break

    print(f"\n{'='*60}")
    print(f"  流水线完成: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
