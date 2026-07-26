#!/usr/bin/env python3
"""一键演示脚本：加载最佳模型，对验证集图片进行缺陷检测并可视化。"""
import os, sys, cv2, argparse
from pathlib import Path

PROJECT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

import cfg
from engine.inference_engine import DefectInferEngine


def main():
    parser = argparse.ArgumentParser(description="钢盾智检 一键缺陷检测演示")
    parser.add_argument("--weight", default=None, help="模型路径（默认 steel_defect.pt）")
    parser.add_argument("--images", default=None, help="图像目录（默认 val/images）")
    parser.add_argument("--output", default="output/demo", help="输出目录")
    parser.add_argument("--max", type=int, default=5, dest="max_imgs", help="最大图像数")
    parser.add_argument("--no-save", action="store_true", help="不保存标注图片")
    parser.add_argument("--cpu", action="store_true", help="CPU 推理")
    args = parser.parse_args()

    weight_path = args.weight or os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME)
    if not os.path.exists(weight_path):
        weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline_v2_best.pt")
    print(f"[Demo] 模型: {weight_path}")

    device = "cpu" if args.cpu else cfg.DEVICE
    engine = DefectInferEngine(weight_path=weight_path, device=device)
    print(f"[Demo] 设备: {device}")

    img_dir = args.images or os.path.join(PROJECT, "dataset", "yolo_v3", "val", "images")
    imgs = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    imgs = imgs[:args.max_imgs]
    print(f"[Demo] 图像: {img_dir} ({len(imgs)} 张)\n")

    os.makedirs(args.output, exist_ok=True)
    total_defects, total_time = 0, 0

    for i, fname in enumerate(imgs):
        img_path = os.path.join(img_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"  [{i+1}/{len(imgs)}] {fname} — 跳过")
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = engine.infer(img_rgb, fname)

        defects = result.get("defect_info", [])
        infer_ms = result.get("infer_time_ms", 0)
        total_defects += len(defects)
        total_time += infer_ms

        print(f"  [{i+1}/{len(imgs)}] {fname}: {len(defects)} 缺陷, {infer_ms:.0f}ms")
        for d in defects[:6]:
            bbox = d.get('bbox', [0,0,0,0])
            print(f"         {d.get('cls_name','?'):<15} conf={d.get('conf',0):.2f} "
                  f"box=[{bbox[0]:.0f},{bbox[1]:.0f},{bbox[2]:.0f},{bbox[3]:.0f}]")
        if len(defects) > 6:
            print(f"         ... +{len(defects)-6} 个")

        if not args.no_save:
            annotated = result.get("annotated_image")
            if annotated is not None:
                out_path = os.path.join(args.output, f"demo_{fname}")
                cv2.imwrite(out_path, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

    avg_time = total_time / max(len(imgs), 1)
    print(f"\n{'='*50}")
    print(f"  完成: {len(imgs)} 张, {total_defects} 缺陷, {avg_time:.0f}ms/张")
    if not args.no_save:
        print(f"  标注图: {os.path.abspath(args.output)}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
