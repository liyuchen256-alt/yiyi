#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

 single_img_test.py — 单张图片推理速度/精度快速测试脚本

 功能：
   - 加载训练好的模型，对单张钢材图像执行缺陷检测
   - 打印所有检出缺陷信息（类别、置信度、bbox、毫米尺寸）
   - 统计推理耗时（预处理+推理+后处理）
   - 快速调参验证精度

 
   python test_demo/single_img_test.py --image test.jpg
   python test_demo/single_img_test.py --image test.jpg --weight model/weight/best.pt
   python test_demo/single_img_test.py --image test.jpg --conf 0.5

 torch, ultralytics, opencv-python, cfg.py, engine/inference_engine.py

"""

import os
import sys
import argparse
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_MISSING = []
try:
    import cv2
    import numpy as np
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False
    _MISSING.append("opencv-python==4.8.1.78")

if _MISSING:
    print(f"[single_img_test] 缺失依赖: {', '.join(_MISSING)}")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg

from engine.inference_engine import DefectInferEngine


def main():
    parser = argparse.ArgumentParser(description="单张图片缺陷检测快速测试")
    parser.add_argument("--image", type=str, required=True, help="输入图像路径")
    parser.add_argument("--weight", type=str, default=None, help="模型权重路径")
    parser.add_argument("--conf", type=float, default=None, help="置信度阈值")
    parser.add_argument("--device", type=str, default=cfg.DEVICE, help="推理设备")

    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"[!] 图像不存在: {args.image}")
        return

    # 加载图像
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"[!] 无法读取图像: {args.image}")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    print("=" * 60)
    print("  单张图片缺陷检测测试")
    print("=" * 60)
    print(f"  图像: {args.image}")
    print(f"  尺寸: {img_rgb.shape[1]}×{img_rgb.shape[0]}")

    # 初始化引擎
    weight_path = args.weight or os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.QUANT_WEIGHT_NAME)
    engine = DefectInferEngine(weight_path=weight_path, device=args.device)
    if args.conf is not None:
        engine.conf_thresh = args.conf

    # 推理
    print(f"\n  执行推理...")
    t0 = time.time()
    result = engine.infer(img_rgb, os.path.basename(args.image))
    total_ms = (time.time() - t0) * 1000

    # 输出结果
    defects = result.get("defect_info", [])
    print(f"\n  ┌{'─' * 56}┐")
    print(f"  │ 检测结果: {len(defects)} 个缺陷" + " " * (39 - len(str(len(defects)))) + "│")
    print(f"  ├{'─' * 56}┤")

    for i, d in enumerate(defects):
        print(f"  │ #{i + 1} {d['cls_name']:<15} conf={d['conf']:.3f}" + " " * 15 + "│")
        print(f"  │    bbox(px): [{d['bbox'][0]:.0f}, {d['bbox'][1]:.0f}, "
              f"{d['bbox'][2]:.0f}, {d['bbox'][3]:.0f}]" + " " * 4 + "│")
        if d.get("width_mm"):
            print(f"  │    尺寸: {d['width_mm']:.3f}mm × {d['height_mm']:.3f}mm"
                  f"  ({d['area_px']:.0f}px²)" + " " * 4 + "│")

    print(f"  ├{'─' * 56}┤")
    print(f"  │ 推理耗时: {result['infer_time_ms']:.1f}ms (引擎计时)" + " " * 22 + "│")
    print(f"  │ 总耗时: {total_ms:.1f}ms (含预处理+后处理)" + " " * 19 + "│")
    print(f"  │ 特征向量: {result['feature_vector'].shape[0]}维" + " " * 29 + "│")
    print(f"  └{'─' * 56}┘")

    # 统计
    stats = engine.get_stats()
    print(f"\n  引擎统计: {stats['total_inferences']}次推理, "
          f"平均{stats['avg_time_ms']}ms, FPS={stats['fps']}")

    if stats["alarms"] > 0:
        print(f"  ⚠ 告警次数: {stats['alarms']} (超时>150ms)")

    print("\n  测试完成")


if __name__ == "__main__":
    main()
