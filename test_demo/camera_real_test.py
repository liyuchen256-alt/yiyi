#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

 camera_real_test.py — 无GUI控制台相机实时推理测速脚本

 功能：
   - 通过OpenCV读取工业相机，在控制台实时运行缺陷检测
   - 纯粹验证离线推理速度上限（无PyQt5开销）
   - 实时显示FPS、推理耗时、检出缺陷数
   - 按'q'退出，按's'截图保存

 测试目标：
   - 验证单图推理≤150ms的赛事硬性要求
   - 测量纯推理管线（采集→预处理→推理→后处理）端到端延迟
   - CPU/GPU模式下分别测试

 
   python test_demo/camera_real_test.py
   python test_demo/camera_real_test.py --camera 1 --duration 60
   python test_demo/camera_real_test.py --image_folder ./test_images  (模拟相机)

 torch, opencv-python, cfg.py, engine/inference_engine.py

"""

import os
import sys
import argparse
import time
from collections import deque
from datetime import datetime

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
    _MISSING.append("opencv-python==4.8.1.78")

if _MISSING:
    print(f"[camera_real_test] 缺失依赖: {', '.join(_MISSING)}")
    print(f"    请运行: pip install {' '.join(_MISSING)}")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg

from engine.inference_engine import DefectInferEngine


def main():
    parser = argparse.ArgumentParser(description="控制台相机实时推理测速")
    parser.add_argument("--camera", type=int, default=0, help="相机ID")
    parser.add_argument("--weight", type=str, default=None, help="模型权重路径")
    parser.add_argument("--duration", type=int, default=0, help="运行时长(秒, 0=无限)")
    parser.add_argument("--image_folder", type=str, default=None, help="用文件夹模拟相机")
    parser.add_argument("--device", type=str, default=cfg.DEVICE)

    args = parser.parse_args()

    print("=" * 60)
    print("  控制台相机实时推理测速")
    print("=" * 60)
    print(f"  设备: {args.device}")
    print(f"  相机ID: {args.camera}")
    print(f"  超时阈值: {cfg.MAX_ALLOW_INFER_MS}ms")
    print(f"  按 'q' 退出 | 按 's' 截图 | 按 'p' 暂停/继续")

    # 初始化引擎
    weight_path = args.weight or os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.QUANT_WEIGHT_NAME)
    engine = DefectInferEngine(weight_path=weight_path, device=args.device)

    # 打开相机或加载图像文件夹
    if args.image_folder and os.path.isdir(args.image_folder):
        from pathlib import Path
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        image_paths = sorted([str(p) for p in Path(args.image_folder).rglob("*")
                              if p.suffix.lower() in exts])
        print(f"  模拟相机: {len(image_paths)} 张图像")
        use_camera = False
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print(f"[!] 无法打开相机 (ID={args.camera})")
            print("    使用 --image_folder 指定图像文件夹模拟相机")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAMERA_FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAMERA_FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, cfg.CAMERA_FPS)
        print(f"  相机已连接: {cfg.CAMERA_FRAME_WIDTH}×{cfg.CAMERA_FRAME_HEIGHT} @ {cfg.CAMERA_FPS}fps")
        use_camera = True

    # 统计窗口
    times_window = deque(maxlen=100)
    alarm_count = 0
    frame_count = 0
    start_time = time.time()
    paused = False
    img_idx = 0

    try:
        while True:
            if use_camera:
                ret, frame = cap.read()
                if not ret:
                    print("[!] 相机读取失败")
                    break
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                if img_idx >= len(image_paths):
                    img_idx = 0  # 循环
                img_rgb = cv2.imread(image_paths[img_idx])
                if img_rgb is not None:
                    img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)
                else:
                    img_idx += 1
                    continue

            if not paused:
                # 推理
                t0 = time.time()
                result = engine.infer(img_rgb, f"frame_{frame_count:06d}")
                elapsed = (time.time() - t0) * 1000
                times_window.append(elapsed)
                frame_count += 1

                if elapsed > cfg.MAX_ALLOW_INFER_MS:
                    alarm_count += 1

                # 控制台显示
                defects = result.get("defect_info", [])
                avg_time = np.mean(times_window) if times_window else 0
                fps = 1000.0 / max(avg_time, 1e-3)

                status = f"\r  Frame: {frame_count:6d} | "
                status += f"推理: {elapsed:5.0f}ms | "
                status += f"平均: {avg_time:5.0f}ms | "
                status += f"FPS: {fps:4.1f} | "
                status += f"缺陷: {len(defects)} | "
                if alarm_count > 0:
                    status += f"超时: {alarm_count}次 "
                status += "        "
                sys.stdout.write(status)
                sys.stdout.flush()

            # 显示图像
            display = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            if not paused and len(result.get("defect_info", [])) > 0:
                for d in result["defect_info"]:
                    bbox = d["bbox"]
                    cv2.rectangle(display, (int(bbox[0]), int(bbox[1])),
                                  (int(bbox[2]), int(bbox[3])), (0, 255, 0), 2)
                    cv2.putText(display, f"{d['cls_name']} {d['conf']:.2f}",
                                (int(bbox[0]), int(bbox[1]) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imshow("Camera Real-Time Test", display)

            # 键盘控制
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                save_path = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(save_path, display)
                print(f"\n  截图已保存: {save_path}")
            elif key == ord('p'):
                paused = not paused
                print(f"\n  {'暂停' if paused else '继续'}")

            if not use_camera:
                img_idx += 1

            # 运行时长限制
            if args.duration > 0 and (time.time() - start_time) > args.duration:
                print(f"\n  已达到设定时长 {args.duration}s，退出")
                break

    except KeyboardInterrupt:
        print("\n  用户中断")
    finally:
        if use_camera:
            cap.release()
        cv2.destroyAllWindows()

    # 最终统计
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("  实时推理测速结果")
    print("=" * 60)
    print(f"  总帧数:     {frame_count}")
    print(f"  总耗时:     {total_time:.1f}s")
    print(f"  平均FPS:    {frame_count / max(total_time, 1e-3):.2f}")
    if times_window:
        print(f"  平均推理:   {np.mean(times_window):.1f}ms")
        print(f"  最快/最慢:  {np.min(times_window):.1f} / {np.max(times_window):.1f}ms")
        print(f"  超时次数:   {alarm_count} ({alarm_count/max(frame_count,1)*100:.1f}%)")
        print(f"  <150ms占比: {sum(1 for t in times_window if t < 150)/len(times_window)*100:.1f}%")
    print(f"  设备:       {args.device}")
    print(f"\n  测速完成")


if __name__ == "__main__":
    main()
