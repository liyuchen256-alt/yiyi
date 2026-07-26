#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import traceback
from datetime import datetime

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_MISSING = []
try:
    from PyQt5.QtWidgets import QApplication, QMessageBox
    from PyQt5.QtCore import Qt
except ImportError:
    _MISSING.append("PyQt5")

try:
    import torch
except ImportError:
    _MISSING.append("torch")

try:
    import cv2
except ImportError:
    _MISSING.append("opencv-python")

try:
    import ultralytics
except ImportError:
    _MISSING.append("ultralytics")

if _MISSING:
    print(f"[run_gui] 缺失依赖: {', '.join(_MISSING)}")
    print(f"[run_gui] 正在自动安装...")
    import subprocess
    for pkg in _MISSING:
        if pkg == "torch":
            cmd = [sys.executable, "-m", "pip", "install", "torch", "torchvision",
                   "--index-url", "https://download.pytorch.org/whl/cu132"]
        else:
            cmd = [sys.executable, "-m", "pip", "install", pkg]
        ret = subprocess.run(cmd).returncode
        if ret != 0:
            print(f"[run_gui] {pkg} 安装失败，请手动运行: setup.bat")
            sys.exit(1)
    print(f"[run_gui] 依赖安装完成，请重新运行: python run_gui.py")
    sys.exit(0)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg


def _global_exception_hook(exc_type, exc_value, exc_tb):
    """全局未捕获异常钩子：弹窗+日志"""
    error_msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    # 日志记录
    log_path = os.path.join(cfg.LOG_SAVE_PATH, "gui_crash.log")
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n[{datetime.now().isoformat()}] CRASH\n{error_msg}\n")
    except Exception:
        pass
    # 弹窗提示
    try:
        QMessageBox.critical(None, "程序异常",
                             f"钢盾智检遇到未处理的错误:\n\n{str(exc_value)}\n\n"
                             f"详细日志: {log_path}\n请重启软件。")
    except Exception:
        pass
    sys.__excepthook__(exc_type, exc_value, exc_tb)


sys.excepthook = _global_exception_hook


def main():
    """GUI程序主入口"""

    # 环境自检
    os.makedirs(cfg.LOG_SAVE_PATH, exist_ok=True)
    os.makedirs(cfg.HEATMAP_SAVE_PATH, exist_ok=True)

    # 创建Qt应用
    app = QApplication(sys.argv)
    app.setApplicationName("钢盾智检")
    app.setOrganizationName("GangDunZhiJian")

    # 设置全局样式
    app.setStyle("Fusion")

    # 加载自定义QSS主题 (默认白色)
    current_theme = {"name": "white"}

    def load_theme(name):
        theme_file = "style.qss" if name == "white" else "style_dark.qss"
        qss_path = os.path.join(PROJECT_ROOT, "gui", theme_file)
        if os.path.exists(qss_path):
            with open(qss_path, "r", encoding="utf-8") as f:
                app.setStyleSheet(f.read())
            theme_label = "工业白色主题" if name == "white" else "工业深色主题"
            print(f"[钢盾智检] 已加载{theme_label}")
            current_theme["name"] = name

    def toggle_theme():
        # 启动保护: 前500ms忽略toggle，防止Qt初始化期间误触发
        if time.time() - _startup_ts < 0.5:
            return current_theme["name"]
        new_name = "dark" if current_theme["name"] == "white" else "white"
        load_theme(new_name)
        return new_name

    _startup_ts = time.time()

    load_theme("white")

    # 设备检测提示
    if cfg.DEVICE == "cpu":
        print("[钢盾智检] CPU推理模式，性能可能较慢")
        # 非阻塞提示：主窗口加载后再弹窗

    # 权重文件检测 — 优先用 PyTorch 模型 (YOLO 不能直接加载 ONNX)
    weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME)
    weight_warning = None
    if not os.path.exists(weight_path):
        weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.QUANT_WEIGHT_NAME)
    if not os.path.exists(weight_path):
        weight_warning = (
            f"模型权重文件未找到！\n\n"
            f"请先执行: python train_v2.py --baseline\n\n"
            f"软件将以演示模式启动。"
        )

    # 初始化推理引擎
    from engine.inference_engine import DefectInferEngine
    print("[钢盾智检] 初始化推理引擎...")
    try:
        engine = DefectInferEngine(weight_path=weight_path, enable_fusion=False)
    except Exception as e:
        print(f"[钢盾智检] 推理引擎初始化失败: {e}")
        engine = None

    # 创建并显示主窗口
    from gui.main_window import MainWindow
    main_window = MainWindow(inference_engine=engine, toggle_theme_fn=toggle_theme)
    main_window.show()

    # 权重缺失弹窗
    if weight_warning:
        QMessageBox.warning(main_window, "权重文件缺失", weight_warning)
    elif cfg.DEVICE == "cpu":
        QMessageBox.information(
            main_window, "CPU模式",
            "当前使用CPU推理模式。\n推理速度可能超过150ms阈值，"
            "但不影响检测精度。\n建议使用GPU加速获得实时体验。"
        )

    print("[钢盾智检] 钢材表面缺陷检测系统已启动")
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
