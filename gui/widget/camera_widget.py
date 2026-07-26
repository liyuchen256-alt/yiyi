#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
from collections import deque

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_MISSING = []
try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox, QCheckBox,
        QComboBox, QSlider, QFileDialog, QMessageBox, QGroupBox,
    )
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
    from PyQt5.QtGui import QImage, QPixmap
except ImportError:
    _MISSING.append("PyQt5==5.15.10")
try:
    import cv2
    import numpy as np
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False
    _MISSING.append("opencv-python==4.8.1.78")

if _MISSING:
    print(f"[camera_widget] 缺失依赖: {', '.join(_MISSING)}")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import cfg


#  相机采集线程

class CameraCaptureThread(QThread):
    """OpenCV相机采集后台线程"""

    frame_ready = pyqtSignal(np.ndarray)   # 新帧信号
    camera_error = pyqtSignal(str)         # 相机异常信号

    def __init__(self, camera_id: int = 0, fps: int = 6):
        super().__init__()
        self.camera_id = camera_id
        self.target_fps = fps
        self.running = False
        self.cap = None

    def run(self):
        """线程主循环"""
        self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            self.camera_error.emit(
                f"无法打开相机 (ID={self.camera_id})\n"
                "请检查相机连接或切换为本地图片模式。"
            )
            return

        # 设置相机参数 — 用较低分辨率确保兼容性
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        # 读取实际分辨率
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[CameraThread] 相机已打开: {actual_w}x{actual_h}")

        self.running = True
        frame_interval = 1.0 / max(self.target_fps, 1)
        last_frame_time = 0

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.camera_error.emit("相机读取失败，可能已断开连接。")
                break
            current_time = time.time()
            if current_time - last_frame_time >= frame_interval:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frame_ready.emit(frame_rgb)
                last_frame_time = current_time
            self.msleep(10)

        self.cap.release()

    def stop(self):
        self.running = False


# 海康工业相机采集线程 (MV-CE050 / MVS SDK)

class HikvisionCaptureThread(QThread):
    """海康工业相机采集后台线程 (MVS SDK)"""

    frame_ready = pyqtSignal(np.ndarray)
    camera_error = pyqtSignal(str)
    camera_connected = pyqtSignal()

    def __init__(self, fps: int = 6):
        super().__init__()
        self.target_fps = fps
        self.running = False

    def run(self):
        # 使用传入的已打开的相机实例
        self.running = True
        interval_ms = int(1000.0 / self.target_fps)

        while self.running:
            frame = self.cam.grab_frame(timeout_ms=500)
            if frame is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frame_ready.emit(frame_rgb)
            self.msleep(max(interval_ms, 33))

        self.cam.close()

    def stop(self):
        self.running = False


# CameraCaptureThread (continued — run loop after init)

# The run() method continues here. The CameraCaptureThread.__init__
# is defined above at line ~75. The run method was split by the
# HikvisionCaptureThread insertion. This comment block is a placeholder
# to fix the class boundaries.

        if self.cap:
            self.cap.release()

    def stop(self):
        """停止采集"""
        self.running = False


#  本地图片模拟线程

class LocalImageThread(QThread):
    """本地图片轮播线程（模拟相机，无相机时使用）"""

    frame_ready = pyqtSignal(np.ndarray)

    def __init__(self, image_paths: list, fps: int = 6):
        super().__init__()
        self.image_paths = image_paths
        self.fps = fps
        self.running = False

    def run(self):
        self.running = True
        frame_interval = 1.0 / max(self.fps, 1)
        idx = 0

        while self.running and idx < len(self.image_paths):
            path = self.image_paths[idx]
            try:
                img = cv2.imread(path)
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    self.frame_ready.emit(img_rgb)
            except Exception:
                pass
            idx += 1
            time.sleep(max(frame_interval, 3.5))
        self.running = False

    def stop(self):
        self.running = False


#  CameraWidget 组件

class CameraWidget(QWidget):
    """
    工业相机异步采集组件。

    信号：
        frame_captured(np.ndarray) — RGB格式numpy数组 [H, W, 3]
    """

    frame_captured = pyqtSignal(np.ndarray)
    reset_triggered = pyqtSignal()
    auto_start_detect = pyqtSignal()

    def get_viewport(self):
        """返回当前可见区域 (zoom, offset_x, offset_y) 给检测引擎做裁剪"""
        return self.zoom_level, self.img_offset_x, self.img_offset_y

    def __init__(self, camera_id: int = 0, fps: int = None):
        super().__init__()
        self.camera_id = camera_id
        self.fps = fps or cfg.CAMERA_FPS
        self.capture_thread = None
        self.local_thread = None
        self.is_camera_mode = False
        self.zoom_level = 1.0
        self._last_frame = None
        self.img_offset_x = 0
        self.img_offset_y = 0
        self._dragging = False
        self._drag_start = None

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # 预览显示
        self.preview_label = QLabel("工业相机预览\n\n请点击 [连接相机] 或 [加载图片]")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(400, 400)
        self.preview_label.setObjectName("previewPlaceholder")
        self.preview_label.setMouseTracking(True)
        self.preview_label.installEventFilter(self)
        layout.addWidget(self.preview_label, stretch=10)

        # 控制面板
        ctrl_layout = QHBoxLayout()

        self.btn_usb = QPushButton("USB相机")
        self.btn_usb.clicked.connect(self._on_connect_hikvision)
        self.btn_usb.setMinimumWidth(80)
        ctrl_layout.addWidget(self.btn_usb)

        self.btn_builtin = QPushButton("内置相机")
        self.btn_builtin.clicked.connect(self._on_connect_builtin)
        self.btn_builtin.setMinimumWidth(80)
        ctrl_layout.addWidget(self.btn_builtin)

        self.btn_disconnect = QPushButton("断开")
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.setMinimumWidth(80)
        self.btn_disconnect.clicked.connect(self._on_disconnect)
        ctrl_layout.addWidget(self.btn_disconnect)

        self.btn_load = QPushButton("加载图片")
        self.btn_load.clicked.connect(self._on_load_image)
        self.btn_load.setMinimumWidth(88)
        ctrl_layout.addWidget(self.btn_load)

        self.btn_load_folder = QPushButton("批量加载")
        self.btn_load_folder.clicked.connect(self._on_load_folder)
        self.btn_load_folder.setMinimumWidth(88)
        ctrl_layout.addWidget(self.btn_load_folder)

        self.btn_reset = QPushButton("重置")
        self.btn_reset.clicked.connect(self._on_reset_preview)
        self.btn_reset.setMinimumWidth(88)
        ctrl_layout.addWidget(self.btn_reset)

        layout.addLayout(ctrl_layout)

        # 缩放控制
        zoom_layout = QHBoxLayout()
        zoom_layout.addWidget(QLabel("缩放:"))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(10, 500)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        zoom_layout.addWidget(self.zoom_slider)
        self.lbl_zoom = QLabel("1.0x")
        zoom_layout.addWidget(self.lbl_zoom)
        layout.addLayout(zoom_layout)

        # 状态标签
        self.lbl_status = QLabel("状态: 未连接")
        self.lbl_status.setStyleSheet("color: gray;")
        layout.addWidget(self.lbl_status)

    def _on_zoom_changed(self, value):
        zoom = value / 100.0
        self.zoom_level = zoom
        self.lbl_zoom.setText(f"{zoom:.1f}x")
        if self._last_frame is not None:
            self._display_preview(self._last_frame)

    # ---
    def _on_camera_changed(self, index):
        self.camera_id = index

    def _on_hik_connected(self):
        """海康相机连接成功回调"""
        self.lbl_status.setText("海康相机连接成功")
        self.lbl_status.setStyleSheet("color: green;")

    def _auto_start_detect(self):
        """相机连接后自动触发检测"""
        self.auto_start_detect.emit()

    def _on_connect_hikvision(self):
        """连接海康USB工业相机"""
        self._on_disconnect()
        # 延迟确保MVS SDK完全释放
        QTimer.singleShot(300, self._do_connect_hikvision)

    def _do_connect_hikvision(self):
        # 主线程打开相机，确认有画面再启动后台线程
        import os as _os
        _os.chdir(PROJECT_ROOT)
        _os.add_dll_directory(_os.path.join(PROJECT_ROOT, 'engine', 'MVS_DLL'))
        try:
            from engine.hikvision_camera import HikvisionCamera
        except ImportError as e:
            self._on_camera_error(f"MVS SDK导入失败: {e}")
            return

        cam = HikvisionCamera()
        if not cam.open(0):
            self._on_camera_error("相机打开失败，请检查连接")
            return

        # 先抓一帧确认有画面
        first_frame = cam.grab_frame(timeout_ms=3000)
        if first_frame is None:
            cam.close()
            self._on_camera_error("相机已连接但无画面，请检查镜头和光源")
            return

        # 首帧直接显示
        frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
        self._on_frame(frame_rgb)

        # 交给后台线程持续取流
        self.capture_thread = HikvisionCaptureThread(self.fps)
        self.capture_thread.cam = cam
        self.capture_thread.frame_ready.connect(self._on_frame)
        self.capture_thread.camera_error.connect(self._on_camera_error)
        self.capture_thread.start()
        self.is_camera_mode = True
        self.btn_usb.setEnabled(False)
        self.btn_builtin.setEnabled(False)
        self.btn_disconnect.setEnabled(True)
        self._on_hik_connected()
        QTimer.singleShot(300, self._auto_start_detect)

    def _on_connect_builtin(self):
        """连接内置摄像头 (camera_id=0)"""
        self._on_disconnect()
        self.capture_thread = CameraCaptureThread(0, self.fps)
        self.capture_thread.frame_ready.connect(self._on_frame)
        self.capture_thread.camera_error.connect(self._on_camera_error)
        self.capture_thread.start()
        self.is_camera_mode = True
        self.btn_usb.setEnabled(False)
        self.btn_builtin.setEnabled(False)
        self.btn_disconnect.setEnabled(True)
        self.lbl_status.setText("相机连接成功")
        self.lbl_status.setStyleSheet("color: green;")

    def _on_disconnect(self):
        """断开相机/停止加载"""
        if self.capture_thread:
            self.capture_thread.stop()
            if not self.capture_thread.wait(5000):
                self.capture_thread.terminate()
                self.capture_thread.wait(2000)
            self.capture_thread = None

        if self.local_thread:
            self.local_thread.stop()
            if not self.local_thread.wait(5000):
                self.local_thread.terminate()
                self.local_thread.wait(2000)
            self.local_thread = None

        self.is_camera_mode = False
        self.btn_usb.setEnabled(True)
        self.btn_builtin.setEnabled(True)
        self.btn_disconnect.setEnabled(False)
        self.lbl_status.setText("状态: 已断开")
        self.lbl_status.setStyleSheet("color: gray;")

    def _on_load_image(self):
        """加载单张本地图片"""
        # 优先使用demo_data（有演示图片），raw_data通常为空
        default_dir = cfg.DEMO_DATA_PATH if os.path.exists(cfg.DEMO_DATA_PATH) else (
            cfg.RAW_DATA_PATH if os.path.exists(cfg.RAW_DATA_PATH) else ".")
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择钢材图像",
            default_dir,
            "图像文件 (*.jpg *.jpeg *.png *.bmp);;所有文件 (*.*)"
        )
        if file_path:
            img = cv2.imread(file_path)
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self._display_preview(img_rgb)
                self.frame_captured.emit(img_rgb)
                self.lbl_status.setText(f"状态: 单张加载 ({os.path.basename(file_path)})")
                self.lbl_status.setStyleSheet("color: blue;")

    def _on_load_folder(self):
        """批量加载文件夹图片"""
        # 优先使用demo_data（有演示图片），raw_data通常为空
        default_dir = cfg.DEMO_DATA_PATH if os.path.exists(cfg.DEMO_DATA_PATH) else (
            cfg.RAW_DATA_PATH if os.path.exists(cfg.RAW_DATA_PATH) else ".")
        folder = QFileDialog.getExistingDirectory(
            self, "选择图像文件夹",
            default_dir
        )
        if folder:
            valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
            paths = []
            for f in os.listdir(folder):
                ext = os.path.splitext(f)[1].lower()
                if ext in valid_exts:
                    paths.append(os.path.join(folder, f))

            if paths:
                self._on_disconnect()
                # 先直接显示第一张，确认功能可用
                first = cv2.imread(paths[0])
                if first is not None:
                    self._on_frame(cv2.cvtColor(first, cv2.COLOR_BGR2RGB))
                # 启动轮播线程
                self.local_thread = LocalImageThread(paths, fps=0.33)  # 3秒/张
                self.local_thread.frame_ready.connect(self._on_frame)
                self.local_thread.start()

                self.btn_usb.setEnabled(False)
                self.btn_builtin.setEnabled(False)
                self.lbl_status.setText(f"状态: 本地轮播 ({len(paths)}张, FPS={self.fps})")
                self.lbl_status.setStyleSheet("color: blue;")
            else:
                QMessageBox.information(self, "无图像", "选择的文件夹中没有有效图像文件。")

    def _on_frame(self, frame_np: np.ndarray):
        """捕获帧 → 更新预览 + 发射信号"""
        if frame_np is None or frame_np.size == 0:
            return
        self._display_preview(frame_np)
        self.frame_captured.emit(frame_np)

    def _on_camera_error(self, error_msg: str):
        """相机异常处理"""
        self._on_disconnect()
        QMessageBox.warning(
            self, "相机异常",
            f"{error_msg}\n\n已自动切换为本地图片模式。"
        )
        self.lbl_status.setText("状态: 相机异常，已断开")
        self.lbl_status.setStyleSheet("color: red;")

    def _on_reset_preview(self):
        """重置预览为黑色占位，并清除检测结果和热力图"""
        self._on_disconnect()
        self.preview_label.clear()
        self.preview_label.setText("工业相机预览\n\n请点击 [连接相机] 或 [加载图片]")
        self.lbl_status.setText("状态: 未连接")
        self.lbl_status.setStyleSheet("color: gray;")
        self.zoom_level = 1.0
        self.img_offset_x = 0
        self.img_offset_y = 0
        self.zoom_slider.setValue(100)
        self.lbl_zoom.setText("1.0x")
        self.reset_triggered.emit()

    def wheelEvent(self, event):
        """鼠标滚轮缩放预览"""
        delta = event.angleDelta().y()
        factor = 1.1 if delta > 0 else 0.9
        new_zoom = max(0.1, min(10.0, self.zoom_level * factor))
        if new_zoom != self.zoom_level:
            self.zoom_level = new_zoom
            self.zoom_slider.blockSignals(True)
            self.zoom_slider.setValue(int(new_zoom * 100))
            self.zoom_slider.blockSignals(False)
            self.lbl_zoom.setText(f"{new_zoom:.1f}x")
            if self._last_frame is not None:
                self._display_preview(self._last_frame)

    def eventFilter(self, obj, event):
        """拦截预览标签的鼠标事件实现拖拽"""
        from PyQt5.QtCore import QEvent
        if obj == self.preview_label and self._last_frame is not None:
            if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                self._dragging = True
                self._drag_start = event.pos()
                self.preview_label.setCursor(Qt.ClosedHandCursor)
                return True
            elif event.type() == QEvent.MouseMove and self._dragging:
                delta = event.pos() - self._drag_start
                self._drag_start = event.pos()
                self.img_offset_x -= delta.x()
                self.img_offset_y -= delta.y()
                self._display_preview(self._last_frame)
                return True
            elif event.type() == QEvent.MouseButtonRelease and self._dragging:
                self._dragging = False
                self.preview_label.setCursor(Qt.ArrowCursor)
                return True
        return super().eventFilter(obj, event)

    # ---
    def _display_preview(self, frame_np: np.ndarray):
        """在预览标签上显示图像（带缩放）"""
        self._last_frame = frame_np
        self.preview_label.setText("")  # 清除占位文字
        h, w = frame_np.shape[:2]
        label_w = max(self.preview_label.width(), 400)
        label_h = max(self.preview_label.height(), 300)
        base = min(label_w / max(w, 1), label_h / max(h, 1))
        scale = base * self.zoom_level
        new_w, new_h = int(w * scale), int(h * scale)

        if len(frame_np.shape) == 3:
            # 先拷贝，widget持有引用防止QImage指向已释放内存
            self._frame_buf = frame_np.copy()
            qimg = QImage(self._frame_buf.data, w, h, w * 3, QImage.Format_RGB888)
        else:
            self._frame_buf = frame_np.copy()
            qimg = QImage(self._frame_buf.data, w, h, w, QImage.Format_Grayscale8)

        full_pixmap = QPixmap.fromImage(qimg).scaled(
            new_w, new_h, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        # Apply pan offset: crop viewport from full scaled image
        view_w = max(1, self.preview_label.width())
        view_h = max(1, self.preview_label.height())
        # Clamp offset so viewport stays within image bounds
        self.img_offset_x = max(0, min(self.img_offset_x, max(0, new_w - view_w)))
        self.img_offset_y = max(0, min(self.img_offset_y, max(0, new_h - view_h)))
        sx, sy = self.img_offset_x, self.img_offset_y
        cw = min(view_w, new_w - sx)
        ch = min(view_h, new_h - sy)
        if cw > 0 and ch > 0:
            viewport = full_pixmap.copy(sx, sy, cw, ch)
            self.preview_label.setPixmap(viewport)

    # ---
    def start_capture(self):
        """启动采集（兼容main_window调用）"""
        if not self.is_camera_mode and self.capture_thread is None:
            self._on_connect_hikvision()

    def stop_capture(self):
        """停止采集"""
        self._on_disconnect()

    def closeEvent(self, event):
        self._on_disconnect()
        event.accept()
