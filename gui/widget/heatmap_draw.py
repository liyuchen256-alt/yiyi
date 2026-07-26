#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_MISSING = []
try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
        QGroupBox, QSlider, QComboBox, QFileDialog, QMessageBox,
    )
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QImage, QPixmap
except ImportError:
    _MISSING.append("PyQt5==5.15.10")
try:
    import numpy as np
except ImportError:
    _MISSING.append("numpy==1.26.2")

if _MISSING:
    print(f"[heatmap_draw] 缺失依赖: {', '.join(_MISSING)}")
    sys.exit(1)

# matplotlib（可选，用于高级渲染）
try:
    import matplotlib
    matplotlib.use("Agg")  # 非GUI后端
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

try:
    import seaborn as sns
    _HAS_SNS = True
except ImportError:
    _HAS_SNS = False

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import cfg

# 导入后处理器
try:
    from engine.post_process import PostProcessor
except ImportError:
    PostProcessor = None


#  热力图渲染核心

class HeatmapRenderer:
    """热力图渲染器：累积缺陷坐标 → 密度矩阵 → 可视化图像"""

    def __init__(self, grid_size: int = 32,
                 img_w: int = None, img_h: int = None):
        self.grid_size = grid_size
        self.img_w = img_w or cfg.CAMERA_FRAME_WIDTH
        self.img_h = img_h or cfg.CAMERA_FRAME_HEIGHT

        # 累积热力图矩阵
        self.heatmap = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.total_defects = 0

        # 后处理器
        self.post_processor = PostProcessor() if PostProcessor else None

        # 自定义colormap：深蓝→绿→黄→红
        if _HAS_MPL:
            colors = [
                (0.0, "#000033"),   # 深蓝(无缺陷)
                (0.2, "#0033CC"),   # 蓝
                (0.4, "#00CC66"),   # 绿
                (0.6, "#FFCC00"),   # 黄
                (0.8, "#FF6600"),   # 橙
                (1.0, "#FF0000"),   # 红(缺陷聚集)
            ]
            self.cmap = LinearSegmentedColormap.from_list(
                "defect_density", colors
            )
        else:
            self.cmap = None

    def add_defect(self, bbox_xyxy: list, conf: float = 1.0):
        """
        添加单个缺陷坐标到热力图。
        """
        cx = (bbox_xyxy[0] + bbox_xyxy[2]) / 2
        cy = (bbox_xyxy[1] + bbox_xyxy[3]) / 2

        cell_w = self.img_w / self.grid_size
        cell_h = self.img_h / self.grid_size

        gx = int(cx / cell_w)
        gy = int(cy / cell_h)

        gx = max(0, min(gx, self.grid_size - 1))
        gy = max(0, min(gy, self.grid_size - 1))

        # 按置信度加权累积
        self.heatmap[gy, gx] += max(0.1, float(conf))
        self.total_defects += 1

    def add_defects(self, defects: list):
        """批量添加缺陷"""
        for d in defects:
            bbox = d.get("bbox", [0, 0, 0, 0])
            conf = d.get("conf", 1.0)
            self.add_defect(bbox, conf)

    def render(self, output_size: tuple = (640, 320),
               apply_gaussian: bool = True) -> np.ndarray:
        """
        渲染热力图为RGB图像。

        返回：
            RGB图像 [H, W, 3] uint8
        """
        hm = self.heatmap.copy()

        if self.total_defects == 0 or hm.max() == 0:
            # 空白热力图
            return np.zeros((output_size[1], output_size[0], 3), dtype=np.uint8)

        # 归一化
        hm_norm = hm / max(hm.max(), 1e-6)

        if _HAS_MPL:
            # matplotlib渲染
            fig, ax = plt.subplots(figsize=(output_size[0] / 100, output_size[1] / 100),
                                   dpi=100)
            ax.imshow(hm_norm, cmap=self.cmap or "hot",
                      interpolation="bilinear" if apply_gaussian else "nearest",
                      aspect="auto", origin="upper")
            ax.axis("off")
            plt.tight_layout(pad=0)

            # 转为numpy数组
            fig.canvas.draw()
            img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8) if hasattr(fig.canvas, 'tostring_rgb') else np.frombuffer(fig.canvas.tobytes_rgb(), dtype=np.uint8) if hasattr(fig.canvas, 'tobytes_rgb') else np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)

            # resize到目标尺寸
            if _HAS_CV2:
                img = cv2.resize(img, output_size)
        else:
            # 简单渲染（无matplotlib）
            # 映射到0~255灰度
            gray = (hm_norm * 255).astype(np.uint8)
            # 应用伪彩色（OpenCV colormap）
            if _HAS_CV2:
                img = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, output_size)
            else:
                img = np.stack([gray] * 3, axis=-1)

        return img

    def reset(self):
        """重置热力图"""
        self.heatmap = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.total_defects = 0

    def get_stats(self) -> dict:
        """获取热力图统计信息"""
        non_zero = (self.heatmap > 0).sum()
        return {
            "total_defects": self.total_defects,
            "active_cells": int(non_zero),
            "max_density": float(self.heatmap.max()),
            "hotspot_ratio": round(float(non_zero) / self.heatmap.size, 4),
        }


#  HeatmapWidget 组件

class HeatmapWidget(QWidget):
    """缺陷分布热力图显示组件"""

    def __init__(self, grid_size: int = 32):
        super().__init__()
        self.renderer = HeatmapRenderer(grid_size=grid_size)
        self._setup_ui()

        # 自动刷新定时器（实时模式）
        self.refresh_timer = QTimer()
        self.refresh_timer.timeout.connect(self._refresh_display)
        self.refresh_timer.start(2000)  # 每2秒刷新

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # 热力图显示
        self.heatmap_label = QLabel("热力图区域\n\n开始检测后将自动生成缺陷分布热力图")
        self.heatmap_label.setAlignment(Qt.AlignCenter)
        self.heatmap_label.setMinimumSize(500, 200)
        self.heatmap_label.setObjectName("heatmapLabel")
        layout.addWidget(self.heatmap_label, stretch=10)

        # 控制栏
        ctrl_layout = QHBoxLayout()

        self.btn_export_heatmap = QPushButton("💾 导出热力图PNG")
        self.btn_export_heatmap.clicked.connect(self._export_heatmap)
        ctrl_layout.addWidget(self.btn_export_heatmap)

        self.btn_reset_heatmap = QPushButton("🔄 重置热力图")
        self.btn_reset_heatmap.clicked.connect(self.reset)
        ctrl_layout.addWidget(self.btn_reset_heatmap)

        # 显示模式
        ctrl_layout.addWidget(QLabel("模式:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["实时累积", "最近100帧", "最近500帧"])
        ctrl_layout.addWidget(self.combo_mode)

        # 网格分辨率
        ctrl_layout.addWidget(QLabel("分辨率:"))
        self.combo_grid = QComboBox()
        self.combo_grid.addItems(["16×16", "32×32", "64×64"])
        self.combo_grid.setCurrentIndex(1)  # 默认32×32
        self.combo_grid.currentIndexChanged.connect(self._on_grid_changed)
        ctrl_layout.addWidget(self.combo_grid)

        layout.addLayout(ctrl_layout)

        # 统计信息
        self.lbl_stats = QLabel("缺陷总数: 0 | 活跃区域: 0 | 最大密度: 0")
        self.lbl_stats.setStyleSheet("color: #AAA; font-size: 11px;")
        layout.addWidget(self.lbl_stats)

    # ---
    def add_defect(self, bbox_xyxy: list, conf: float = 1.0):
        """添加单个缺陷"""
        self.renderer.add_defect(bbox_xyxy, conf)

    def add_defects(self, defects: list):
        """批量添加缺陷"""
        self.renderer.add_defects(defects)

    def reset(self):
        """重置热力图"""
        self.renderer.reset()
        self.heatmap_label.clear()
        self.heatmap_label.setText("热力图已重置")
        self.lbl_stats.setText("缺陷总数: 0 | 活跃区域: 0 | 最大密度: 0")

    # ---
    def _refresh_display(self):
        """刷新热力图显示"""
        stats = self.renderer.get_stats()
        if stats["total_defects"] == 0:
            return

        # 渲染热力图
        heatmap_img = self.renderer.render(
            output_size=(self.heatmap_label.width(), self.heatmap_label.height())
        )

        # numpy → QPixmap
        h, w = heatmap_img.shape[:2]
        qimg = QImage(heatmap_img.data, w, h, w * 3, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.heatmap_label.setPixmap(pixmap)

        # 更新统计
        self.lbl_stats.setText(
            f"缺陷总数: {stats['total_defects']} | "
            f"活跃区域: {stats['active_cells']} | "
            f"最大密度: {stats['max_density']:.1f}"
        )

    def _export_heatmap(self):
        """导出热力图为PNG"""
        os.makedirs(cfg.HEATMAP_SAVE_PATH, exist_ok=True)
        from datetime import datetime
        default_name = f"heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出热力图",
            os.path.join(cfg.HEATMAP_SAVE_PATH, default_name),
            "PNG图像 (*.png)"
        )
        if file_path:
            heatmap_img = self.renderer.render(output_size=(1280, 640))
            if _HAS_CV2:
                cv2.imwrite(file_path, cv2.cvtColor(heatmap_img, cv2.COLOR_RGB2BGR))
            else:
                from PIL import Image
                Image.fromarray(heatmap_img).save(file_path)
            QMessageBox.information(self, "导出成功",
                                    f"热力图已保存:\n{file_path}")

    def _on_grid_changed(self, index: int):
        """网格分辨率切换"""
        sizes = [16, 32, 64]
        new_size = sizes[index]
        old_w, old_h = self.renderer.img_w, self.renderer.img_h
        self.renderer = HeatmapRenderer(grid_size=new_size, img_w=old_w, img_h=old_h)
        self.reset()
