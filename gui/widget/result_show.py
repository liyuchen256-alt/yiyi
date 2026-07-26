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
        QSlider, QGroupBox,
    )
    from PyQt5.QtCore import Qt, QRect, QPoint, pyqtSignal
    from PyQt5.QtGui import (
        QImage, QPixmap, QPainter, QPen, QColor, QFont,
        QWheelEvent, QMouseEvent, QFontMetrics,
    )
except ImportError:
    _MISSING.append("PyQt5==5.15.10")
try:
    import numpy as np
except ImportError:
    _MISSING.append("numpy==1.26.2")

if _MISSING:
    print(f"[result_show] 缺失依赖: {', '.join(_MISSING)}")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import cfg


#  绘制画布

class ResultCanvas(QWidget):
    """缺陷检测结果绘制画布（支持缩放拖拽）"""

    zoom_changed = pyqtSignal(float)

    # 缺陷颜色方案
    DEFECT_COLORS = {
        "crazing":     QColor("#FF4444"),  # 红色 — 龟裂
        "scratches":       QColor("#FF8800"),  # 橙色 — 划痕
        "pitted_surface":       QColor("#FFD700"),  # 金色 — 麻点
        "rolled_in_scale":        QColor("#44FF44"),  # 绿色 — 氧化皮
        "inclusion": QColor("#00CCCC"),  # 青色 — 夹杂
        "fold":          QColor("#CC44FF"),  # 紫色
    }
    DEFAULT_COLOR = QColor("#00FF00")

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 400)
        self.setObjectName("resultCanvas")

        # 图像数据
        self.base_image = None      # 原始numpy图像
        self.display_pixmap = None  # 当前显示的QPixmap
        self.defects = []           # 当前缺陷列表

        # 缩放拖拽状态
        self.zoom_level = 1.0
        self.fit_zoom = 1.0         # 铺满画布的缩放比例
        self.offset_x = 0
        self.offset_y = 0
        self.dragging = False
        self.last_mouse_pos = None

        # 启用鼠标追踪
        self.setMouseTracking(True)

    # ---
    def set_image(self, image_np: np.ndarray):
        """设置底图 — 不清空已有缺陷框，保持累积显示"""
        self.base_image = image_np
        h, w = image_np.shape[:2]
        self.fit_zoom = min(self.width() / max(w, 1), self.height() / max(h, 1))
        self._render()

    def draw_defects(self, defects: list):
        """叠加缺陷框"""
        self.defects = defects
        self._render()

    def clear(self):
        """清除所有"""
        self.base_image = None
        self.defects = []
        self.display_pixmap = None
        self._reset_view()
        self.update()

    # ---
    def _render(self):
        """渲染完整画面：底图 + 缺陷框 + 标注文字"""
        if self.base_image is None:
            self.display_pixmap = None
            self.update()
            return

        h, w = self.base_image.shape[:2]

        # numpy → QImage
        if len(self.base_image.shape) == 3:
            qimg = QImage(self.base_image.data, w, h, w * 3, QImage.Format_RGB888)
        else:
            qimg = QImage(self.base_image.data, w, h, w, QImage.Format_Grayscale8)

        # 缩放：基础fit缩放 × 用户缩放倍数
        view_w = self.width()
        view_h = self.height()
        scale = self.fit_zoom * self.zoom_level
        scaled_w = int(w * scale)
        scaled_h = int(h * scale)

        pixmap = QPixmap.fromImage(qimg).scaled(
            scaled_w, scaled_h,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )

        # 在QPixmap上绘制
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)

        for defect in self.defects:
            cls_name = defect.get("cls_name", "unknown")
            conf = defect.get("conf", 0.0)
            bbox = defect.get("bbox", [0, 0, 0, 0])
            width_mm = defect.get("width_mm", 0)
            height_mm = defect.get("height_mm", 0)

            # 坐标缩放
            x1 = bbox[0] * scale
            y1 = bbox[1] * scale
            x2 = bbox[2] * scale
            y2 = bbox[3] * scale
            box_w = x2 - x1
            box_h = y2 - y1

            # 微小缺陷最小显示尺寸（保证可见）
            if box_w < 3:
                x2 = x1 + 3
            if box_h < 3:
                y2 = y1 + 3

            color = self.DEFECT_COLORS.get(cls_name, self.DEFAULT_COLOR)

            # 绘制边界框（线宽自适应缩放）
            pen_width = max(1, int(2 * scale))
            pen = QPen(color, pen_width)
            pen.setStyle(Qt.SolidLine)
            painter.setPen(pen)
            painter.drawRect(QRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1)))

            # 绘制标签背景
            cn = {'crazing':'龟裂','inclusion':'夹杂','patches':'斑块',
                   'pitted_surface':'麻点','rolled_in_scale':'氧化皮','scratches':'划痕'}
            label_text = f"{cn.get(cls_name,cls_name)} {cls_name} {conf:.2f}"
            if width_mm > 0:
                label_text += f" {width_mm:.2f}×{height_mm:.2f}mm"

            font = QFont("Arial", max(8, int(10 * scale)))
            painter.setFont(font)
            fm = QFontMetrics(font)
            text_rect = fm.boundingRect(label_text)
            text_rect.moveTo(int(x1), int(y1 - text_rect.height() - 2))

            # 背景半透明
            painter.fillRect(
                text_rect.adjusted(-2, -2, 4, 4),
                QColor(0, 0, 0, 180),
            )
            # 文字
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(int(x1) + 2, int(y1) - 4, label_text)

        painter.end()
        self.display_pixmap = pixmap
        self.update()

    # ---
    def _reset_view(self):
        """还原视图"""
        self.zoom_level = 1.0
        self.offset_x = 0
        self.offset_y = 0

    def wheelEvent(self, event: QWheelEvent):
        """鼠标滚轮缩放"""
        delta = event.angleDelta().y()
        factor = 1.1 if delta > 0 else 0.9
        new_zoom = self.zoom_level * factor
        # 限幅0.1× ~ 10×
        if 0.1 <= new_zoom <= 10.0:
            self.zoom_level = new_zoom
            self.zoom_changed.emit(self.zoom_level)
            self._render()

    def mousePressEvent(self, event: QMouseEvent):
        """鼠标按下 → 开始拖拽"""
        if event.button() == Qt.LeftButton:
            self.dragging = True
            self.last_mouse_pos = event.pos()
        elif event.button() == Qt.RightButton:
            # 右键还原
            self._reset_view()
            self._render()

    def mouseMoveEvent(self, event: QMouseEvent):
        """鼠标移动 → 拖拽平移"""
        if self.dragging and self.last_mouse_pos:
            delta = event.pos() - self.last_mouse_pos
            self.offset_x += delta.x()
            self.offset_y += delta.y()
            self.last_mouse_pos = event.pos()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        """鼠标释放 → 停止拖拽"""
        self.dragging = False

    def paintEvent(self, event):
        """Qt绘制事件 — 背景色走QSS，此处不强制覆盖"""
        painter = QPainter(self)
        palette = self.palette()
        bg = palette.color(self.backgroundRole())
        painter.fillRect(self.rect(), bg)

        if self.display_pixmap:
            # 计算居中位置+偏移
            x = (self.width() - self.display_pixmap.width()) // 2 + self.offset_x
            y = (self.height() - self.display_pixmap.height()) // 2 + self.offset_y
            painter.drawPixmap(x, y, self.display_pixmap)

        # 无图像时显示提示
        if self.base_image is None:
            painter.setPen(QColor(136, 136, 136))
            font = QFont("Arial", 14)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "检测结果区域\n\n请加载图像并开始检测")


#  ResultShowWidget 封装组件

class ResultShowWidget(QWidget):
    """
    缺陷检测结果显示组件。

    封装ResultCanvas画布 + 控制面板（缩放滑块、缺陷列表）。
    """

    def __init__(self):
        super().__init__()
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # 画布
        self.canvas = ResultCanvas()
        layout.addWidget(self.canvas, stretch=10)

        # 控制面板
        ctrl_group = QGroupBox("检测详情")
        ctrl_layout = QVBoxLayout(ctrl_group)

        # 缺陷列表摘要
        self.lbl_defect_summary = QLabel("缺陷: 0 个")
        self.lbl_defect_summary.setStyleSheet("font-weight: bold; font-size: 12px;")
        ctrl_layout.addWidget(self.lbl_defect_summary)

        # 缩放滑块
        zoom_layout = QHBoxLayout()
        zoom_layout.addWidget(QLabel("缩放:"))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(10, 500)  # 0.1× ~ 5.0×
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        zoom_layout.addWidget(self.zoom_slider)
        self.lbl_zoom = QLabel("1.0×")
        zoom_layout.addWidget(self.lbl_zoom)
        ctrl_layout.addLayout(zoom_layout)

        layout.addWidget(ctrl_group)

    def set_image(self, image_np):
        self.canvas.set_image(image_np)

    def draw_defects(self, defects: list):
        self.canvas.draw_defects(defects)
        # 更新摘要
        class_counts = {}
        for d in defects:
            cls = d.get("cls_name", "?")
            class_counts[cls] = class_counts.get(cls, 0) + 1
        summary = ", ".join(f"{k}:{v}" for k, v in class_counts.items())
        self.lbl_defect_summary.setText(f"缺陷: {len(defects)} 个 [{summary}]")

    def clear(self):
        self.canvas.clear()
        self.lbl_defect_summary.setText("缺陷: 0 个")

    def _on_zoom_changed(self, value: int):
        zoom = value / 100.0
        self.canvas.zoom_level = zoom
        self.canvas.zoom_changed.emit(zoom)
        self.canvas._render()
        self.lbl_zoom.setText(f"{zoom:.1f}×")
