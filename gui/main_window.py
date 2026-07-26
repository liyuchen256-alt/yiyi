#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from datetime import datetime
from collections import defaultdict

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_MISSING = []
try:
    from PyQt5.QtWidgets import (
        QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QPushButton, QLabel, QStatusBar, QSplitter, QMenuBar,
        QAction, QMessageBox, QFileDialog, QDockWidget,
        QGroupBox, QGridLayout, QTextEdit, QSlider,
    )
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
    from PyQt5.QtGui import QIcon, QFont, QPixmap
except ImportError:
    _MISSING.append("PyQt5==5.15.10")

try:
    import numpy as np
except ImportError:
    _MISSING.append("numpy==1.26.2")

if _MISSING:
    print(f"[main_window] 缺失依赖: {', '.join(_MISSING)}")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg

# Widget导入
try:
    from gui.widget.camera_widget import CameraWidget
except ImportError:
    CameraWidget = None
try:
    from gui.widget.result_show import ResultShowWidget
except ImportError:
    ResultShowWidget = None
try:
    from gui.widget.heatmap_draw import HeatmapWidget
except ImportError:
    HeatmapWidget = None

#  推理工作线程（避免阻塞UI）

class InferenceWorker(QThread):
    """后台推理线程：异步执行缺陷检测，不阻塞主UI"""

    result_ready = pyqtSignal(dict)   # 推理完成信号
    error_occurred = pyqtSignal(str)  # 异常信号

    def __init__(self, engine, image_np, image_id=None):
        super().__init__()
        self.engine = engine
        self.image = image_np
        self.image_id = image_id

    def run(self):
        if self.engine is None:
            self.error_occurred.emit("推理引擎未初始化")
            return
        try:
            result = self.engine.infer(self.image, self.image_id)
            self.result_ready.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))


#  主窗口

class MainWindow(QMainWindow):
    """钢盾智检主窗口"""

    def __init__(self, inference_engine=None, toggle_theme_fn=None):
        super().__init__()

        self.engine = inference_engine
        self.toggle_theme_fn = toggle_theme_fn
        self.setWindowTitle("钢盾智检 — 钢材表面缺陷智能检测系统")
        self.resize(1400, 900)

        # ---
        self.batch_number = 1
        self.today_defect_count = defaultdict(int)
        self.today_total_images = 0
        self.today_start_time = datetime.now()
        self.is_running = False
        self.current_image = None

        # ---
        self._setup_menu()

        # ---
        self._setup_ui()

        # ---
        self._setup_statusbar()

        # ---
        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self._refresh_statusbar)
        self.status_timer.start(1000)

        # ---
        self.infer_thread = None

        print("[钢盾智检] 主窗口初始化完成")

    # ---
    def _setup_menu(self):
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件(&F)")
        open_action = QAction("打开本地图片...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._on_open_image)
        file_menu.addAction(open_action)

        
        
        

        file_menu.addSeparator()
        exit_action = QAction("退出(&X)", self)
        exit_action.setShortcut("Alt+F4")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 视图菜单
        view_menu = menubar.addMenu("视图(&V)")
        heatmap_action = QAction("显示/隐藏热力图", self)
        heatmap_action.setShortcut("Ctrl+H")
        heatmap_action.triggered.connect(self._on_toggle_heatmap)
        view_menu.addAction(heatmap_action)

        clear_action = QAction("清除检测结果", self)
        clear_action.setShortcut("Ctrl+R")
        clear_action.triggered.connect(self._on_clear_results)
        view_menu.addAction(clear_action)

        view_menu.addSeparator()
        theme_action = QAction("切换深色/白色主题", self)
        theme_action.setShortcut("Ctrl+T")
        theme_action.triggered.connect(self._on_toggle_theme)
        view_menu.addAction(theme_action)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")
        about_action = QAction("关于钢盾智检", self)
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)

    # ---
    def _setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(6, 6, 6, 6)

        # ---- 上半部分：相机 + 检测结果并排 ----
        top_splitter = QSplitter(Qt.Horizontal)

        # 左侧：相机预览
        self.camera_group = QGroupBox("图像采集")
        camera_layout = QVBoxLayout(self.camera_group)
        if CameraWidget:
            self.camera_widget = CameraWidget(fps=cfg.CAMERA_FPS)
            self.camera_widget.frame_captured.connect(self._on_frame_captured)
            self.camera_widget.reset_triggered.connect(self._on_reset_all)
            self.camera_widget.auto_start_detect.connect(self._on_start_detect)
        else:
            self.camera_widget = QLabel("CameraWidget 未加载")
        camera_layout.addWidget(self.camera_widget)
        top_splitter.addWidget(self.camera_group)

        # 右侧：检测结果画布
        self.result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout(self.result_group)
        if ResultShowWidget:
            self.result_widget = ResultShowWidget()
        else:
            self.result_widget = QLabel("ResultShowWidget 未加载")
        result_layout.addWidget(self.result_widget)
        top_splitter.addWidget(self.result_group)

        top_splitter.setSizes([500, 700])
        main_layout.addWidget(top_splitter, stretch=4)

        # ---- 下半部分：热力图 ----
        self.heatmap_group = QGroupBox("缺陷分布热力图")
        heatmap_layout = QVBoxLayout(self.heatmap_group)
        if HeatmapWidget:
            self.heatmap_widget = HeatmapWidget()
        else:
            self.heatmap_widget = QLabel("HeatmapWidget 未加载")
        heatmap_layout.addWidget(self.heatmap_widget)
        main_layout.addWidget(self.heatmap_group, stretch=2)
        self.heatmap_group.setVisible(True)

        # ---- 控制栏 ----
        control_layout = QHBoxLayout()
        control_layout.setSpacing(4)
        control_layout.setContentsMargins(6, 2, 6, 2)

        self.btn_start = QPushButton("开始检测")
        self.btn_start.setMinimumHeight(32)
        self.btn_start.clicked.connect(self._on_start_detect)
        control_layout.addWidget(self.btn_start)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setMinimumHeight(32)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop_detect)
        control_layout.addWidget(self.btn_stop)

        self.btn_clear = QPushButton("清除结果")
        self.btn_clear.setMinimumHeight(32)
        self.btn_clear.clicked.connect(self._on_clear_results)
        control_layout.addWidget(self.btn_clear)

        control_layout.addSpacing(12)

        # 置信阈值：标签在上，滑块和数值在下（水平排列），垂直间距5px
        vbox_conf = QVBoxLayout()
        vbox_conf.setSpacing(5)
        lbl_conf_title = QLabel("阈值")
        lbl_conf_title.setAlignment(Qt.AlignLeft)
        vbox_conf.addWidget(lbl_conf_title)
        h_conf = QHBoxLayout()
        h_conf.setSpacing(2)
        self.slider_conf = QSlider(Qt.Horizontal)
        self.slider_conf.setRange(10, 500)
        self.slider_conf.setValue(int(cfg.NMS_CONF_THRESH * 500))
        self.slider_conf.setFixedWidth(100)
        self.slider_conf.setToolTip("调高过滤反光误检，调低检出更多缺陷")
        self.slider_conf.valueChanged.connect(self._on_conf_changed)
        h_conf.addWidget(self.slider_conf)
        self.lbl_conf = QLabel("")
        self.lbl_conf.hide()
        vbox_conf.addLayout(h_conf)
        control_layout.addLayout(vbox_conf)

        control_layout.addSpacing(8)

        # 平滑度：标签在上，滑块和数值在下（水平排列），垂直间距5px
        vbox_smooth = QVBoxLayout()
        vbox_smooth.setSpacing(5)
        lbl_smooth_title = QLabel("平滑")
        lbl_smooth_title.setAlignment(Qt.AlignLeft)
        vbox_smooth.addWidget(lbl_smooth_title)
        h_smooth = QHBoxLayout()
        h_smooth.setSpacing(2)
        self.slider_smooth = QSlider(Qt.Horizontal)
        self.slider_smooth.setRange(2, 200)
        self.slider_smooth.setValue(160)
        self.slider_smooth.setFixedWidth(100)
        self.slider_smooth.setToolTip("调高框更稳，调低框更灵敏")
        self.slider_smooth.valueChanged.connect(self._on_smooth_changed)
        h_smooth.addWidget(self.slider_smooth)
        self.lbl_smooth = QLabel("0.80")
        self.lbl_smooth.setFixedWidth(38)
        h_smooth.addWidget(self.lbl_smooth)
        vbox_smooth.addLayout(h_smooth)
        control_layout.addLayout(vbox_smooth)

        control_layout.addSpacing(8)

        self.btn_screenshot = QPushButton("截图")
        self.btn_screenshot.setMinimumHeight(32)
        self.btn_screenshot.clicked.connect(self._on_screenshot)
        control_layout.addWidget(self.btn_screenshot)

        main_layout.addLayout(control_layout)

        # ---- 检测汇总面板 ----
        self.summary_group = QGroupBox("检测汇总")
        sum_layout = QHBoxLayout(self.summary_group)
        sum_layout.setSpacing(8)
        cls_names_cn = {'crazing':'龟裂','inclusion':'夹杂','patches':'斑块',
                        'pitted_surface':'麻点','rolled_in_scale':'氧化皮','scratches':'划痕'}
        self.summary_cells = {}
        for cls_name in cfg.CLASS_NAMES:
            cn = cls_names_cn.get(cls_name, cls_name)
            label_text = f"{cn}({cls_name}): 0" if len(cn) < 4 else f"{cn}: 0"
            cells = {}
            cells['label'] = QLabel(label_text)
            cells['label'].setStyleSheet("color: #AAA; font-size: 10px;")
            sum_layout.addWidget(cells['label'])
            self.summary_cells[cls_name] = cells
        self.lbl_total = QLabel("| 总计: 0")
        self.lbl_total.setStyleSheet("color: #00E696; font-weight: bold; font-size: 11px;")
        sum_layout.addWidget(self.lbl_total)
        sum_layout.addStretch()
        self.btn_detail = QPushButton("详细")
        self.btn_detail.setFixedSize(40, 24)
        self.btn_detail.clicked.connect(self._on_show_detail)
        sum_layout.addWidget(self.btn_detail)
        self.btn_export = QPushButton("导出")
        self.btn_export.setFixedSize(40, 24)
        self.btn_export.clicked.connect(self._on_export_report)
        sum_layout.addWidget(self.btn_export)
        main_layout.addWidget(self.summary_group)

    # ---
    def _setup_statusbar(self):
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)

        self.lbl_status_defects = QLabel("当日检出: 0")
        self.lbl_status_images = QLabel("检测图像: 0")
        self.lbl_status_time = QLabel("推理: --ms")
        self.lbl_status_device = QLabel(f"设备: {cfg.DEVICE.upper()}")
        self.lbl_status_mode = QLabel("模式: 就绪")

        for lbl in [self.lbl_status_defects, self.lbl_status_images,
                     self.lbl_status_time, self.lbl_status_device,
                     self.lbl_status_mode]:
            self.statusbar.addPermanentWidget(lbl)

    def _refresh_statusbar(self):
        """刷新状态栏信息"""
        total_defects = sum(self.today_defect_count.values())
        self.lbl_status_defects.setText(f"当日检出: {total_defects}")
        self.lbl_status_images.setText(f"检测图像: {self.today_total_images}")
        if self.engine:
            stats = self.engine.get_stats()
            self.lbl_status_time.setText(f"推理: {stats['avg_time_ms']:.0f}ms")
        self.lbl_status_device.setText(f"设备: {cfg.DEVICE.upper()}")
        self.lbl_status_mode.setText(
            "模式: 检测中" if self.is_running else "模式: 就绪"
        )

    # ---
    def _on_frame_captured(self, image_np):
        """相机帧捕获 → 预览和检测使用完全相同画面"""
        # 移动检测用缩略图，避免每帧做5M像素diff
        if hasattr(self, 'current_image') and self.current_image is not None:
            try:
                step = max(1, min(image_np.shape[:2]) // 160)
                diff = np.abs(self.current_image[::step,::step].astype(float) - image_np[::step,::step].astype(float)).mean()
            except:
                diff = 0
            if diff > 8:
                self._prev_defects = []
                self._last_infer_time = 0  # 重置节流，立即推理
                if hasattr(self, 'result_widget') and hasattr(self.result_widget, 'canvas'):
                    self.result_widget.canvas.defects = []
                    self.result_widget.canvas.update()
        self.current_image = image_np

        # 右侧画布显示（缩小到显示尺寸，大幅减少渲染开销）
        if hasattr(self, 'result_widget') and hasattr(self.result_widget, 'set_image'):
            h, w = image_np.shape[:2]
            max_display = 800
            if max(w, h) > max_display:
                self._display_scale = max_display / max(w, h)
                import cv2
                display_img = cv2.resize(image_np, (int(w*self._display_scale), int(h*self._display_scale)))
            else:
                self._display_scale = 1.0
                display_img = image_np
            self.result_widget.set_image(display_img)

        if self.engine:
            if self.infer_thread and self.infer_thread.isRunning():
                return
            # 断开旧连接
            if self.infer_thread:
                try:
                    self.infer_thread.result_ready.disconnect(self._on_inference_done)
                    self.infer_thread.error_occurred.disconnect(self._on_inference_error)
                except TypeError:
                    pass  # 首次连接或无旧连接
            img_id = f"batch{self.batch_number:03d}_{self.today_total_images:05d}"
            self.infer_thread = InferenceWorker(self.engine, image_np, img_id)
            self.infer_thread.result_ready.connect(self._on_inference_done)
            self.infer_thread.error_occurred.connect(self._on_inference_error)
            self.infer_thread.start()

    def _on_inference_done(self, result: dict):
        """推理完成 → 更新UI（含帧间平滑，减少检测框闪跳）"""
        defects = result.get("defect_info", [])
        infer_ms = result.get("infer_time_ms", 0)
        image_id = result.get("image_id", "")

        # 帧间平滑：位置指数平滑，减少闪跳
        if hasattr(self, '_prev_defects') and self._prev_defects and defects:
            alpha = getattr(self, '_smooth_alpha', 0.3)
            for d in defects:
                best_iou = 0
                best_pd = None
                for pd in self._prev_defects:
                    if pd.get('cls_name') == d.get('cls_name'):
                        iou = self._box_iou(d['bbox'], pd['bbox'])
                        if iou > best_iou:
                            best_iou = iou
                            best_pd = pd
                if best_pd and best_iou > 0.3:
                    d['bbox'] = [alpha * d['bbox'][k] + (1-alpha) * best_pd['bbox'][k] for k in range(4)]
                    d['conf'] = alpha * d['conf'] + (1-alpha) * best_pd['conf']
        self._prev_defects = defects

        for d in defects:
            cls_name = d.get("cls_name", "unknown")
            conf = d.get("conf", 0)
            self.today_defect_count[cls_name] += 1
            if not hasattr(self, '_cls_conf_sum'):
                self._cls_conf_sum = {}
            self._cls_conf_sum[cls_name] = self._cls_conf_sum.get(cls_name, 0) + conf
        self.today_total_images += 1
        # 记录每张图详情
        if not hasattr(self, '_image_log'):
            self._image_log = []
        self._image_log.append({
            'id': self.today_total_images,
            'time': __import__('datetime').datetime.now().strftime('%H:%M:%S'),
            'defects': [{k: d[k] for k in ['cls_name','conf']} for d in defects]
        })

        # 更新汇总面板
        total = sum(self.today_defect_count.values())
        for cls_name, cells in self.summary_cells.items():
            cnt = self.today_defect_count.get(cls_name, 0)
            cells['label'].setText(f"{cells['label'].text().split(':')[0]}: {cnt}")
        self.lbl_total.setText(f"| 总计: {total}")

        # 更新热力图（用实际图像尺寸校准坐标系）
        if hasattr(self, 'heatmap_widget') and hasattr(self.heatmap_widget, 'add_defects'):
            if self.current_image is not None:
                h, w = self.current_image.shape[:2]
                self.heatmap_widget.renderer.img_w = w
                self.heatmap_widget.renderer.img_h = h
            self.heatmap_widget.add_defects(defects)

        # 更新结果画布（绘制缺陷框，坐标缩放到显示尺寸）
        if hasattr(self, 'result_widget') and hasattr(self.result_widget, 'draw_defects'):
            display_defects = []
            for d in defects:
                dd = dict(d)
                dd['bbox'] = [v * getattr(self, '_display_scale', 1.0) for v in d['bbox']]
                display_defects.append(dd)
            self.result_widget.draw_defects(display_defects)

        # 超时告警
        if infer_ms > cfg.MAX_ALLOW_INFER_MS:
            self.lbl_status_time.setStyleSheet("color: #e06c75; font-weight: bold;")
        else:
            self.lbl_status_time.setStyleSheet("")

    def _on_inference_error(self, error_msg: str):
        """推理异常 → 弹窗"""
        QMessageBox.critical(self, "推理错误",
                             f"缺陷检测失败:\n{error_msg}\n\n"
                             "请检查模型权重和图像数据。")

    def _on_start_detect(self):
        """开始检测"""
        self.is_running = True
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.lbl_status_mode.setText("模式: 检测中")

        # 如果有相机widget，触发采集
        if hasattr(self, 'camera_widget') and hasattr(self.camera_widget, 'start_capture'):
            self.camera_widget.start_capture()

    def _on_stop_detect(self):
        """停止检测"""
        self.is_running = False
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_status_mode.setText("模式: 已停止")

        if hasattr(self, 'camera_widget') and hasattr(self.camera_widget, 'stop_capture'):
            self.camera_widget.stop_capture()

    def _on_open_image(self):
        """打开本地图片"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择钢材图像",
            cfg.RAW_DATA_PATH if os.path.exists(cfg.RAW_DATA_PATH) else ".",
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.tiff);;所有文件 (*.*)"
        )
        if file_path:
            import cv2
            img = cv2.imread(file_path)
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if self.engine:
                    result = self.engine.infer(img_rgb, os.path.basename(file_path))
                    self._on_inference_done(result)
                # 显示图像
                if hasattr(self, 'result_widget') and hasattr(self.result_widget, 'set_image'):
                    self.result_widget.set_image(img_rgb)
            else:
                QMessageBox.warning(self, "图像错误",
                                    f"无法读取图像:\n{file_path}")

    def _on_reset_all(self):
        self._on_clear_results()
        self.today_defect_count.clear()
        self.today_total_images = 0
        self.today_start_time = datetime.now()

    def _on_toggle_heatmap(self):
        if hasattr(self, 'result_widget') and hasattr(self.result_widget, 'toggle_heatmap'):
            self.result_widget.toggle_heatmap()

    def _on_clear_results(self):
        self._prev_defects = []
        if hasattr(self, 'result_widget') and hasattr(self.result_widget, 'clear'):
            self.result_widget.clear()
        self.today_defect_count.clear()
        self.today_total_images = 0
        self._cls_conf_sum = {}
        self._image_log = []
        for cls_name, cells in self.summary_cells.items():
            cn = cells['label'].text().split(':')[0]
            cells['label'].setText(f"{cn}: 0")
        self.lbl_total.setText("| 总计: 0")

    def _on_toggle_theme(self):
        if self.toggle_theme_fn:
            self.toggle_theme_fn()

    def _on_conf_changed(self, value):
        conf = value / 500.0
        if self.engine:
            self.engine.conf_thresh = conf

    def _on_smooth_changed(self, value):
        """框平滑度调整 (value/200)"""
        smooth = value / 200.0
        self.lbl_smooth.setText(f"{smooth:.2f}")
        self._smooth_alpha = 1.0 - smooth

    def _on_screenshot(self):
        save_dir = os.path.join(PROJECT_ROOT, 'screenshots')
        os.makedirs(save_dir, exist_ok=True)
        from datetime import datetime
        fname = datetime.now().strftime('%Y%m%d_%H%M%S') + '.png'
        path = os.path.join(save_dir, fname)
        if hasattr(self, 'result_widget') and hasattr(self.result_widget, 'canvas'):
            pix = self.result_widget.canvas.grab()
            pix.save(path, 'PNG')
            self.lbl_status_mode.setText(f'已截图: {fname}')

    def _on_show_detail(self):
        total = sum(self.today_defect_count.values())
        cls_names_cn = {'crazing':'龟裂','inclusion':'夹杂','patches':'斑块',
                        'pitted_surface':'麻点','rolled_in_scale':'氧化皮','scratches':'划痕'}
        # 分类汇总
        msg = f'===== 分类汇总 =====\n检测图像: {self.today_total_images}张  总缺陷: {total}个\n\n'
        for cls_name in cfg.CLASS_NAMES:
            cnt = self.today_defect_count.get(cls_name, 0)
            pct = f"{cnt/max(total,1)*100:.1f}%" if total > 0 else "-"
            avg_c = self._cls_conf_sum.get(cls_name, 0) / max(cnt, 1) if cnt > 0 else 0
            cn = cls_names_cn.get(cls_name, cls_name)
            msg += f'{cn}: {cnt}个({pct}) 均置信度{avg_c:.2f}\n'
        # 逐图明细（最近20张）
        if hasattr(self, '_image_log') and self._image_log:
            msg += f'\n===== 逐图明细(最近20张) =====\n'
            for log in self._image_log[-20:]:
                defs = log['defects']
                if defs:
                    cn_map = {'crazing':'龟裂','inclusion':'夹杂','patches':'斑块',
                              'pitted_surface':'麻点','rolled_in_scale':'氧化皮','scratches':'划痕'}
                    items = ', '.join(f"{cn_map.get(d['cls_name'],d['cls_name'])}({d['conf']:.2f})" for d in defs)
                    msg += f"#{log['id']} {log['time']}: {items}\n"
                else:
                    msg += f"#{log['id']} {log['time']}: 无缺陷\n"
        QMessageBox.information(self, "检测详细统计", msg)

    def _on_export_report(self):
        from datetime import datetime
        total = sum(self.today_defect_count.values())
        cls_names_cn = {'crazing':'龟裂','inclusion':'夹杂','patches':'斑块',
                        'pitted_surface':'麻点','rolled_in_scale':'氧化皮','scratches':'划痕'}
        report_dir = os.path.join(PROJECT_ROOT, 'reports')
        os.makedirs(report_dir, exist_ok=True)
        fname = datetime.now().strftime('%Y%m%d_%H%M%S') + '.txt'
        path = os.path.join(report_dir, fname)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('='*50 + '\n')
            f.write('  钢盾智检 检测报表\n')
            f.write('='*50 + '\n')
            f.write(f'生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
            f.write(f'检测图像数: {self.today_total_images}\n')
            f.write(f'总缺陷数: {total}\n\n')
            f.write(f'{"类别":<12}{"检出数":>6}{"占比":>8}{"均置信度":>10}\n')
            f.write('-'*36 + '\n')
            for cls_name in cfg.CLASS_NAMES:
                cnt = self.today_defect_count.get(cls_name, 0)
                pct = f"{cnt/max(total,1)*100:.1f}%" if total > 0 else "-"
                avg_c = self._cls_conf_sum.get(cls_name, 0) / max(cnt, 1)
                cn = cls_names_cn.get(cls_name, cls_name)
                f.write(f'{cn:<12}{cnt:>6}{pct:>8}{avg_c:>10.2f}\n')
            f.write('-'*36 + '\n')
            f.write(f'{"总计":<12}{total:>6}\n')
            f.write('='*50 + '\n')
            # 逐图明细
            if hasattr(self, '_image_log') and self._image_log:
                f.write('\n逐图明细:\n')
                f.write('-'*50 + '\n')
                for log in self._image_log:
                    defs = log['defects']
                    if defs:
                        cn_map2 = {'crazing':'龟裂','inclusion':'夹杂','patches':'斑块',
                                   'pitted_surface':'麻点','rolled_in_scale':'氧化皮','scratches':'划痕'}
                        items = ', '.join(f"{cn_map2.get(d['cls_name'],d['cls_name'])}({d['conf']:.2f})" for d in defs)
                        f.write(f"#{log['id']} {log['time']}: {items}\n")
                    else:
                        f.write(f"#{log['id']} {log['time']}: 无缺陷\n")
        self.lbl_status_mode.setText(f'报表: {fname}')
        QMessageBox.information(self, "导出成功", f"报表已保存:\n{path}")

    def _on_about(self):
        QMessageBox.about(self, "关于 钢盾智检",
            "<h2>钢盾智检 v1.0</h2>"
            "<p>钢材表面缺陷智能检测系统</p>"
            "<p>6类缺陷检测 | 全离线 | 一键exe</p>")

    def _on_export_excel(self):
        QMessageBox.information(self, "导出", "Excel导出功能已移除")

    @staticmethod
    def _box_iou(box1, box2):
        """计算两个bbox的IoU，用于帧间平滑匹配"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (area1 + area2 - inter + 1e-6)

    def closeEvent(self, event):
        self._on_stop_detect()
        if self.infer_thread and self.infer_thread.isRunning():
            self.infer_thread.quit()
            self.infer_thread.wait(2000)
        event.accept()

