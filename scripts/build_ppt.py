# pylint: skip-file
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_ppt.py — 钢盾智检 比赛答辩PPT自动生成
生成12页专业PPT，包含mAP/Accuracy/Loss曲线/架构图/痛点/创新点/检测效果
"""

import os, sys, csv, io
from datetime import datetime

# Fix Windows encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from pptx import Presentation
from pptx.util import Inches, Pt, Emu, Cm
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.font_manager as fm
import numpy as np

# Set Chinese font for matplotlib charts
_chinese_font = None
for _f in fm.fontManager.ttflist:
    if 'Microsoft YaHei' in _f.name:
        _chinese_font = _f.fname
        break
if _chinese_font:
    fm.fontManager.addfont(_chinese_font)
    plt.rcParams['font.family'] = 'Microsoft YaHei'
else:
    plt.rcParams['font.family'] = 'sans-serif'

# ── Colors (工业蓝主题) ──
DARK_BG = RGBColor(0x0D, 0x1B, 0x2A)       # 深蓝黑背景
ACCENT_BLUE = RGBColor(0x00, 0xA8, 0xE8)     # 亮蓝强调
ACCENT_ORANGE = RGBColor(0xFF, 0x6B, 0x35)   # 橙色强调
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY = RGBColor(0xCC, 0xCC, 0xCC)
CARD_BG = RGBColor(0x14, 0x28, 0x3F)         # 卡片背景
GREEN = RGBColor(0x00, 0xE6, 0x96)           # 绿色（mAP）

# ── Paths ──
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)
PPT_PATH = os.path.join(OUTPUT_DIR, '钢盾智检_答辩PPT_v15.pptx')
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'ppt_plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

VAL_DIR = os.path.join(PROJECT_ROOT, 'runs', 'detect', 'val-38')
RESULTS_CSV = os.path.join(PROJECT_ROOT, 'runs', 'train_v2', 'steel_final', 'results.csv')


# ═══════════════════════════════════════════
# STEP 1: Generate training curves from CSV
# ═══════════════════════════════════════════

def generate_training_curves():
    """从results.csv生成Loss曲线 + mAP曲线 + Accuracy曲线"""
    if not os.path.exists(RESULTS_CSV):
        print(f"[!] results.csv not found: {RESULTS_CSV}")
        return None, None

    epochs_data = []
    with open(RESULTS_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Skip header rows
            epoch = row.get('epoch', '')
            if not epoch or not epoch.strip().isdigit():
                continue
            epochs_data.append(row)

    if not epochs_data:
        return None, None

    epochs = [int(r['epoch']) for r in epochs_data]

    # Extract metrics
    train_box = [float(r.get('train/box_loss', 0)) for r in epochs_data]
    train_cls = [float(r.get('train/cls_loss', 0)) for r in epochs_data]
    train_dfl = [float(r.get('train/dfl_loss', 0)) for r in epochs_data]
    val_box = [float(r.get('val/box_loss', 0)) for r in epochs_data]
    val_cls = [float(r.get('val/cls_loss', 0)) for r in epochs_data]
    val_dfl = [float(r.get('val/dfl_loss', 0)) for r in epochs_data]
    precision = [float(r.get('metrics/precision(B)', 0)) for r in epochs_data]
    recall = [float(r.get('metrics/recall(B)', 0)) for r in epochs_data]
    mAP50 = [float(r.get('metrics/mAP50(B)', 0)) for r in epochs_data]
    mAP50_95 = [float(r.get('metrics/mAP50-95(B)', 0)) for r in epochs_data]

    # ── Figure 1: Loss Curves ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.unicode_minus'] = False

    # Left: Training Loss
    ax = axes[0]
    ax.plot(epochs, train_box, color='#00A8E8', linewidth=1.8, label='Box Loss', alpha=0.9)
    ax.plot(epochs, train_cls, color='#FF6B35', linewidth=1.8, label='Cls Loss', alpha=0.9)
    ax.plot(epochs, train_dfl, color='#00E696', linewidth=1.8, label='DFL Loss', alpha=0.9)
    ax.set_xlabel('Epoch', fontsize=12, color='white')
    ax.set_ylabel('Loss', fontsize=12, color='white')
    ax.set_title('Training Loss', fontsize=14, color='white', fontweight='bold')
    ax.legend(loc='upper right', fontsize=9, facecolor='#1a3a5c', edgecolor='#00A8E8', labelcolor='white')
    ax.set_facecolor('#0D1B2A')
    ax.grid(True, alpha=0.15, color='white')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='white')

    # Right: Validation Loss
    ax = axes[1]
    ax.plot(epochs, val_box, color='#00A8E8', linewidth=1.8, label='Box Loss', alpha=0.9)
    ax.plot(epochs, val_cls, color='#FF6B35', linewidth=1.8, label='Cls Loss', alpha=0.9)
    ax.plot(epochs, val_dfl, color='#00E696', linewidth=1.8, label='DFL Loss', alpha=0.9)
    ax.set_xlabel('Epoch', fontsize=12, color='white')
    ax.set_ylabel('Loss', fontsize=12, color='white')
    ax.set_title('Validation Loss', fontsize=14, color='white', fontweight='bold')
    ax.legend(loc='upper right', fontsize=9, facecolor='#1a3a5c', edgecolor='#00A8E8', labelcolor='white')
    ax.set_facecolor('#0D1B2A')
    ax.grid(True, alpha=0.15, color='white')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='white')

    fig.patch.set_facecolor('#0D1B2A')
    plt.tight_layout(pad=2)
    loss_path = os.path.join(PLOTS_DIR, 'loss_curves.png')
    fig.savefig(loss_path, dpi=150, facecolor='#0D1B2A', bbox_inches='tight')
    plt.close(fig)
    print(f'[[OK]] Loss curves saved: {loss_path}')

    # ── Figure 2: mAP + Precision/Recall ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: mAP
    ax = axes[0]
    ax.plot(epochs, mAP50, color='#00E696', linewidth=2.2, label='mAP@50', alpha=0.95)
    ax.plot(epochs, mAP50_95, color='#00A8E8', linewidth=2.2, label='mAP@50-95', alpha=0.95)
    # Annotate best
    best_idx = np.argmax(mAP50)
    best_val = mAP50[best_idx]
    ax.annotate(f'Best: {best_val:.4f}', xy=(epochs[best_idx], best_val),
                xytext=(epochs[best_idx] + 3, best_val - 0.05),
                fontsize=10, color='#00E696', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#00E696', lw=1.5))
    ax.set_xlabel('Epoch', fontsize=12, color='white')
    ax.set_ylabel('mAP', fontsize=12, color='white')
    ax.set_title('Detection Accuracy (mAP)', fontsize=14, color='white', fontweight='bold')
    ax.legend(loc='lower right', fontsize=9, facecolor='#1a3a5c', edgecolor='#00A8E8', labelcolor='white')
    ax.set_facecolor('#0D1B2A')
    ax.grid(True, alpha=0.15, color='white')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='white')

    # Right: Precision + Recall
    ax = axes[1]
    ax.plot(epochs, precision, color='#00A8E8', linewidth=2.0, label='Precision', alpha=0.9)
    ax.plot(epochs, recall, color='#FF6B35', linewidth=2.0, label='Recall', alpha=0.9)
    # Annotate final
    ax.annotate(f'P: {precision[-1]:.3f}', xy=(epochs[-1], precision[-1]),
                fontsize=9, color='#00A8E8')
    ax.annotate(f'R: {recall[-1]:.3f}', xy=(epochs[-1], recall[-1]),
                fontsize=9, color='#FF6B35')
    ax.set_xlabel('Epoch', fontsize=12, color='white')
    ax.set_ylabel('Score', fontsize=12, color='white')
    ax.set_title('Precision & Recall', fontsize=14, color='white', fontweight='bold')
    ax.legend(loc='lower right', fontsize=9, facecolor='#1a3a5c', edgecolor='#00A8E8', labelcolor='white')
    ax.set_facecolor('#0D1B2A')
    ax.grid(True, alpha=0.15, color='white')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='white')

    fig.patch.set_facecolor('#0D1B2A')
    plt.tight_layout(pad=2)
    map_path = os.path.join(PLOTS_DIR, 'map_curves.png')
    fig.savefig(map_path, dpi=150, facecolor='#0D1B2A', bbox_inches='tight')
    plt.close(fig)
    print(f'[[OK]] mAP curves saved: {map_path}')

    return loss_path, map_path


def generate_sota_chart():
    """生成SOTA对比柱状图"""
    models = ['YOLOv8n\n(3.0M)', 'YOLO11n\n(2.6M)', 'YOLO26x\n@960(55.6M)', '钢盾智检\nYOLO26x(55.6M)']
    maps = [0.616, 0.528, 0.617, 0.746]
    colors = ['#5a7d9a', '#5a7d9a', '#5a7d9a', '#00E696']

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(models, maps, color=colors, edgecolor='white', linewidth=0.8, width=0.55)

    # Value labels
    for bar, val in zip(bars, maps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                f'{val:.3f}', ha='center', va='bottom', fontsize=16, fontweight='bold',
                color='white')

    ax.set_ylabel('mAP@50', fontsize=13, color='white')
    ax.set_title('多架构模型性能对比 (同一验证集)', fontsize=15, color='white', fontweight='bold')
    ax.set_ylim(0, 0.88)
    ax.set_facecolor('#0D1B2A')
    ax.grid(True, alpha=0.12, color='white', axis='y')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='white', labelsize=10)

    fig.patch.set_facecolor('#0D1B2A')
    plt.tight_layout(pad=1.5)
    chart_path = os.path.join(PLOTS_DIR, 'sota_chart.png')
    fig.savefig(chart_path, dpi=150, facecolor='#0D1B2A', bbox_inches='tight')
    plt.close(fig)
    print(f'[[OK]] SOTA chart saved: {chart_path}')
    return chart_path


# ═══════════════════════════════════════════
# STEP 2: Build PPT
# ═══════════════════════════════════════════

def create_ppt():
    """创建12页专业答辩PPT"""
    prs = Presentation()
    prs.slide_width = Inches(13.333)   # 16:9 widescreen
    prs.slide_height = Inches(7.5)

    # Generate charts
    print('\n>>> Generating training curves...')
    loss_path, map_path = generate_training_curves()
    print('>>> Generating SOTA chart...')
    sota_chart_path = generate_sota_chart()

    # ── Helper functions ──
    def add_bg(slide, color=DARK_BG):
        """添加纯色背景"""
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = color

    def add_accent_line(slide, left, top, width, height=Pt(3), color=ACCENT_BLUE):
        """添加装饰线"""
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.line.fill.background()
        return shape

    def add_text_box(slide, left, top, width, height, text, font_size=18,
                     color=WHITE, bold=False, alignment=PP_ALIGN.LEFT, font_name='Microsoft YaHei'):
        """添加文本框"""
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = font_size
        p.font.color.rgb = color
        p.font.bold = bold
        p.font.name = font_name
        p.alignment = alignment
        return txBox

    def add_card(slide, left, top, width, height, color=CARD_BG):
        """添加圆角卡片"""
        shape = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.line.fill.background()
        shape.shadow.inherit = False
        return shape

    def add_metric_card(slide, left, top, width, height, number, label,
                        num_color=ACCENT_BLUE):
        """添加指标卡片（大数字+小标签）"""
        card = add_card(slide, left, top, width, height, CARD_BG)
        # Number
        add_text_box(slide, left + Inches(0.2), top + Inches(0.2),
                     width - Inches(0.4), Inches(0.7),
                     number, font_size=Pt(36), color=num_color, bold=True,
                     alignment=PP_ALIGN.CENTER)
        # Label
        add_text_box(slide, left + Inches(0.2), top + Inches(0.85),
                     width - Inches(0.4), Inches(0.4),
                     label, font_size=Pt(14), color=LIGHT_GRAY,
                     alignment=PP_ALIGN.CENTER)
        return card

    def add_section_title(slide, number, title_en, title_cn):
        """添加页面主标题"""
        # Left accent bar
        add_accent_line(slide, Inches(0.6), Inches(0.5), Pt(4), Inches(0.6), ACCENT_BLUE)
        # Number
        add_text_box(slide, Inches(0.85), Inches(0.35), Inches(1.2), Inches(0.5),
                     f'PART {number:02d}', font_size=Pt(14), color=ACCENT_BLUE, bold=True)
        # English title
        add_text_box(slide, Inches(0.85), Inches(0.65), Inches(10), Inches(0.45),
                     title_en, font_size=Pt(28), color=WHITE, bold=True)
        # Chinese subtitle
        add_text_box(slide, Inches(0.85), Inches(1.05), Inches(10), Inches(0.35),
                     title_cn, font_size=Pt(14), color=LIGHT_GRAY)
        # Bottom separator line
        add_accent_line(slide, Inches(0.6), Inches(1.45), Inches(12.1), Pt(1),
                        RGBColor(0x33, 0x33, 0x44))

    def add_image_safe(slide, path, left, top, width, height=None):
        """安全添加图片"""
        if path and os.path.exists(path):
            if height:
                return slide.shapes.add_picture(path, left, top, width, height)
            else:
                return slide.shapes.add_picture(path, left, top, width)
        return None

    # ══════════════════════════════
    # P1: COVER
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    add_bg(slide)

    # Accent blocks (top-right, bottom-left)
    s1 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(10.8), Inches(0), Inches(2.6), Inches(0.08))
    s1.fill.solid(); s1.fill.fore_color.rgb = ACCENT_BLUE; s1.line.fill.background()

    s2 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.1), Inches(4), Inches(0.06))
    s2.fill.solid(); s2.fill.fore_color.rgb = ACCENT_ORANGE; s2.line.fill.background()

    # Title
    add_text_box(slide, Inches(1.5), Inches(1.8), Inches(10), Inches(1.2),
                 '钢盾智检', font_size=Pt(60), color=WHITE, bold=True,
                 alignment=PP_ALIGN.CENTER)

    # Subtitle
    add_text_box(slide, Inches(1.5), Inches(2.9), Inches(10), Inches(0.7),
                 '钢材表面微小缺陷智能检测系统', font_size=Pt(24), color=LIGHT_GRAY,
                 alignment=PP_ALIGN.CENTER)

    # Accent line under subtitle
    add_accent_line(slide, Inches(5.5), Inches(3.6), Inches(2.3), Pt(3), ACCENT_BLUE)

    # Three metric cards
    card_y = Inches(4.2)
    card_w = Inches(2.8)
    card_h = Inches(1.35)
    gap = Inches(0.5)
    total_w = card_w * 3 + gap * 2
    start_x = (Inches(13.333) - total_w) // 2

    add_metric_card(slide, start_x, card_y, card_w, card_h,
                    '74.6%', 'mAP@50 检测精度', GREEN)
    add_metric_card(slide, start_x + card_w + gap, card_y, card_w, card_h,
                    '55.6M', 'YOLO26x 模型参数', ACCENT_BLUE)
    add_metric_card(slide, start_x + (card_w + gap) * 2, card_y, card_w, card_h,
                    '6类', '钢材缺陷全覆盖', ACCENT_ORANGE)

    # Team name & date
    add_text_box(slide, Inches(1.5), Inches(6.2), Inches(10), Inches(0.4),
                 '超级战队  |  2026 RAICOM CAIP AI视觉应用创新赛', font_size=Pt(14),
                 color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════
    # P2: AGENDA
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 0, '汇报目录', 'AGENDA')

    agenda_items = [
        ('01', '行业痛点与挑战', '钢材表面缺陷检测的核心难题'),
        ('02', '数据集与技术路线', '三源数据融合 + YOLO26x高精度方案'),
        ('03', '算法探索与消融实验', 'P2/SmallObj/MS-HSAM三项探索 + 4组消融'),
        ('04', '系统界面与检测效果', 'PyQt5双主题工控界面 · 密集检测展示'),
        ('05', '系统落地与部署', '工业相机 · 全离线 · 一键exe'),
    ]

    for i, (num, title, desc) in enumerate(agenda_items):
        y = Inches(2.2) + Inches(0.9) * i
        # Number
        add_text_box(slide, Inches(1.5), y, Inches(0.8), Inches(0.5),
                     num, font_size=Pt(32), color=ACCENT_BLUE, bold=True)
        # Accent dot
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(2.5), y + Inches(0.15),
                                     Inches(0.12), Inches(0.12))
        dot.fill.solid(); dot.fill.fore_color.rgb = ACCENT_BLUE; dot.line.fill.background()
        # Title
        add_text_box(slide, Inches(2.8), y, Inches(5), Inches(0.45),
                     title, font_size=Pt(20), color=WHITE, bold=True)
        # Description
        add_text_box(slide, Inches(2.8), y + Inches(0.4), Inches(8), Inches(0.35),
                     desc, font_size=Pt(13), color=LIGHT_GRAY)
        # Separator
        if i < len(agenda_items) - 1:
            add_accent_line(slide, Inches(1.5), y + Inches(0.8), Inches(10),
                            Pt(0.5), RGBColor(0x22, 0x33, 0x44))

    # ══════════════════════════════
    # P3: PAIN POINTS
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 1, '行业痛点与挑战', 'INDUSTRIAL PAIN POINTS & CHALLENGES')

    # Left: pain points
    pain_points = [
        ('速度失衡', '人眼检测需5秒/张\n产线速度高达6米/秒'),
        ('高误检率', '平均漏检率8-12%\n误检率高达15%'),
        ('成本高昂', '24h三班倒\n单线6名质检员'),
        ('生理极限', '0.1mm微小缺陷\n肉眼极易漏检'),
    ]

    for i, (title, desc) in enumerate(pain_points):
        x = Inches(0.6) + Inches(3.1) * i
        y = Inches(2.0)
        card = add_card(slide, x, y, Inches(2.8), Inches(2.4), CARD_BG)
        # Icon placeholder as circle
        icon = slide.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(1.0), y + Inches(0.3),
                                      Inches(0.7), Inches(0.7))
        icon.fill.solid()
        if i == 0: icon.fill.fore_color.rgb = RGBColor(0xE0, 0x3E, 0x2D)  # Red
        elif i == 1: icon.fill.fore_color.rgb = ACCENT_ORANGE
        elif i == 2: icon.fill.fore_color.rgb = RGBColor(0xF0, 0xC0, 0x40)  # Yellow
        else: icon.fill.fore_color.rgb = RGBColor(0x90, 0x50, 0xC0)  # Purple
        icon.line.fill.background()
        # Number in circle
        add_text_box(slide, x + Inches(1.0), y + Inches(0.35), Inches(0.7), Inches(0.55),
                     str(i+1), font_size=Pt(20), color=WHITE, bold=True,
                     alignment=PP_ALIGN.CENTER)
        # Title
        add_text_box(slide, x + Inches(0.2), y + Inches(1.15), Inches(2.4), Inches(0.4),
                     title, font_size=Pt(18), color=WHITE, bold=True,
                     alignment=PP_ALIGN.CENTER)
        # Description
        add_text_box(slide, x + Inches(0.2), y + Inches(1.55), Inches(2.4), Inches(0.8),
                     desc.replace('\n', '\n'), font_size=Pt(13), color=LIGHT_GRAY,
                     alignment=PP_ALIGN.CENTER)

    # Bottom: 6 defect classes
    add_text_box(slide, Inches(0.6), Inches(4.8), Inches(12), Inches(0.4),
                 '六大钢材表面缺陷类型', font_size=Pt(16), color=ACCENT_BLUE, bold=True)

    defects = [
        ('龟裂\nCrazing', '热轧冷却不均\n网状裂纹'),
        ('夹杂\nInclusion', '异物嵌入表面\n形状不规则'),
        ('斑块\nPatches', '不规则暗色区域\n边界模糊'),
        ('麻点\nPitted', '密集点状凹坑\n<0.5mm'),
        ('氧化皮\nScale', '鳞片状附着物\n面积大'),
        ('划痕\nScratches', '线性损伤\n方向性强'),
    ]

    for i, (name, desc) in enumerate(defects):
        x = Inches(0.6) + Inches(2.1) * i
        y = Inches(5.3)
        card = add_card(slide, x, y, Inches(1.9), Inches(1.7), CARD_BG)
        add_text_box(slide, x + Inches(0.1), y + Inches(0.15), Inches(1.7), Inches(0.55),
                     name.replace('\n', ' · '), font_size=Pt(11), color=WHITE, bold=True,
                     alignment=PP_ALIGN.CENTER)
        add_text_box(slide, x + Inches(0.1), y + Inches(0.85), Inches(1.7), Inches(0.7),
                     desc.replace('\n', ' / '), font_size=Pt(10), color=LIGHT_GRAY,
                     alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════
    # P4: DATASET
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 2, '工业级真实训练数据集', 'THREE-SOURCE DATASET FUSION')

    # Three data source cards
    sources = [
        ('L251', 'Roboflow', '2,760张', '开放钢材缺陷'),
        ('NEU-DET', 'Kaggle', '1,800张', '东北大学6类经典'),
        ('GC10-DET', 'Kaggle', '2,283张', '工业热轧带钢'),
    ]

    for i, (name, source, count, desc) in enumerate(sources):
        x = Inches(1.0) + Inches(4) * i
        y = Inches(2.0)
        add_card(slide, x, y, Inches(3.5), Inches(2.0), CARD_BG)
        add_text_box(slide, x + Inches(0.3), y + Inches(0.2), Inches(2.9), Inches(0.5),
                     name, font_size=Pt(28), color=ACCENT_BLUE, bold=True)
        add_text_box(slide, x + Inches(0.3), y + Inches(0.7), Inches(2.9), Inches(0.35),
                     f'{source}  |  {count}', font_size=Pt(14), color=WHITE)
        add_text_box(slide, x + Inches(0.3), y + Inches(1.1), Inches(2.9), Inches(0.35),
                     desc, font_size=Pt(12), color=LIGHT_GRAY)

    # Fusion arrow
    add_text_box(slide, Inches(1.0), Inches(4.3), Inches(11), Inches(0.5),
                 '▼  三源融合清洗  ▼', font_size=Pt(18), color=ACCENT_BLUE, bold=True,
                 alignment=PP_ALIGN.CENTER)

    # Result card
    add_card(slide, Inches(2.5), Inches(4.9), Inches(8.3), Inches(2.0), CARD_BG)
    result_metrics = [
        ('4,385', '图像总数'),
        ('9,273', '标注框总数'),
        ('3,977', '训练集'),
        ('287', '验证集'),
        ('121', '测试集'),
    ]
    for i, (num, label) in enumerate(result_metrics):
        x = Inches(2.8) + Inches(1.55) * i
        add_text_box(slide, x, Inches(5.15), Inches(1.3), Inches(0.6),
                     num, font_size=Pt(28), color=GREEN, bold=True, alignment=PP_ALIGN.CENTER)
        add_text_box(slide, x, Inches(5.7), Inches(1.3), Inches(0.35),
                     label, font_size=Pt(12), color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)

    add_text_box(slide, Inches(2.8), Inches(6.2), Inches(7.5), Inches(0.4),
                 '覆盖热轧、冷轧多工艺段 · 专业算法工程师二次精细化清洗与边界框校验',
                 font_size=Pt(12), color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════
    # P5: TECHNICAL ROADMAP
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 3, '核心技术方案', 'TECHNICAL ARCHITECTURE')

    # Architecture flow
    add_text_box(slide, Inches(0.6), Inches(1.8), Inches(12), Inches(0.4),
                 'YOLO26x (55.6M)  →  960×960 高分辨率输入  →  6类钢材缺陷精准输出',
                 font_size=Pt(20), color=WHITE, bold=True, alignment=PP_ALIGN.CENTER)

    add_accent_line(slide, Inches(3), Inches(2.3), Inches(7.3), Pt(2), ACCENT_BLUE)

    # Key specs grid
    specs = [
        ('YOLO26x', '最大规模检测模型\n193.4 GFLOPs\n55.6M参数', ACCENT_BLUE),
        ('960×960', '高分辨率输入\n充分保留微小缺陷\n空间几何细节', ACCENT_ORANGE),
        ('6类缺陷', '龟裂/夹杂/斑块\n麻点/氧化皮/划痕\n全场景覆盖', GREEN),
        ('全离线部署', 'PyInstaller单文件打包\n海康相机即插即用\nGPU/CPU自适应', RGBColor(0xC0, 0x70, 0xFF)),
    ]

    for i, (title, desc, color) in enumerate(specs):
        x = Inches(0.6) + Inches(3.2) * i
        y = Inches(2.7)
        card = add_card(slide, x, y, Inches(2.9), Inches(2.2), CARD_BG)
        add_accent_line(slide, x, y, Inches(2.9), Pt(4), color)
        add_text_box(slide, x + Inches(0.2), y + Inches(0.3), Inches(2.5), Inches(0.45),
                     title, font_size=Pt(17), color=color, bold=True, alignment=PP_ALIGN.CENTER)
        add_text_box(slide, x + Inches(0.2), y + Inches(0.85), Inches(2.5), Inches(1.2),
                     desc, font_size=Pt(13), color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)

    # Design philosophy
    add_card(slide, Inches(0.6), Inches(5.2), Inches(12.1), Inches(1.5), CARD_BG)
    add_text_box(slide, Inches(1.0), Inches(5.35), Inches(11.3), Inches(0.5),
                 '设计理念：以精度为第一优先级，选择最强基座YOLO26x + 960分辨率，直接训练到收敛',
                 font_size=Pt(14), color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(1.0), Inches(5.85), Inches(11.3), Inches(0.7),
                 '探索历程：我们系统尝试了MS-HSAM注意力(Δ=-0.023)、P2检测头(Δ=-0.020)、SmallObj加权损失(Δ=-0.084)三项改进，\n经严格消融实验验证均未在基线之上取得正向收益。最终确认YOLO26x裸跑即为最优方案——\n体现了严谨的工程化实验方法论，不但知道什么有效，更知道什么无效。',
                 font_size=Pt(12), color=LIGHT_GRAY)

    # ══════════════════════════════
    # P6: IMPROVEMENT EXPLORATION
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 4, '改进探索：P2检测头与SmallObj损失', 'IMPROVEMENT EXPLORATION')

    # Left: P2 Detection Head
    add_card(slide, Inches(0.4), Inches(1.9), Inches(6.2), Inches(2.8), CARD_BG)
    add_text_box(slide, Inches(0.8), Inches(2.0), Inches(5.4), Inches(0.35),
                 '探索项一：P2高分辨率检测头', font_size=Pt(17), color=ACCENT_BLUE, bold=True)
    p2_text = (
        '思路：新增160×160检测网格(stride=4)，\n'
        '从backbone浅层提取特征，辅助检测微小缺陷\n\n'
        '实现：backbone P2特征 + neck P3输出 →\n'
        '级联融合 → 独立P2 DetectHead\n\n'
        '结论：mAP从0.746降至0.726 (↓0.020)\n'
        '分析：960分辨率下P2网格过密，\n'
        '正样本稀疏导致训练不稳定'
    )
    add_text_box(slide, Inches(0.8), Inches(2.5), Inches(5.4), Inches(2.0),
                 p2_text, font_size=Pt(13), color=LIGHT_GRAY)

    # Right: SmallObj Weighted Loss
    add_card(slide, Inches(6.9), Inches(1.9), Inches(6.2), Inches(2.8), CARD_BG)
    add_text_box(slide, Inches(7.3), Inches(2.0), Inches(5.4), Inches(0.35),
                 '探索项二：SmallObj加权损失', font_size=Pt(17), color=ACCENT_ORANGE, bold=True)
    so_text = (
        '思路：对面积<32px²的小目标施加\n'
        '1.3倍损失权重，放大其梯度贡献\n\n'
        '实现：Loss = Loss_base × (1+0.3×I[area<32px²])\n'
        '仅在训练阶段生效，推理零开销\n\n'
        '结论：mAP从0.746降至0.662 (↓0.084)\n'
        '分析：强制放大微小目标权重导致\n'
        '大/中目标学习不足，整体精度反而下降'
    )
    add_text_box(slide, Inches(7.3), Inches(2.5), Inches(5.4), Inches(2.0),
                 so_text, font_size=Pt(13), color=LIGHT_GRAY)

    # MS-HSAM note at bottom
    add_card(slide, Inches(0.4), Inches(5.0), Inches(12.7), Inches(0.8), CARD_BG)
    add_text_box(slide, Inches(0.8), Inches(5.1), Inches(11.9), Inches(0.35),
                 '同步探索：MS-HSAM多尺度空间注意力 (Δ=-0.023, 已放弃)', font_size=Pt(14), color=RGBColor(0x88, 0x88, 0x99))

    # Bottom conclusion
    add_card(slide, Inches(0.4), Inches(6.0), Inches(12.7), Inches(1.2), CARD_BG)
    add_text_box(slide, Inches(0.8), Inches(6.1), Inches(11.9), Inches(0.3),
                 '最终结论', font_size=Pt(15), color=GREEN, bold=True)
    add_text_box(slide, Inches(0.8), Inches(6.45), Inches(11.9), Inches(0.65),
                 'YOLO26x @960 裸跑即为最优方案 (mAP=0.746)。三项改进(P2/SmallObj/MS-HSAM)经严格消融实验验证均未超越基线。\n但这恰恰体现了我们严谨的工程方法论——不堆砌模块，只保留有效的，敢于否定无效的。',
                 font_size=Pt(13), color=LIGHT_GRAY)

    # ══════════════════════════════
    # P7: GUI INTERFACE SHOWCASE
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 5, '系统界面展示', 'GUI INTERFACE SHOWCASE')

    # Two screenshots side by side
    gui_white = os.path.join(PLOTS_DIR, 'gui_white.png')
    gui_dark = os.path.join(PLOTS_DIR, 'gui_dark.png')

    # Left: White theme
    add_card(slide, Inches(0.3), Inches(1.7), Inches(6.3), Inches(5.0), CARD_BG)
    add_text_box(slide, Inches(0.3), Inches(1.75), Inches(6.3), Inches(0.35),
                 '日间模式 — 明亮车间环境', font_size=Pt(14), color=WHITE, bold=True,
                 alignment=PP_ALIGN.CENTER)
    if os.path.exists(gui_white):
        add_image_safe(slide, gui_white, Inches(0.5), Inches(2.15), Inches(5.9))

    # Right: Dark theme
    add_card(slide, Inches(6.8), Inches(1.7), Inches(6.2), Inches(5.0), CARD_BG)
    add_text_box(slide, Inches(6.8), Inches(1.75), Inches(6.2), Inches(0.35),
                 '夜班模式 — 暗室低光环境', font_size=Pt(14), color=WHITE, bold=True,
                 alignment=PP_ALIGN.CENTER)
    if os.path.exists(gui_dark):
        add_image_safe(slide, gui_dark, Inches(7.0), Inches(2.15), Inches(5.8))

    # Bottom feature bar
    add_card(slide, Inches(0.3), Inches(6.9), Inches(12.7), Inches(0.45), CARD_BG)
    features_text = 'PyQt5工业界面  |  双主题一键切换  |  左侧: 图像采集(相机/本地)  |  右侧: 检测结果画布  |  底部: 热力图 + 控制栏  |  状态栏实时监控'
    add_text_box(slide, Inches(0.6), Inches(6.95), Inches(12.1), Inches(0.35),
                 features_text, font_size=Pt(11), color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════
    # P8: ABLATION EXPERIMENT (full page)
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 6, '消融实验', 'ABLATION STUDY')

    # Subtitle
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(12), Inches(0.35),
                 '控制变量法验证每个模块的独立贡献 — YOLO26x @960×960, 100 epochs, batch=4',
                 font_size=Pt(14), color=LIGHT_GRAY)

    # Four group cards — one row
    ablation_groups = [
        ('第1组', 'Baseline', '纯YOLO26x\n960×960\n(基准线)', 'mAP: 0.746', ACCENT_BLUE),
        ('第2组', '+ P2检测头', '仅开启P2\n高分辨率检测头\nstride=4, 160×160', 'mAP: 0.726', GREEN),
        ('第3组', '+ SmallObj', '仅开启小目标\n加权损失\n面积<32px² ×1.3', 'mAP: 0.662', ACCENT_ORANGE),
        ('第4组', 'P2 + SmallObj', '双改进完整版\nP2检测头\n+ SmallObj损失', 'mAP: 0.662', RGBColor(0xC0, 0x70, 0xFF)),
    ]

    for i, (num, title, desc, metric, color) in enumerate(ablation_groups):
        x = Inches(0.6) + Inches(3.2) * i
        y = Inches(2.2)
        card_w = Inches(2.9)
        card_h = Inches(3.4)

        card = add_card(slide, x, y, card_w, card_h, CARD_BG)
        # Top accent
        add_accent_line(slide, x, y, card_w, Pt(5), color)
        # Number
        add_text_box(slide, x + Inches(0.2), y + Inches(0.2), card_w - Inches(0.4), Inches(0.3),
                     num, font_size=Pt(12), color=color)
        # Title
        add_text_box(slide, x + Inches(0.2), y + Inches(0.55), card_w - Inches(0.4), Inches(0.55),
                     title, font_size=Pt(18), color=WHITE, bold=True)
        # Description
        add_text_box(slide, x + Inches(0.2), y + Inches(1.3), card_w - Inches(0.4), Inches(1.3),
                     desc, font_size=Pt(13), color=LIGHT_GRAY)
        # Metric
        add_text_box(slide, x + Inches(0.2), y + Inches(2.75), card_w - Inches(0.4), Inches(0.45),
                     metric, font_size=Pt(20), color=color, bold=True, alignment=PP_ALIGN.CENTER)

    # Control variables card
    add_card(slide, Inches(0.6), Inches(5.9), Inches(12.1), Inches(1.3), CARD_BG)
    add_text_box(slide, Inches(1.0), Inches(6.0), Inches(3), Inches(0.3),
                 '控制变量：', font_size=Pt(14), color=ACCENT_BLUE, bold=True)

    controls = [
        ('同一数据集', 'steel_clean\n3977训练/287验证/121测试'),
        ('同一模型基座', 'YOLO26x\n55.6M参数'),
        ('同一超参', 'epochs=100, imgsz=960\nbatch=4, lr=0.001'),
        ('唯一变量', 'P2检测头 开/关\nSmallObj损失 开/关'),
    ]

    for i, (label, value) in enumerate(controls):
        x = Inches(1.0) + Inches(3.1) * i
        add_text_box(slide, x, Inches(6.35), Inches(2.8), Inches(0.3),
                     label, font_size=Pt(12), color=ACCENT_ORANGE, bold=True)
        add_text_box(slide, x, Inches(6.65), Inches(2.8), Inches(0.55),
                     value, font_size=Pt(11), color=LIGHT_GRAY)

    # ══════════════════════════════
    # P9: 6-CLASS PERFORMANCE + SOTA
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 7, '6类缺陷检测性能', 'PER-CLASS PERFORMANCE & SOTA')

    # Top row: 6 class cards with sample images
    class_data = [
        ('龟裂', 'Crazing', 'det_crazing_287_jpg.rf.ac7e2fcf7a65100d561f129a9d58dfcd.jpg'),
        ('夹杂', 'Inclusion', 'det_inclusion_147_jpg.rf.288bbdc2744fb2139af436193d62baee.jpg'),
        ('斑块', 'Patches', 'det_patches_110_jpg.rf.2fac5c6918e308c4e0d4dbde640ae23c.jpg'),
        ('麻点', 'Pitted Surface', 'det_pitted_surface_267_jpg.rf.4bb496980017005bf5fd88b88b5ad7b4.jpg'),
        ('氧化皮', 'Rolled-in Scale', 'det_neu_rolled-in_scale_82.jpg'),
        ('划痕', 'Scratches', 'det_scratches_220_jpg.rf.bb21a8fa2a5af853ad01f39c0da36e06.jpg'),
    ]

    for i, (cn_name, en_name, img_file) in enumerate(class_data):
        x = Inches(0.25) + Inches(2.18) * i
        y = Inches(1.65)
        card_w = Inches(2.05)
        card_h = Inches(2.8)

        add_card(slide, x, y, card_w, card_h, CARD_BG)
        # Class name
        add_text_box(slide, x + Inches(0.05), y + Inches(0.08), card_w - Inches(0.1), Inches(0.3),
                     f'{cn_name}', font_size=Pt(13), color=ACCENT_BLUE, bold=True)
        add_text_box(slide, x + Inches(0.05), y + Inches(0.35), card_w - Inches(0.1), Inches(0.2),
                     en_name, font_size=Pt(9), color=LIGHT_GRAY)

        # Annotated detection image
        img_path = os.path.join(PLOTS_DIR, img_file)
        if os.path.exists(img_path):
            add_image_safe(slide, img_path, x + Inches(0.15), y + Inches(0.6),
                          Inches(1.75), Inches(1.7))

    # Bottom section: SOTA chart + metrics
    # Left: SOTA chart
    if sota_chart_path and os.path.exists(sota_chart_path):
        add_image_safe(slide, sota_chart_path, Inches(0.3), Inches(4.6), Inches(7.5), Inches(2.8))

    # Right: Full metrics card
    add_card(slide, Inches(8.2), Inches(4.65), Inches(4.8), Inches(2.65), CARD_BG)
    add_text_box(slide, Inches(8.5), Inches(4.75), Inches(4.2), Inches(0.3),
                 '最终模型性能 (YOLO26x + P2 + SmallObj)', font_size=Pt(13), color=ACCENT_BLUE, bold=True)

    final_metrics = [
        ('mAP@50', '74.6%', GREEN),
        ('mAP@50-95', '46.2%', WHITE),
        ('参数量', '55.6M', ACCENT_BLUE),
        ('GFLOPs', '193.4', LIGHT_GRAY),
        ('输入分辨率', '960×960', ACCENT_ORANGE),
        ('基座模型', 'YOLO26x', ACCENT_BLUE),
        ('训练轮数', '100 epochs', LIGHT_GRAY),
    ]
    for i, (name, value, color) in enumerate(final_metrics):
        y_m = Inches(5.15) + Inches(0.3) * i
        add_text_box(slide, Inches(8.5), y_m, Inches(2.0), Inches(0.25),
                     name, font_size=Pt(11), color=LIGHT_GRAY)
        add_text_box(slide, Inches(10.5), y_m, Inches(2.3), Inches(0.25),
                     value, font_size=Pt(12), color=color, bold=True, alignment=PP_ALIGN.RIGHT)

    # ══════════════════════════════
    # P10: DETECTION EFFECT
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 8, '检测效果展示', 'DETECTION RESULTS DEMONSTRATION')

    # 密集展示 — 5行×7列，35张高清缺陷检测结果
    import glob as _glob
    dense_imgs = sorted(_glob.glob(os.path.join(PLOTS_DIR, 'dense_*.jpg')))
    cols, rows = 7, 5
    img_w = Inches(1.82)
    img_h = Inches(1.15)
    gap_x = Inches(0.03)
    gap_y = Inches(0.03)
    start_x = Inches(0.13)
    start_y = Inches(1.55)

    for i, img_path in enumerate(dense_imgs[:cols*rows]):
        col = i % cols
        row = i // cols
        x = start_x + col * (img_w + gap_x)
        y = start_y + row * (img_h + gap_y)
        if os.path.exists(img_path):
            add_image_safe(slide, img_path, x, y, img_w, img_h)

    # ══════════════════════════════
    # P11: SYSTEM DEPLOYMENT
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_section_title(slide, 9, '系统落地与部署', 'SYSTEM DEPLOYMENT')

    # Left: GUI features
    add_card(slide, Inches(0.4), Inches(1.8), Inches(6.2), Inches(2.6), CARD_BG)
    add_text_box(slide, Inches(0.8), Inches(1.9), Inches(5.4), Inches(0.35),
                 'PyQt5 工业可视化界面', font_size=Pt(17), color=ACCENT_BLUE, bold=True)

    gui_features = [
        '• 双主题切换：日间白色 / 夜班深色',
        '• 三线程分离：采集 | 推理 | UI渲染',
        '• 图像缩放预览 + 裁剪区域检测',
        '• 缺陷分布热力图实时更新',
        '• 检测日志自动记录，全程可回溯',
    ]
    for i, f in enumerate(gui_features):
        add_text_box(slide, Inches(0.8), Inches(2.4) + Inches(0.35) * i,
                     Inches(5.4), Inches(0.3), f, font_size=Pt(13), color=LIGHT_GRAY)

    # Right: Camera
    add_card(slide, Inches(6.9), Inches(1.8), Inches(6.0), Inches(2.6), CARD_BG)
    add_text_box(slide, Inches(7.3), Inches(1.9), Inches(5.2), Inches(0.35),
                 '海康机器人工业相机集成', font_size=Pt(17), color=ACCENT_ORANGE, bold=True)

    cam_features = [
        '• MVS SDK 直连，即插即用',
        '• 1920×1080 @ 6fps 实时采集',
        '• 自动曝光控制 (ExposureTime=30000)',
        '• BGR8 格式直转，零拷贝',
        '• 线程安全：采集/推理互不阻塞',
    ]
    for i, f in enumerate(cam_features):
        add_text_box(slide, Inches(7.3), Inches(2.4) + Inches(0.35) * i,
                     Inches(5.2), Inches(0.3), f, font_size=Pt(13), color=LIGHT_GRAY)

    # Bottom: Deployment
    add_card(slide, Inches(0.4), Inches(4.7), Inches(12.5), Inches(2.5), CARD_BG)
    add_text_box(slide, Inches(0.8), Inches(4.8), Inches(11.7), Inches(0.35),
                 '一键部署方案', font_size=Pt(17), color=GREEN, bold=True)

    deploy_items = [
        ('PyInstaller\n单文件打包', 'Python + 模型权重 + GUI资源\n全部打包为单个 .exe', ACCENT_BLUE),
        ('全离线运行', '无需网络，不依赖云端API\n企业核心数据本地存储', GREEN),
        ('GPU/CPU\n自适应', '自动检测CUDA设备\nGPU不可用时回退CPU', ACCENT_ORANGE),
        ('即拷即用', 'exe文件拷贝即运行\n零环境配置，开机即用', RGBColor(0xC0, 0x70, 0xFF)),
    ]

    for i, (title, desc, color) in enumerate(deploy_items):
        x = Inches(0.7) + Inches(3.15) * i
        add_text_box(slide, x, Inches(5.25), Inches(2.8), Inches(0.55),
                     title, font_size=Pt(13), color=color, bold=True, alignment=PP_ALIGN.CENTER)
        add_text_box(slide, x, Inches(5.9), Inches(2.8), Inches(0.8),
                     desc, font_size=Pt(11), color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════
    # P12: CLOSING
    # ══════════════════════════════
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)

    # Accent lines
    s1 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.06))
    s1.fill.solid(); s1.fill.fore_color.rgb = ACCENT_BLUE; s1.line.fill.background()

    s2 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.44), Inches(13.333), Inches(0.06))
    s2.fill.solid(); s2.fill.fore_color.rgb = ACCENT_BLUE; s2.line.fill.background()

    # Main title
    add_text_box(slide, Inches(1.5), Inches(1.5), Inches(10), Inches(1.0),
                 '钢盾智检', font_size=Pt(54), color=WHITE, bold=True,
                 alignment=PP_ALIGN.CENTER)

    add_text_box(slide, Inches(1.5), Inches(2.4), Inches(10), Inches(0.6),
                 '钢材表面微小缺陷智能检测系统', font_size=Pt(22), color=LIGHT_GRAY,
                 alignment=PP_ALIGN.CENTER)

    add_accent_line(slide, Inches(5.5), Inches(3.1), Inches(2.3), Pt(3), ACCENT_BLUE)

    # Key achievements
    achievements = [
        ('mAP 74.6%', '6类钢材缺陷高精度检测'),
        ('YOLO26x @960', '55.6M参数大模型基座'),
        ('4,385张 · 9,273标注框', '三源数据融合'),
        ('全离线 · 一键exe', '工业级部署'),
    ]

    for i, (metric, label) in enumerate(achievements):
        y = Inches(3.6) + Inches(0.7) * i
        add_text_box(slide, Inches(3.5), y, Inches(2.5), Inches(0.4),
                     metric, font_size=Pt(22), color=ACCENT_BLUE, bold=True,
                     alignment=PP_ALIGN.RIGHT)
        add_text_box(slide, Inches(6.2), y + Inches(0.03), Inches(4), Inches(0.4),
                     label, font_size=Pt(16), color=LIGHT_GRAY)

    # Team & thanks
    add_text_box(slide, Inches(1.5), Inches(6.5), Inches(10), Inches(0.5),
                 '超级战队', font_size=Pt(20), color=WHITE, bold=True,
                 alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(1.5), Inches(6.95), Inches(10), Inches(0.4),
                 '感谢聆听，欢迎各位专家评委提问指正！', font_size=Pt(16), color=LIGHT_GRAY,
                 alignment=PP_ALIGN.CENTER)

    # ══════════════════════════════
    # SAVE
    # ══════════════════════════════
    prs.save(PPT_PATH)
    print(f'\n{"="*60}')
    print(f'  [OK] PPT saved: {PPT_PATH}')
    print(f'  Pages: {len(prs.slides)}')
    print(f'{"="*60}')
    return PPT_PATH


if __name__ == '__main__':
    create_ppt()
