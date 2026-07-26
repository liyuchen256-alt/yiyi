#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import random


if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass  # 旧版Python不支持reconfigure，忽略


SEED = 42
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


_torch = None
_np = None
_IMPORT_ERRORS = []  # 收集所有导入错误

try:
    import numpy as np
    _np = np
    np.random.seed(SEED)
except ImportError as e:
    _IMPORT_ERRORS.append(("numpy", "numpy==1.26.2", str(e)))

try:
    import torch
    _torch = torch
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    # 确定性卷积算子（轻微性能损耗，保证可复现）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    GPU_LOW_MEMORY = False
except ImportError as e:
    _IMPORT_ERRORS.append(("torch", "torch==2.2.0", str(e)))
    DEVICE = "cpu"          # 缺失torch时默认CPU
    GPU_LOW_MEMORY = False




PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


DATASET_ROOT = os.path.join(PROJECT_ROOT, "dataset")
RAW_DATA_PATH = os.path.join(DATASET_ROOT, "raw_data")
SYNTH_DATA_PATH = os.path.join(DATASET_ROOT, "synthetic_data")
ANNOT_PATH = os.path.join(DATASET_ROOT, "coco_annotations")
TRAIN_JSON = os.path.join(ANNOT_PATH, "train.json")
VAL_JSON = os.path.join(ANNOT_PATH, "val.json")
TEST_JSON = os.path.join(ANNOT_PATH, "test.json")


# 基于 Kaggle labels.csv 真实标注: Surface_Crack, Delamination, Pinhole, unclassified
CLASS_NAMES = [
    "crazing",          # 0 — 龟裂
    "inclusion",        # 1 — 夹杂
    "patches",          # 2 — 斑块
    "pitted_surface",   # 3 — 麻点
    "rolled_in_scale",  # 4 — 氧化皮
    "scratches",        # 5 — 划痕
]
NUM_CLASSES = len(CLASS_NAMES)  # =3


TRAIN_RATIO = 0.7   # 训练集占比
VAL_RATIO = 0.2     # 验证集占比
TEST_RATIO = 0.1    # 测试集占比
# 校验比例和为1.0
assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6, \
    f"数据集划分比例之和必须为1.0，当前：{TRAIN_RATIO}+{VAL_RATIO}+{TEST_RATIO}={TRAIN_RATIO+VAL_RATIO+TEST_RATIO}"


BASE_WEIGHT = "yolo11n.pt"          # Ultralytics YOLO11-Nano官方预训练权重
INPUT_SIZE = 960                      # 模型输入分辨率 [H, W]
USE_P2_DETECT_HEAD = True            # 启用160×160浅层P2检测头（适配0.1~2mm微小缺陷）
# DCN可变形卷积插入位置（主干网络层索引，适配不规则缺陷轮廓）
DCN_INSERT_LAYERS = [3, 5, 7]
SMALL_OBJ_WEIGHT = 1.3               # 像素面积<32微小缺陷损失加权系数（强化小目标梯度）


EPOCHS = 120                         # 总训练轮次
BATCH_SIZE = 8                       # 批量大小（CPU设备自动降为1）
INIT_LR = 0.001                      # 初始学习率
FINAL_LR = 0.0001                    # 最终学习率（Cosine退火终点）
FREEZE_EPOCH = 5                     # 前N轮冻结主干，仅训练P2头/MS-HSAM/融合模块
WARMUP_EPOCHS = 3                    # 学习率预热轮次
WEIGHT_DECAY = 5e-4                  # AdamW权重衰减
MOMENTUM = 0.937                     # 优化器动量


# 钢材缺陷分布较均衡
# 使用Focal Loss + 类别权重联合处理
USE_FOCAL_LOSS = True                # 启用Focal Loss (γ=2.0) 替代标准BCE
FOCAL_LOSS_GAMMA = 2.0               # Focal Loss聚焦因子（γ越大，简单样本权重越小）
FOCAL_LOSS_ALPHA = 0.25              # Focal Loss平衡因子
# 每类样本权重 — 基于 steel 6-class 实际分布计算
# Class分布: 6类钢材表面缺陷
CLASS_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]  # 6类均衡，无需特殊加权
USE_CLASS_WEIGHTS = True             # 启用类别加权损失
OVERSAMPLE_RARE_CLASSES = True       # 训练时对稀有类（气泡、掉料）过采样
RARE_CLASS_THRESHOLD = 0.05          # 占比<5%的类视为稀有类


LABEL_SMOOTHING = 0.05               # 标签平滑（防止过拟合，提升泛化）
USE_MIXUP = True                     # MixUp数据增强（图像混合）
MIXUP_ALPHA = 0.5                    # MixUp Beta分布参数
USE_MOSAIC = True                    # Mosaic-4 马赛克增强（YOLO内置，多图拼接）
MOSAIC_PROB = 0.8                    # Mosaic应用概率
GRADIENT_ACCUMULATION = 2            # 梯度累积步数（模拟batch_size×2）
# SWA (Stochastic Weight Averaging) — code in model/train_utils.py but not yet integrated into training loop
USE_EMA = True                       # 指数移动平均权重（推理时使用EMA权重）
EMA_DECAY = 0.9999                   # EMA衰减率


USE_TENSORBOARD = True               # TensorBoard训练曲线可视化
LOG_EVERY_N_EPOCHS = 1               # 每N轮记录一次详细指标
SAVE_CHECKPOINT_EVERY = 10           # 每N轮保存一次检查点


FUSION_DIM = 256                     # 融合后统一特征维度
CNN_FEATURE_DIM = 512                # YOLO11主干卷积特征输出维度
HANDCRAFT_FEATURE_DIM = 59           # 传统手工纹理特征（GLCM 48维 + 梯度 10维 + 纹理熵 1维）


PRUNE_SPARSITY = 0.3                 # 结构化剪枝稀疏度（30%通道裁剪）
QUANT_BIT = 8                        # PTQ量化位宽（8bit定点整数）
MAX_ALLOW_INFER_MS = 1500            # 单图推理超时阈值（毫秒），YOLO26x@1280需500~800ms
ALARM_WARMUP_COUNT = 20              # 前N次推理跳过超时告警（GPU冷启动需要几次）
WEIGHT_SAVE_DIR = os.path.join(PROJECT_ROOT, "model", "weight")
ORIGIN_WEIGHT_NAME = "steel_defect.pt"
QUANT_WEIGHT_NAME = "best_yolo11_quant8.onnx"   # INT8量化ONNX (CPU推理 27ms)

# SD virtual sample generation script removed — config kept for reference only


AUG_BRIGHTNESS_DELTA = 35.0          # 亮度偏移±35（模拟产线光照变化）
AUG_GAUSSIAN_BLUR_KERNEL = (5, 5)    # 高斯模糊核（模拟运动拖影）
AUG_GAUSSIAN_NOISE_STD = 8.0         # 工业相机噪声标准差
AUG_FLIP_PROB = 0.5                  # 随机水平翻转概率
AUG_SCALE_RANGE = (0.5, 1.5)         # 随机缩放范围


NMS_IOU_THRESH = 0.45                # NMS IoU阈值
NMS_CONF_THRESH = 0.02               # 置信度过滤阈值（最低）
MAX_DET_PER_IMAGE = 300              # 单图最大检出缺陷数


CAMERA_PIXEL_TO_MM = 0.012           # 默认每像素对应毫米数（需现场标定后覆盖）
CAMERA_FPS = 6                       # 工业相机帧率限制
CAMERA_FRAME_WIDTH = 1920            # 相机采集分辨率宽
CAMERA_FRAME_HEIGHT = 1080           # 相机采集分辨率高


HEATMAP_SAVE_PATH = os.path.join(PROJECT_ROOT, "output", "heatmap")
LOG_SAVE_PATH = os.path.join(PROJECT_ROOT, "log")
DEMO_DATA_PATH = os.path.join(PROJECT_ROOT, "demo_data")   # 演示兜底图片目录
DEMO_MODE = False  # 演示模式: 无权重时自动切换预制图片推理


LOG_LEVEL = "INFO"                   # 日志级别：DEBUG/INFO/WARNING/ERROR
LOG_MAX_DAYS = 30                    # 日志文件保留天数
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s:%(funcName)s:%(lineno)d - %(message)s"


def _auto_create_dirs():
    """自动创建cfg中定义的所有输出目录，程序启动时调用"""
    dirs_to_create = [
        DATASET_ROOT,
        RAW_DATA_PATH,
        SYNTH_DATA_PATH,
        ANNOT_PATH,
        WEIGHT_SAVE_DIR,
        HEATMAP_SAVE_PATH,
        LOG_SAVE_PATH,
        os.path.join(PROJECT_ROOT, "model", "backbone"),
        os.path.join(PROJECT_ROOT, "model", "fusion"),
        os.path.join(PROJECT_ROOT, "gui", "ui"),
        os.path.join(PROJECT_ROOT, "gui", "widget"),
        os.path.join(PROJECT_ROOT, "utils"),
        os.path.join(PROJECT_ROOT, "experiment"),
        os.path.join(PROJECT_ROOT, "test_demo"),
    ]
    for d in dirs_to_create:
        os.makedirs(d, exist_ok=True)


def _check_dependencies():
    """
    环境依赖自检：校验核心库是否已安装，缺失则打印一键pip安装命令。
    同时合并模块顶层导入阶段的错误，给出完整缺失列表。
    返回 (all_ok: bool, missing_list: list)
    """
    # 先收集顶层导入已发现的缺失包（避免重复检测）
    already_known_missing = set(name for name, _, _ in _IMPORT_ERRORS)
    missing_pip_names = [pip for name, pip, _ in _IMPORT_ERRORS]

    required_packages = {
        # torch 和 numpy 已在顶层检测过，此处仅检测其余库
        "torchvision": "torchvision==0.17.0",
        "ultralytics": "ultralytics==8.2.40",
        "cv2": "opencv-python==4.8.1.78",
        "PIL": "pillow==10.1.0",
        "skimage": "scikit-image==0.22.0",
        "scipy": "scipy==1.11.4",
        "PyQt5": "PyQt5==5.15.10",
        "matplotlib": "matplotlib==3.8.2",
        "seaborn": "seaborn==0.13.0",
        "pycocotools": "pycocotools==2.0.7",
        "pandas": "pandas==2.1.4",
        "openpyxl": "openpyxl==3.1.2",
        "tqdm": "tqdm==4.66.2",
        "diffusers": "diffusers==0.24.0",
        "transformers": "transformers==4.36.0",
        "accelerate": "accelerate==0.25.0",
        "peft": "peft==0.7.1",
    }
    non_critical = {"diffusers", "transformers", "accelerate", "peft", "skimage", "seaborn", "pycocotools"}
    for import_name, pip_name in required_packages.items():
        if import_name in already_known_missing:
            continue
        try:
            __import__(import_name)
        except ImportError:
            if import_name in non_critical:
                continue  # 非核心包，缺失不影响主流程
            missing_pip_names.append(pip_name)

    if missing_pip_names:
        cmd = "pip install " + " ".join(missing_pip_names)
        print(f"[cfg] [!] 缺失 {len(missing_pip_names)} 个核心依赖，请运行：\n    {cmd}")
        return False, missing_pip_names
    print("[cfg] ✓ 核心依赖已就绪")
    return True, []


# 模块导入时自动执行初始化
_auto_create_dirs()


if __name__ == "__main__":
    print("=" * 60)
    print("  钢盾智检 — 全局配置摘要")
    print("=" * 60)
    print(f"  项目根目录 : {PROJECT_ROOT}")
    print(f"  推理设备   : {DEVICE}")
    print(f"  随机种子   : {SEED}")
    print(f"  缺陷类别数 : {NUM_CLASSES}")
    print(f"  类别列表   : {CLASS_NAMES}")
    print(f"  数据集划分 : {TRAIN_RATIO}:{VAL_RATIO}:{TEST_RATIO}")
    print(f"  输入分辨率 : {INPUT_SIZE}×{INPUT_SIZE}")
    print(f"  P2检测头   : {'启用' if USE_P2_DETECT_HEAD else '关闭'}")
    print(f"  剪枝稀疏度 : {PRUNE_SPARSITY}")
    print(f"  量化位宽   : {QUANT_BIT}bit")
    print(f"  推理超时   : {MAX_ALLOW_INFER_MS}ms")
    print(f"  权重模型   : {ORIGIN_WEIGHT_NAME}")
    print("=" * 60)
    _check_dependencies()


def update_training_state(step=None, metrics=None, error=None):
    """训练脚本调用此函数自动更新 .training_state.json（不再手写）。"""
    import json as _json, datetime as _dt
    state_path = os.path.join(PROJECT_ROOT, ".training_state.json")
    state = {}
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state = _json.load(f)
        except Exception:
            pass
    if step:
        state["current_step"] = step
        state.setdefault("completed", [])
        if step not in state["completed"]:
            state["completed"].append(step)
    if metrics:
        state.setdefault("metrics", {})
        state["metrics"].update(metrics)
    if error:
        state.setdefault("errors", [])
        state["errors"].append({"time": _dt.datetime.now().isoformat(), "msg": error})
    state["updated_at"] = _dt.datetime.now().isoformat()
    with open(state_path, "w", encoding="utf-8") as f:
        _json.dump(state, f, indent=2, ensure_ascii=False)

# NEU-DET (steel surface) → our steel class mapping (6-class)
NEU_DET_TO_OUR_CLASS = {
    "crazing":          "crazing",
    "inclusion":        "inclusion",
    "patches":          "patches",
    "pitted_surface":   "pitted_surface",
    "rolled-in_scale":  "rolled_in_scale",
    "scratches":        "scratches",
}
