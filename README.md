# 钢盾智检 — 钢材表面微小缺陷全域智能质检系统

> 2026 RAICOM CAIP AI 视觉应用赛

## 快速启动

```bash
pip install torch torchvision ultralytics opencv-python numpy PyQt5 matplotlib pillow scipy
python run_gui.py                      # 启动 GUI
python test/check_all.py               # 系统自检
python train_v2.py --baseline          # 训练基线
```

## 缺陷类别（6 类）

crazing（龟裂）、inclusion（夹杂）、patches（斑块）、pitted_surface（麻点）、rolled_in_scale（氧化皮）、scratches（划痕）

## 数据集

融合三个公开数据集，统一 6 类标注体系：

| 来源 | 图像数 | 说明 |
|------|:------:|------|
| L251 (Roboflow) | 2760 | 对称钢材缺陷 |
| NEU-DET (东北大学) | 1800 | 热轧带钢标准数据集 |
| GC10-DET (Kaggle) | 2283 | 工业热轧带钢 |
| **合计** | **4385** | **9273 个标注框** |

训练集 3977 / 验证集 287 / 测试集 121

## 模型与实验结果

检测基座：**YOLO26x**，55.6M 参数，输入分辨率 960×960

训练配置：AdamW，lr=0.001→0.0001（余弦退火），warmup 3 轮，batch size=4，混合精度，100 epochs，RTX 5090

### 消融实验

| 配置 | mAP@50 | Δ |
|------|:------:|:--:|
| baseline YOLO26x | 0.746 | — |
| + P2 检测头 | 0.726 | -0.020 |
| + SmallObj 加权损失 | 0.662 | -0.084 |
| P2 + SmallObj | 0.662 | -0.084 |

MS-HSAM 额外探索同样负优化（Δ=-0.023），最终回归 YOLO26x 基线。

### 多架构对比

| 模型 | 参数量 | mAP@50 |
|------|:------:|:------:|
| YOLOv8n | 3.0M | 0.616 |
| YOLO11n | 2.6M | 0.528 |
| YOLO26x baseline | 55.6M | 0.617 |
| **钢盾智检** | 55.6M | **0.746** |

### 推理性能

| 指标 | 数值 |
|------|:------:|
| mAP@50 | 74.6% |
| mAP@50-95 | 46.2% |
| 推理速度 | ~55ms/张 (GPU) |
| 20 张总耗时 | ~1.1s（时限 180s） |
| 模型大小 | 112MB |

## 系统架构

```
图像采集 → 推理引擎 → 可视化
   ↑海康相机    ↑YOLO26x    ↑PyQt5 GUI
   ↑本地文件    ↑全离线      ↑热力图+日志
```

- 海康 MV-CE050 工业相机（2592×1944，USB3.0）
- PyQt5 工业界面（1400×900），双主题切换
- 全离线部署，支持 PyInstaller 打包 exe

## 项目结构

```
├── run_gui.py              ← GUI 启动入口
├── train_v2.py             ← 训练入口
├── evaluate.py             ← 评估脚本
├── cfg.py                  ← 全局配置
├── model/                  ← backbone / fusion / seg
├── engine/                 ← 推理引擎 + 海康 SDK
├── gui/                    ← PyQt5 界面
├── experiment/             ← 消融/鲁棒性/SOTA 实验
├── dataset/                ← 数据集配置
├── utils/                  ← 工具函数
├── test/                   ← 系统自检
├── test_demo/              ← 单图/延迟/相机测试
└── scripts/                ← 辅助脚本
```

## 系统要求

- Python 3.10+ / PyTorch 2.2+
- CUDA 可选（无 GPU 回退 CPU）
- 全离线运行，不依赖云 API

## 已知局限

| 局限 | 说明 |
|------|------|
| 跨域迁移 | NEU-DET → 钢材存在领域差异 |
| 气泡类样本少 | 依赖增强，泛化受限 |
| 大模型 | 55.6M 参数，边缘设备部署需剪枝/量化 |
