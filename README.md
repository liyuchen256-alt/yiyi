# 钢盾智检 — 钢材表面微小缺陷全域智能质检系统

> 2026 RAICOM CAIP AI 视觉应用赛

## 快速启动

双击 `GangDunZhiJian.exe` → 自动进 GUI

```bash
python run_gui.py                      # 备选：命令行启动
python test/check_all.py               # 19/19 自检
python train_v2.py --baseline          # 训练基线
```

## 缺陷类别（5 类）

crazing（龟裂）、inclusion（夹杂）、patches（斑块）、pitted_surface（麻点）、rolled_in_scale（氧化皮）、scratches（划痕）

## 实验结果

| 指标 | NEU-DET | Battery |
|------|:------:|:------:|
| mAP@0.5 | 0.789 | 0.524 |
| 最佳配置 | YOLO11n + smallobj | YOLO11s@1280 |

### 消融实验 (NEU-DET)

| 配置 | mAP@0.5 | Δ |
|------|:------:|:--:|
| baseline YOLO11n | 0.779 | — |
| + MS-HSAM | 0.756 | -0.023 (放弃) |
| + P2 | 0.779 | 0.000 |
| + smallobj | 0.789 | **+0.010** |

### SOTA 对比 (NEU-DET)

| 模型 | mAP@0.5 |
|------|:------:|
| YOLOv8n | 0.789 |
| YOLOv10n | 0.789 |
| YOLO11n (ours) | 0.789 |

## 项目结构

```
├── GangDunZhiJian.exe      ← 双击启动
├── cfg.py                  ← 全局配置
├── train_v2.py             ← 训练入口
├── model/                  ← 自研模块
├── engine/                 ← 推理引擎 + 部署
├── gui/                    ← PyQt5 工业界面
├── dataset/                ← 数据集
├── experiment/             ← 实验分析
├── test/                   ← 系统自检
├── output/                 ← 实验结果
└── runs/                   ← 训练产物
```

## 系统要求

- Python 3.10+ / PyTorch 2.2+ / CUDA 可选
- 全离线运行，不依赖云 API
- ONNX 导出：CPU 推理 ~20ms

## 已知局限

| 局限 | 说明 |
|------|------|

| 跨域迁移 | NEU-DET（钢板）→ 钢材存在领域差异 |
| 气泡类样本少 | 依赖 copy-paste 增强，泛化受限 |
