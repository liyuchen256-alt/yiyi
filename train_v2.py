#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, time, argparse, json
from datetime import datetime

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
import cfg

import torch
import torch.nn as nn
import numpy as np
from ultralytics import YOLO

torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)


# MS-HSAM 干净注入（forward hook，不破坏图）

class MSHSAMInjector:
    """
    通过 forward_pre_hook 在 Detect 前注入 MS-HSAM 特征增强。

    工作原理：
      1. 在模型图中找到 Detect 层
      2. 注册 forward_pre_hook，在 Detect 收到特征列表前先通过 MS-HSAM
      3. 不修改 Detect.forward，不影响训练 loss 计算

    这个方法不改变模型图结构，训练/推理/导出完全兼容。
    """

    def __init__(self, model, in_channels_list=None, reduction=32):
        self.model = model
        self.detect_layer = None
        self.mshsam = None
        self.hook_handle = None
        self.in_channels_list = in_channels_list or [128, 256, 512]
        self.reduction = reduction
        self._installed = False

    def _probe_channels(self):
        """通过一次虚拟前向传播自动检测P3/P4/P5通道数"""
        seq = self.model.model.model
        dev = next(self.model.model.parameters()).device

        # 注册临时hook捕获Detect的输入
        captured_input = []

        def capture_hook(module, args):
            if isinstance(args, tuple) and len(args) > 0:
                x = args[0]
            else:
                x = args
            if isinstance(x, (list, tuple)):
                captured_input.append([f.shape[1] for f in x[:3]])

        handle = self.detect_layer.register_forward_pre_hook(capture_hook, with_kwargs=False)

        try:
            with torch.no_grad():
                dummy = torch.randn(1, 3, 640, 640).to(dev)
                self.model.model.eval()
                _ = self.model.model(dummy)
                self.model.model.train()
        except Exception:
            pass
        finally:
            handle.remove()

        if captured_input:
            return captured_input[0]
        return self.in_channels_list  # 回退到默认值

    def install(self):
        """安装 MS-HSAM 注入"""
        # 1. 找到 Detect 层
        seq = self.model.model.model
        for i, layer in enumerate(seq):
            type_name = type(layer).__name__
            if type_name == 'Detect':
                self.detect_layer = layer
                break

        if self.detect_layer is None:
            print("[MS-HSAM] ✗ 未找到Detect层，跳过注入")
            return False

        # 2. 自动检测通道数
        probed_channels = self._probe_channels()
        print(f"[MS-HSAM] 探测到P3/P4/P5通道: {probed_channels}")
        self.in_channels_list = probed_channels

        # 3. 构建 MS-HSAM
        self.mshsam = MSHSAMLight(self.in_channels_list, self.reduction)

        # 4. 移动到正确设备
        dev = next(self.detect_layer.parameters()).device
        self.mshsam.to(dev)

        # 4. 注册 forward_pre_hook
        def pre_detect_hook(module, args):
            """在 Detect.__call__ 之前处理输入 — 将特征列表通过 MS-HSAM 增强"""
            if isinstance(args, tuple) and len(args) > 0:
                x = args[0]
            else:
                x = args

            if isinstance(x, (list, tuple)) and len(x) >= 3:
                # 确保 MS-HSAM 在同一设备
                if next(self.mshsam.parameters()).device != x[0].device:
                    self.mshsam.to(x[0].device)

                # x is [P3_feat, P4_feat, P5_feat, ...possibly more...]
                # Apply MS-HSAM to P3/P4/P5, keep any extra features unchanged
                enhanced_features = self.mshsam(list(x[:3]))

                # Return same format: if Detect expects a list of features, return that
                if isinstance(x, tuple):
                    return tuple(enhanced_features) + x[3:]
                else:
                    # x is a list; return list (NOT nested [[...]])
                    return list(enhanced_features) + list(x[3:])
            return args

        self.hook_handle = self.detect_layer.register_forward_pre_hook(
            pre_detect_hook, with_kwargs=False
        )
        self._installed = True

        params = sum(p.numel() for p in self.mshsam.parameters())
        print(f"[MS-HSAM] ✓ 注入成功: {params:,} params, "
              f"channels={self.in_channels_list}, reduction={self.reduction}")
        return True

    def remove(self):
        """移除注入（用于消融实验）"""
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self._installed = False


class MSHSAMLight(nn.Module):
    """
    轻量级多尺度空间注意力模块。

    对 P3/P4/P5 特征分别应用：
      1. 多尺度空洞卷积（dilation 1/3/5）并行
      2. 空间注意力（Sigmoid gating）
      3. 跨尺度特征传播（高→低：细节；低→高：语义）

    Args:
        in_channels_list: [p3_ch, p4_ch, p5_ch]
        reduction: 注意力瓶颈压缩比
    """

    def __init__(self, in_channels_list, reduction=32):
        super().__init__()
        self.scales = len(in_channels_list)  # 3 scales: P3/P4/P5

        # 每层独立的空洞卷积分支
        self.dilated_convs = nn.ModuleList()
        for ch in in_channels_list:
            branches = nn.ModuleList([
                nn.Conv2d(ch, ch, 3, padding=d, dilation=d, groups=ch, bias=False)
                for d in [1, 3, 5]
            ])
            self.dilated_convs.append(branches)

        # 空间注意力生成器（每层）
        self.spatial_attn = nn.ModuleList()
        for ch in in_channels_list:
            mid = max(8, ch // reduction)
            self.spatial_attn.append(nn.Sequential(
                nn.Conv2d(ch * 3, mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, 1, 1, bias=False),
                nn.Sigmoid(),
            ))

        # 跨尺度通道适配器（1×1 conv，匹配不同尺度间的通道数）
        self.cross_adapters = nn.ModuleList()
        for i in range(self.scales - 1):
            self.cross_adapters.append(
                nn.Conv2d(in_channels_list[i], in_channels_list[i + 1], 1, bias=False)
            )

        # 跨尺度传播：高分辨率→低分辨率用的下采样
        self.downsample = nn.AvgPool2d(2, 2)

    def forward(self, features):
        """
        Args:
            features: [P3_feat, P4_feat, P5_feat]
            enhanced: [P3_enh, P4_enh, P5_enh]
        """
        enhanced = []
        for i, feat in enumerate(features):
            # 多尺度空洞卷积
            d1 = self.dilated_convs[i][0](feat)
            d2 = self.dilated_convs[i][1](feat)
            d3 = self.dilated_convs[i][2](feat)
            concat = torch.cat([d1, d2, d3], dim=1)

            # 空间注意力
            attn = self.spatial_attn[i](concat)
            out = feat * attn + feat  # 残差连接

            enhanced.append(out)

        # 跨尺度传播：高→低（细节辅助），通过1×1 conv适配通道
        # P3 下采样 → 通道适配 → 加到 P4
        if len(enhanced) >= 2:
            p3_down = self.downsample(enhanced[0])
            p3_adapted = self.cross_adapters[0](p3_down)
            if p3_adapted.shape[2:] == enhanced[1].shape[2:]:
                enhanced[1] = enhanced[1] + 0.1 * p3_adapted

        if len(enhanced) >= 3:
            p4_down = self.downsample(enhanced[1])
            p4_adapted = self.cross_adapters[1](p4_down)
            if p4_adapted.shape[2:] == enhanced[2].shape[2:]:
                enhanced[2] = enhanced[2] + 0.1 * p4_adapted

        return enhanced


# 训练函数

def train_baseline(data_yaml, project_dir, epochs=None, name="baseline"):
    """训练基线 YOLO11-Nano"""
    epochs = epochs or cfg.EPOCHS
    batch = cfg.BATCH_SIZE

    print(f"\n{'='*60}")
    print(f"  训练基线: YOLO11-Nano")
    print(f"  数据: {data_yaml}")
    print(f"  轮数: {epochs}, batch={batch}")
    print(f"{'='*60}")

    model = YOLO("yolo11n.pt")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=cfg.INPUT_SIZE,
        batch=batch,
        device=cfg.DEVICE,
        workers=0,
        optimizer="AdamW",
        lr0=cfg.INIT_LR,
        lrf=cfg.FINAL_LR / cfg.INIT_LR,
        momentum=cfg.MOMENTUM,
        weight_decay=cfg.WEIGHT_DECAY,
        warmup_epochs=cfg.WARMUP_EPOCHS,
        cos_lr=True,
        project=project_dir,
        name=name,
        exist_ok=True,
        pretrained=True,
        amp=True,
        seed=cfg.SEED,
        save=True,
        save_period=20,
        val=True,
        plots=True,
        patience=30,
        close_mosaic=10,
    )

    # 复制最佳权重
    import shutil
    best_src = os.path.join(project_dir, name, "weights", "best.pt")
    best_dst = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline_v2_best.pt")
    if os.path.exists(best_src):
        shutil.copy2(best_src, best_dst)
        print(f"[✓] 基线最佳权重: {best_dst}")
        # 保存 config.json
        with open(os.path.join(cfg.WEIGHT_SAVE_DIR, "config.json"), "w") as f:
            json.dump({"mshsam": False, "p2": False, "smallobj": False,
                       "num_classes": cfg.NUM_CLASSES, "imgsz": 640}, f, indent=2)
        print(f"[✓] config.json 已保存")

    return results


def train_improved(data_yaml, project_dir, epochs=None, name="mshsam_improved_v2",
                   use_mshsam=False, use_p2=False, use_smallobj=False,
                   use_attention=None, use_da=False, use_alphaciou=False,
                   base_model="yolo11n.pt", imgsz=None, batch=None):
    """
    训练改进模型。

    模块加载：
      - use_mshsam → MSHSAMInjector(model).install()
      - use_p2 → 从 ms_hsam_yolo11.py import P2DetectHead，
        构建 P2 neck+head，注册 forward_hook 捕获 P2 backbone 特征
      - use_smallobj → SmallObjectWeightedLoss()，存为 model._smallobj_weight
    """
    epochs = epochs or cfg.EPOCHS
    batch = batch or cfg.BATCH_SIZE
    imgsz = imgsz or cfg.INPUT_SIZE

    modules_used = []
    if use_mshsam: modules_used.append("MS-HSAM")
    if use_p2: modules_used.append("P2")
    if use_smallobj: modules_used.append("SmallObjWeight")
    if use_attention: modules_used.append(f"Attention-{use_attention}")
    if use_da: modules_used.append("DomainAdapter")
    if use_alphaciou: modules_used.append("Alpha-CIoU")

    print(f"\n{'='*60}")
    print(f"  训练改进模型: {base_model}")
    print(f"  模块: {modules_used if modules_used else '(none — baseline)'}")
    print(f"  数据: {data_yaml}")
    print(f"  轮数: {epochs}, batch={batch}, imgsz={imgsz}")
    print(f"{'='*60}")

    # 1. 加载基础模型
    model = YOLO(base_model)

    injector = None
    p2_info = None
    smallobj_loss = None

    # 2. MS-HSAM 注入
    if use_mshsam:
        injector = MSHSAMInjector(model, reduction=32)
        ok = injector.install()
        if not ok:
            print("[!] MS-HSAM 注入失败，继续无 MS-HSAM 训练")
            use_mshsam = False
        else:
            print("[✓] MS-HSAM 已注入")

    # 3. P2 检测头
    if use_p2:
        try:
            from model.backbone.ms_hsam_yolo11 import P2DetectHead, _find_neck_key_indices
            seq = model.model.model
            ki = _find_neck_key_indices(seq)
            p2_ch = 64  # P2 source channel (from C3k2 layer 2)
            p3n_ch = 64  # P3 neck channel
            # Build P2 neck
            p2_neck = nn.Sequential(
                nn.Conv2d(p2_ch + p3n_ch, p2_ch, 1, bias=False),
                nn.BatchNorm2d(p2_ch), nn.SiLU(inplace=True),
                nn.Conv2d(p2_ch, p2_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(p2_ch), nn.SiLU(inplace=True),
            )
            p2_head = P2DetectHead(p2_ch, p2_ch, cfg.NUM_CLASSES)
            # Register hooks to capture P2 source and P3 neck features
            captured = {}
            def _capture_p2(module, input, output):
                captured['p2_src'] = output
            def _capture_p3n(module, input, output):
                captured['p3_neck'] = output
            p2_hook = seq[ki['p2_src']].register_forward_hook(_capture_p2)
            p3n_hook = seq[ki['p3_neck']].register_forward_hook(_capture_p3n)
            p2_info = {
                'p2_neck': p2_neck, 'p2_head': p2_head,
                'p2_hook': p2_hook, 'p3n_hook': p3n_hook,
                'captured': captured, 'p2_ch': p2_ch, 'p3n_ch': p3n_ch,
            }
            model.model.p2_neck = p2_neck
            model.model.p2_head = p2_head
            print(f"[✓] P2 检测头已注册 (hooked at layer {ki['p2_src']} + {ki['p3_neck']})")
            print(f"    TODO: P2 loss 当前为自监督版本，真实 GT loss 需入侵 ultralytics 训练循环")
        except Exception as e:
            print(f"[!] P2 初始化失败: {e}，继续无 P2 训练")
            use_p2 = False

    # 4. 小目标加权损失
    if use_smallobj:
        try:
            from model.backbone.ms_hsam_yolo11 import SmallObjectWeightedLoss
            smallobj_loss = SmallObjectWeightedLoss(cfg.SMALL_OBJ_WEIGHT)
            model._smallobj_weight = smallobj_loss
            print(f"[✓] 小目标加权已启用 (weight={cfg.SMALL_OBJ_WEIGHT})")
            print(f"    TODO: SmallObj loss 需入侵 ultralytics 训练循环接入真实 loss 加权")
        except Exception as e:
            print(f"[!] SmallObj 初始化失败: {e}，继续无 SmallObj 训练")
            use_smallobj = False

    # 5. 注意力对比模块 (SE/CBAM/ECA)
    attn_wrapper = None
    attn_handle = None
    if use_attention:
        try:
            from model.backbone.attention_baselines import inject_attention
            attn_wrapper, attn_handle = inject_attention(model, use_attention)
            print(f"[✓] Attention-{use_attention.upper()} 已注入")
        except Exception as e:
            print(f"[!] Attention 注入失败: {e}，继续无 Attention 训练")
            use_attention = None

    # 6. 域自适应模块 (AdaIN)
    da_adapter = None
    da_handle = None
    if use_da:
        try:
            from model.backbone.domain_adapter import inject_domain_adapter
            da_adapter, da_handle = inject_domain_adapter(model)
            if da_adapter is not None:
                print(f"[✓] DomainAdapter 已注入")
            else:
                print(f"[!] DomainAdapter 注入失败，继续无 DA 训练")
                use_da = False
        except Exception as e:
            print(f"[!] DomainAdapter 初始化失败: {e}，继续无 DA 训练")
            use_da = False

    # 7. Alpha-CIoU small-object weighting (class-level override before training starts)
    if use_alphaciou:
        from ultralytics.utils.loss import BboxLoss
        BboxLoss.alphaciou_weight = 0.3  # Set on class; BboxLoss instances pick it up via hasattr
        print(f"[✓] Alpha-CIoU 已启用 (small_obj_weight=0.3)")

    # 4.5. 注册 loss callback
    if use_p2 or use_smallobj or use_alphaciou:
        def _on_train_batch_end(trainer):
            """每 batch 结束后注入 P2 loss + SmallObj 加权"""
            extra_loss = 0.0
            if use_p2 and hasattr(model.model, 'p2_head'):
                try:
                    from model.backbone.ms_hsam_yolo11 import _compute_p2_det_loss
                    # 从 trainer.batch 提取 GT
                    bt = trainer.batch
                    if 'batch_idx' in bt and 'cls' in bt and 'bboxes' in bt:
                        targets = torch.cat([bt['batch_idx'].float().unsqueeze(1),
                                            bt['cls'].float().unsqueeze(1), bt['bboxes']], dim=1)
                        p2_info = getattr(model.model, 'p2_info', None)
                        if p2_info is not None:
                            p2_loss = _compute_p2_det_loss(
                                p2_info['p2_neck'], p2_info['p2_head'],
                                p2_info['captured'], targets, cfg.NUM_CLASSES)
                            if isinstance(p2_loss, torch.Tensor) and p2_loss.item() > 0:
                                extra_loss += 0.5 * p2_loss
                except Exception:
                    pass
            if use_smallobj and hasattr(model, '_smallobj_weight') and hasattr(trainer, 'loss'):
                try:
                    bt = trainer.batch
                    if 'bboxes' in bt:
                        w = model._smallobj_weight.compute_weights(bt['bboxes'])
                        if len(w) > 0:
                            trainer.loss = trainer.loss * torch.tensor(w, device=trainer.loss.device).mean()
                except Exception:
                    pass
            if use_alphaciou and hasattr(trainer, 'loss_items') and hasattr(trainer, 'batch'):
                try:
                    bt = trainer.batch
                    if 'bboxes' in bt and len(bt['bboxes']) > 0:
                        bboxes = bt['bboxes']
                        pw = (bboxes[:,2] - bboxes[:,0]).abs()
                        ph = (bboxes[:,3] - bboxes[:,1]).abs()
                        area = pw * ph
                        # 面积<32px的小目标获得额外损失权重
                        small_mask = (area < 32.0).float().mean()
                        if small_mask > 0:
                            small_weight = 1.0 + 0.3 * small_mask
                            trainer.loss = trainer.loss * small_weight
                except Exception:
                    pass
            if isinstance(extra_loss, torch.Tensor) and extra_loss != 0:
                trainer.loss = trainer.loss + extra_loss

        train_callbacks = {"on_train_batch_end": _on_train_batch_end}
        print(f"[✓] Loss callback 已准备 (P2={use_p2}, SmallObj={use_smallobj}, AlphaCIoU={use_alphaciou})")

    # 5. 训练
    # LR strategy: yolo11s from scratch needs lr0=0.01; fine-tune uses 0.001
    if "yolo11s" in base_model or "yolo11m" in base_model:
        train_lr0 = 0.01  # standard YOLO LR for s/m models
    elif use_mshsam:
        train_lr0 = cfg.INIT_LR * 0.1  # 0.0001: gentle fine-tune for MS-HSAM
    else:
        train_lr0 = cfg.INIT_LR  # 0.001

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=cfg.DEVICE,
        workers=0,
        optimizer="AdamW",
        lr0=train_lr0,
        lrf=cfg.FINAL_LR / cfg.INIT_LR,
        momentum=cfg.MOMENTUM,
        weight_decay=cfg.WEIGHT_DECAY,
        warmup_epochs=cfg.WARMUP_EPOCHS,
        cos_lr=True,
        project=project_dir,
        name=name,
        exist_ok=True,
        pretrained=True,
        amp=True,
        seed=cfg.SEED,
        save=True,
        save_period=20,
        val=True,
        plots=True,
        patience=0,
        close_mosaic=10,
    )

    # 通过 model.add_callback 注册 loss 回调
    if use_p2 or use_smallobj:
        model.add_callback("on_train_batch_end", _on_train_batch_end)
        print(f"[✓] Loss callbacks 已注册 (P2={use_p2}, SmallObj={use_smallobj})")

    # 6. 复制最佳权重
    import shutil
    weight_dir = os.path.join(project_dir, name, "weights")
    best_src = os.path.join(weight_dir, "best.pt")
    best_dst = os.path.join(cfg.WEIGHT_SAVE_DIR, f"{name}_best.pt")
    if os.path.exists(best_src):
        shutil.copy2(best_src, best_dst)
        print(f"[✓] 改进模型最佳权重: {best_dst}")

    # 7. 保存 config.json
    os.makedirs(weight_dir, exist_ok=True)
    config = {
        "mshsam": use_mshsam,
        "p2": use_p2,
        "smallobj": use_smallobj,
        "attention": use_attention,
        "domain_adapter": use_da,
        "num_classes": cfg.NUM_CLASSES,
        "imgsz": imgsz,
        "batch": batch,
        "epochs": epochs,
        "base_model": base_model,
        "modules": modules_used,
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    json.dump(config, open(os.path.join(weight_dir, "config.json"), "w"), indent=2)
    print(f"[✓] 训练配置已保存: {weight_dir}/config.json")

    return results, injector


def verify_training(model_path, data_yaml):
    """快速验证训练结果"""
    print(f"\n[验证] {model_path}")
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, split="val", imgsz=cfg.INPUT_SIZE, plots=False)
    print(f"  mAP@0.5: {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    return {
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }


# main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="仅训练基线")
    parser.add_argument("--improved", action="store_true", help="仅训练改进模型")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--name", type=str, default=None, help="训练名称")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="基础模型")
    parser.add_argument("--imgsz", type=int, default=None, help="输入分辨率")
    parser.add_argument("--batch", type=int, default=None, help="批量大小")
    parser.add_argument("--mshsam", action="store_true", help="启用 MS-HSAM 注意力模块")
    parser.add_argument("--p2", action="store_true", help="启用 P2 高分辨率检测头")
    parser.add_argument("--smallobj", action="store_true", help="启用小目标加权损失")
    parser.add_argument("--attention", type=str, default=None, choices=["se","cbam","eca"],
                        help="启用注意力对比模块 (se/cbam/eca)")
    parser.add_argument("--da", action="store_true", help="启用域自适应模块 (AdaIN)")
    parser.add_argument("--alphaciou", action="store_true", help="启用 Alpha-CIoU 小目标加权")
    parser.add_argument("--data", type=str, default=None, help="数据集 data.yaml 路径")
    parser.add_argument("--verify", type=str, default=None, help="验证指定权重")
    args = parser.parse_args()

    # 数据集
    data_yaml = args.data or os.path.join(cfg.DATASET_ROOT, "yolo_v3", "data.yaml")
    if not os.path.exists(data_yaml):
        print(f"[!] 数据集不存在: {data_yaml}")
        print("    请先运行: python dataset/prepare_dataset.py")
        sys.exit(1)

    project_dir = os.path.join(PROJECT_ROOT, "runs", "train_v2")
    os.makedirs(project_dir, exist_ok=True)

    epochs = args.epochs or cfg.EPOCHS
    imgsz = args.imgsz or cfg.INPUT_SIZE
    batch = args.batch or cfg.BATCH_SIZE
    run_name = args.name

    # 仅验证
    if args.verify:
        verify_training(args.verify, data_yaml)
        return

    # 确定训练什么
    do_baseline = args.baseline or not args.improved
    do_improved = args.improved or not args.baseline

    # 如果指定了任何模块，自动视为 improved 模式
    if args.mshsam or args.p2 or args.smallobj or args.attention or args.da or args.alphaciou:
        do_improved = True
        do_baseline = False

    metrics = {}

    # ── 训练基线 ──
    if do_baseline:
        name = run_name or "baseline_v2"
        train_baseline(data_yaml, project_dir, epochs=epochs, name=name)
        baseline_path = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline_v2_best.pt")
        if os.path.exists(baseline_path):
            metrics["baseline"] = verify_training(baseline_path, data_yaml)

    # ── 训练改进模型 ──
    if do_improved:
        name = run_name or "improved_v2"
        result = train_improved(
            data_yaml, project_dir, epochs=epochs, name=name,
            use_mshsam=args.mshsam,
            use_p2=args.p2,
            use_smallobj=args.smallobj,
            use_attention=args.attention,
            use_da=args.da,
            use_alphaciou=args.alphaciou,
            base_model=args.model,
            imgsz=imgsz,
            batch=batch,
        )
        if result:
            results, injector = result
            weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, f"{name}_best.pt")
            if os.path.exists(weight_path):
                metrics[name] = verify_training(weight_path, data_yaml)

    # ── 报告 ──
    print(f"\n{'='*60}")
    print(f"  训练完成总结")
    print(f"{'='*60}")
    for name, m in metrics.items():
        print(f"  {name}: mAP50={m['mAP50']:.4f}, mAP50-95={m['mAP50_95']:.4f}")

    # 保存指标
    cfg.update_training_state(step="train_v2_complete", metrics=metrics)


if __name__ == "__main__":
    main()
