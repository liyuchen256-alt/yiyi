#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
from datetime import datetime

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_MISSING_DEPS = []
try:
    import torch
    import torch.nn as nn
except ImportError:
    _MISSING_DEPS.append("torch==2.2.0")
try:
    import numpy as np
except ImportError:
    _MISSING_DEPS.append("numpy==1.26.2")
try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False
    _MISSING_DEPS.append("opencv-python==4.8.1.78")

if _MISSING_DEPS:
    print(f"[inference_engine] Missing deps: {', '.join(_MISSING_DEPS)}")
    print(f"    Install: pip install {' '.join(_MISSING_DEPS)}")
    # Don't exit — let the caller handle missing deps gracefully

from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg

# 自定义模块导入
try:
    from engine.post_process import PostProcessor
except ImportError:
    PostProcessor = None

try:
    from model.fusion.multi_modal_fusion import (
        MultiModalFusion, HandcraftFeatureExtractor,
        extract_handcraft_from_roi,
    )
    _FUSION_AVAILABLE = True
except ImportError:
    _FUSION_AVAILABLE = False
    MultiModalFusion = None
    HandcraftFeatureExtractor = None


class _EngineLogger:
    def __init__(self):
        os.makedirs(cfg.LOG_SAVE_PATH, exist_ok=True)
        self.alarm_count = 0

    def info(self, msg: str):
        print(f"[钢盾智检] {msg}")

    def alarm(self, msg: str):
        self.alarm_count += 1
        print(f"[钢盾智检][告警 #{self.alarm_count}] {msg}")
        # 记录告警日志
        try:
            log_file = os.path.join(cfg.LOG_SAVE_PATH, "inference_alarm.log")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.now().isoformat()}] {msg}\n")
        except Exception:
            pass


#  缺陷推理引擎

class DefectInferEngine:
    """
    钢材表面缺陷统一推理引擎。

    
    图像预处理 → YOLO11推理 → NMS后处理 → 多模态融合验证 → 尺寸换算
    """

    def __init__(self, weight_path: str = None,
                 device: str = None,
                 input_size: int = None,
                 conf_thresh: float = None,
                 iou_thresh: float = None,
                 enable_fusion: bool = False,  # GLCM feature extraction is slow, disable by default
                 enable_tta: bool = True,
                 enable_anomaly: bool = False,
                 enable_severity: bool = False,
                 enable_mshsam: bool = False):  # MS-HSAM attention module (abandoned, Δ=-0.023)
        """
        """
        self.input_size = input_size or cfg.INPUT_SIZE
        self.conf_thresh = conf_thresh or cfg.NMS_CONF_THRESH
        self.iou_thresh = iou_thresh or cfg.NMS_IOU_THRESH
        self.enable_fusion = enable_fusion and _FUSION_AVAILABLE
        self.enable_tta = enable_tta
        self.enable_anomaly = enable_anomaly
        self.enable_severity = enable_severity
        self.enable_mshsam = enable_mshsam

        # 设备
        self.device = torch.device(device or cfg.DEVICE)
        # Clear GPU cache from previous training sessions
        if self.device.type == 'cuda':
            import gc; gc.collect()
            torch.cuda.empty_cache()
        self._logger = _EngineLogger()
        self._logger.info(f"推理设备: {self.device}")

        # 权重路径 — 默认用 PyTorch 浮点模型 (ONNX 不能直接被 YOLO 加载)
        if weight_path is None:
            weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME)
        self.weight_path = weight_path

        # 模型
        self.model = None
        self.fusion_net = None
        self.handcraft_extractor = None

        # 后处理器
        self.post_processor = PostProcessor() if PostProcessor else None

        # 新增模块
        self.anomaly_detector = None
        self.severity_grader = None
        self.temporal_tracker = None

        # 加载模型
        self._load_model()

        # 初始化新增模块
        if self.enable_anomaly:
            self._init_anomaly_detector()
        if self.enable_severity:
            self._init_severity_grader()

        # 推理统计
        self.infer_count = 0
        self.total_infer_time = 0.0

        # GPU 预热标记 — 首次推理时自动预热
        self._warmed_up = False

    def _load_model(self):
        """加载模型 + 演示模式兜底 + GPU OOM回退"""
        self._logger.info(f"加载模型: {os.path.basename(self.weight_path)} (YOLO26x)")

        if not os.path.exists(self.weight_path):
            fallback = os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME)
            if os.path.exists(fallback):
                self._logger.info(f"  Quantized weight not found, using: {fallback}")
                self.weight_path = fallback
            else:
                self._logger.info(f"[!] No weight file found, entering demo mode")
                cfg.DEMO_MODE = True
                try:
                    from ultralytics import YOLO
                    self.model = YOLO("yolo11n.pt")
                    self._logger.info("  Loaded default YOLO11-Nano (demo mode)")
                except Exception:
                    self._logger.info("  Cannot load any model")
                    self.model = None
                return

        try:
            import os as _os
            _os.environ['ULTRALYTICS_AUTOINSTALL'] = '0'
            from ultralytics import YOLO
            import logging
            logging.getLogger('ultralytics').setLevel(logging.ERROR)
            self.model = YOLO(self.weight_path, verbose=False)
            self.model.to(self.device)
            params_m = sum(p.numel() for p in self.model.model.parameters()) / 1e6
            self._logger.info(f"  模型就绪: YOLO26x | {params_m:.0f}M参数 | GPU加速")
        except torch.cuda.OutOfMemoryError:
            self._logger.info("[!] GPU显存不足, 回退CPU"); self.device = torch.device("cpu")
            cfg.DEVICE = "cpu"
            # Retry on CPU
            try:
                from ultralytics import YOLO
                self.model = YOLO(self.weight_path)
                self.model.to(self.device)
            except Exception:
                self.model = None
        except Exception as e:
            self._logger.info(f"[!] 加载失败: {e}, 进入演示模式"); cfg.DEMO_MODE = True; self.model = None

        # 读取 config.json（训练时自动保存的模块配置）
        import json as _json
        config_path = os.path.join(os.path.dirname(self.weight_path), "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.model_config = _json.load(f)
            self._logger.info(f"  已加载 config.json: mshsam={self.model_config.get('mshsam')}, p2={self.model_config.get('p2')}, smallobj={self.model_config.get('smallobj')}")
        else:
            self.model_config = {}

        # MS-HSAM 注入：通过 forward_pre_hook 在 Detect 前增强特征
        self._mshsam_injector = None
        use_mshsam = self.enable_mshsam or self.model_config.get("mshsam", False)
        if use_mshsam and self.model is not None:
            try:
                from train_v2 import MSHSAMInjector
                self._mshsam_injector = MSHSAMInjector(self.model)
                if self._mshsam_injector.install():
                    self._logger.info(f"  MS-HSAM: 已注入")
                else:
                    self._logger.info(f"  MS-HSAM: 注入失败，使用原始模型")
                    self._mshsam_injector = None
            except ImportError:
                self._logger.info(f"  MS-HSAM: train_v2.py 不可用")
            except Exception as e:
                self._logger.info(f"  MS-HSAM: {e}")

        # 加载多模态融合网络
        if self.enable_fusion:
            try:
                self.fusion_net = MultiModalFusion().to(self.device)
                self.fusion_net.eval()
                self.handcraft_extractor = HandcraftFeatureExtractor()
                self._logger.info(f"  多模态融合: 已启用 ({self.fusion_net.param_count_m:.3f}M)")
            except Exception as e:
                self._logger.info(f"  多模态融合: 加载失败({e})，已禁用")
                self.enable_fusion = False

    def _init_anomaly_detector(self):
        """初始化异常检测器（新增）"""
        try:
            from engine.anomaly_detector import AnomalyDetector
            self.anomaly_detector = AnomalyDetector(target_dim=64)
            self._logger.info("  异常检测: 已加载（需fit后可启用）")
        except ImportError as e:
            self._logger.info(f"  异常检测: 不可用({e})")
            self.enable_anomaly = False

    def _init_severity_grader(self):
        """初始化严重度分级器（新增）"""
        try:
            from engine.severity_grader import SeverityGrader
            self.severity_grader = SeverityGrader()
            self._logger.info("  严重度分级: 已启用")
        except ImportError as e:
            self._logger.info(f"  严重度分级: 不可用({e})")
            self.enable_severity = False

    # ---

    def infer_with_tta(self, image: np.ndarray, image_id: str = None,
                       tta_scales: list = None, tta_flips: bool = True) -> dict:
        """
        测试时增强(TTA)推理 — 多尺度+翻转集成，提升检测精度0.5-2% mAP。

        原理：
          对输入图像进行多种变换（缩放、翻转），分别推理，
          然后用WBF(Weighted Boxes Fusion)合并结果。

        返回：
            同 infer() 的固定字典结构
        """
        if tta_scales is None:
            tta_scales = [1.0, 1.5, 0.67]

        all_defects = []

        for scale in tta_scales:
            # 缩放推理
            if scale != 1.0:
                h, w = image.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                img_scaled = np.array(
                    Image.fromarray(image).resize((new_w, new_h), Image.BILINEAR)
                )
            else:
                img_scaled = image

            # 原始方向
            result = self.infer(img_scaled, f"{image_id}_s{scale}")
            all_defects.extend(result["defect_info"])

            # 水平翻转
            if tta_flips:
                img_flipped = np.fliplr(img_scaled)
                result_flip = self.infer(img_flipped, f"{image_id}_s{scale}_flip")
                # 翻转回原坐标
                img_w = img_scaled.shape[1]
                for d in result_flip["defect_info"]:
                    x1, y1, x2, y2 = d["bbox"]
                    d["bbox"] = [img_w - x2, y1, img_w - x1, y2]
                all_defects.extend(result_flip["defect_info"])

        # WBF合并：对重叠检测框进行加权融合
        merged_defects = self._weighted_boxes_fusion(all_defects)

        # 重新计算尺寸和特征
        infer_start = time.time()
        img_h, img_w = image.shape[:2]
        for d in merged_defects:
            w_px = d["bbox"][2] - d["bbox"][0]
            h_px = d["bbox"][3] - d["bbox"][1]
            d["width_mm"] = round(w_px * cfg.CAMERA_PIXEL_TO_MM, 4)
            d["height_mm"] = round(h_px * cfg.CAMERA_PIXEL_TO_MM, 4)
            d["area_px"] = w_px * h_px

        feature_vector = self._extract_global_features(
            np.array(Image.fromarray(image).resize(
                (self.input_size, self.input_size), Image.BILINEAR))
        )

        infer_time_ms = (time.time() - infer_start) * 1000

        return {
            "defect_info": merged_defects,
            "pixel_size": [img_w, img_h],
            "feature_vector": feature_vector,
            "infer_time_ms": round(infer_time_ms, 2),
            "image_id": image_id or f"img_tta_{self.infer_count:04d}",
        }

    def _weighted_boxes_fusion(self, all_defects: list,
                                iou_thr: float = 0.55,
                                conf_thr: float = 0.1) -> list:
        """
        Weighted Boxes Fusion (WBF) — 合并多次推理的检测结果。

        返回：
            融合后的检测结果
        """
        if len(all_defects) == 0:
            return []

        # 按置信度降序排列
        all_defects = sorted(all_defects, key=lambda x: x["conf"], reverse=True)
        all_defects = [d for d in all_defects if d["conf"] >= conf_thr]

        if len(all_defects) == 0:
            return []

        fused = []
        used = set()

        for i, d1 in enumerate(all_defects):
            if i in used:
                continue

            # 收集与d1重叠的所有框
            cluster = [d1]
            used.add(i)

            for j, d2 in enumerate(all_defects):
                if j in used or d1["cls_name"] != d2["cls_name"]:
                    continue
                iou = self._box_iou(d1["bbox"], d2["bbox"])
                if iou >= iou_thr:
                    cluster.append(d2)
                    used.add(j)

            # 加权融合聚类中的框
            fused_box = self._fuse_box_cluster(cluster)
            fused.append(fused_box)

        return fused

    def _box_iou(self, box1: list, box2: list) -> float:
        """计算两个bbox的IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (area1 + area2 - inter + 1e-6)

    def _fuse_box_cluster(self, cluster: list) -> dict:
        """加权融合一个聚类中的所有框"""
        total_conf = sum(d["conf"] for d in cluster)
        if total_conf == 0:
            return cluster[0]

        # 加权平均坐标
        weighted_box = [0, 0, 0, 0]
        for d in cluster:
            w = d["conf"] / total_conf
            for k in range(4):
                weighted_box[k] += d["bbox"][k] * w

        # 加权平均置信度
        avg_conf = sum(d["conf"] * d["conf"] for d in cluster) / total_conf

        return {
            "cls_name": cluster[0]["cls_name"],
            "cls_id": cluster[0].get("cls_id", 0),
            "conf": round(avg_conf, 4),
            "bbox": [round(v, 1) for v in weighted_box],
        }

    # ---

    def infer(self, image: np.ndarray, image_id: str = None) -> dict:
        """
        单张图像缺陷检测推理。

        返回：
            固定字典结构（见文件头部文档）
        """
        infer_start = time.time()
        img_h, img_w = image.shape[:2]

        # 1. 图像预处理：resize到INPUT_SIZE
        image_resized, scale_x, scale_y = self._preprocess(image)

        # 2. YOLO11推理
        raw_results = self._run_yolo_inference(image_resized)

        # 3. 后处理：NMS + 置信度过滤 + 坐标缩放
        defects = self._postprocess(raw_results, scale_x, scale_y, img_w, img_h)

        # 4. 多模态融合验证（修正低反光误检）
        if self.enable_fusion and len(defects) > 0:
            defects = self._fusion_verify(defects, image)

        # 5. 像素→毫米尺寸换算
        for d in defects:
            w_px = d["bbox"][2] - d["bbox"][0]
            h_px = d["bbox"][3] - d["bbox"][1]
            d["width_mm"] = round(w_px * cfg.CAMERA_PIXEL_TO_MM, 4)
            d["height_mm"] = round(h_px * cfg.CAMERA_PIXEL_TO_MM, 4)
            d["area_px"] = w_px * h_px
            d["bbox_mm"] = [
                round(d["bbox"][0] * cfg.CAMERA_PIXEL_TO_MM, 4),
                round(d["bbox"][1] * cfg.CAMERA_PIXEL_TO_MM, 4),
                round(d["bbox"][2] * cfg.CAMERA_PIXEL_TO_MM, 4),
                round(d["bbox"][3] * cfg.CAMERA_PIXEL_TO_MM, 4),
            ]

        # 6. 提取全局多模态特征向量
        feature_vector = self._extract_global_features(image_resized)

        # 7. 推理计时
        infer_time_ms = (time.time() - infer_start) * 1000
        self.infer_count += 1
        self.total_infer_time += infer_time_ms

        # 超时告警（跳过预热阶段）
        if infer_time_ms > cfg.MAX_ALLOW_INFER_MS and self.infer_count > cfg.ALARM_WARMUP_COUNT:
            self._logger.alarm(
                f"推理超时: {infer_time_ms:.1f}ms > {cfg.MAX_ALLOW_INFER_MS}ms "
                f"(设备:{self.device}, 缺陷数:{len(defects)})"
            )

        return {
            "defect_info": defects,
            "pixel_size": [img_w, img_h],
            "feature_vector": feature_vector,
            "infer_time_ms": round(infer_time_ms, 2),
            "image_id": image_id or f"img_{self.infer_count:04d}",
        }

    def infer_batch(self, images: list, image_ids: list = None) -> list:
        """
        批量推理（遍历调用infer，自动控制内存）。

        返回：
            结果字典列表
        """
        results = []
        for i, img in enumerate(images):
            img_id = image_ids[i] if image_ids else None
            try:
                result = self.infer(img, img_id)
                results.append(result)
            except Exception as e:
                self._logger.info(f"[!] 图像#{i}推理异常: {e}")
                results.append({
                    "defect_info": [],
                    "pixel_size": [0, 0],
                    "feature_vector": np.zeros(cfg.HANDCRAFT_FEATURE_DIM, dtype=np.float32),
                    "infer_time_ms": 0,
                    "image_id": img_id or f"error_{i}",
                    "error": str(e),
                })

            # 内存溢出保护：每50张清理一次
            if i > 0 and i % 50 == 0:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        return results

    # ---

    def _preprocess(self, image: np.ndarray) -> tuple:
        """图像预处理：resize + 归一化"""
        pil_img = Image.fromarray(image)
        orig_w, orig_h = pil_img.size
        pil_img = pil_img.resize((self.input_size, self.input_size), Image.BILINEAR)
        img_resized = np.array(pil_img)
        scale_x = self.input_size / orig_w
        scale_y = self.input_size / orig_h
        return img_resized, scale_x, scale_y

    def _run_yolo_inference(self, image_np: np.ndarray) -> list:
        """执行YOLO推理"""
        if self.model is None:
            return []

        with torch.no_grad():
            try:
                results = self.model(image_np, conf=self.conf_thresh,
                                     iou=self.iou_thresh, verbose=False)
            except Exception as e:
                self._logger.info(f"YOLO推理异常: {e}")
                return []

        # 解析ultralytics结果
        detections = []
        if results and len(results) > 0:
            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0:
                boxes = r.boxes.xyxy.cpu().numpy()      # [N, 4]
                confs = r.boxes.conf.cpu().numpy()       # [N]
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)  # [N]

                for i in range(len(boxes)):
                    detections.append({
                        "bbox": boxes[i].tolist(),
                        "conf": float(confs[i]),
                        "cls_id": int(cls_ids[i]),
                    })

        return detections

    def _postprocess(self, raw_results: list, scale_x: float, scale_y: float,
                     orig_w: int, orig_h: int) -> list:
        """后处理：坐标缩放 + NMS + 类别名称映射"""
        defects = []

        for det in raw_results:
            # 缩放回原图坐标
            x1, y1, x2, y2 = det["bbox"]
            x1 = x1 / scale_x
            y1 = y1 / scale_y
            x2 = x2 / scale_x
            y2 = y2 / scale_y

            # 边界裁剪
            x1 = max(0, min(x1, orig_w))
            y1 = max(0, min(y1, orig_h))
            x2 = max(0, min(x2, orig_w))
            y2 = max(0, min(y2, orig_h))

            if x2 <= x1 or y2 <= y1:
                continue

            cls_id = det["cls_id"]
            cls_name = cfg.CLASS_NAMES[cls_id] if 0 <= cls_id < len(cfg.CLASS_NAMES) else "unknown"

            defects.append({
                "cls_name": cls_name,
                "cls_id": cls_id,
                "conf": det["conf"],
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            })

        return defects

    def _fusion_verify(self, defects: list, image_np: np.ndarray) -> list:
        """多模态融合验证：修正低置信度检测（使用真实CNN特征）"""
        if self.fusion_net is None or len(defects) == 0:
            return defects

        try:
            # 提取每个检测框的手工特征
            bboxes_xyxy = np.array([d["bbox"] for d in defects])
            hand_features = extract_handcraft_from_roi(image_np, bboxes_xyxy)

            # 提取CNN特征：从YOLO模型中间层获取ROI特征
            cnn_features = self._extract_cnn_features_for_boxes(image_np, bboxes_xyxy)
            if cnn_features.shape[0] == 0:
                cnn_features = torch.zeros(len(defects), cfg.CNN_FEATURE_DIM,
                                           device=self.device)

            # 融合推理
            hand_tensor = torch.from_numpy(hand_features).float().to(self.device)
            fusion_out = self.fusion_net.infer_with_confidence(
                cnn_features, hand_tensor,
                yolo_conf=torch.tensor([d["conf"] for d in defects],
                                       device=self.device),
            )

            # 更新置信度（融合修正）
            refined_confs = fusion_out["refined_conf"].detach().cpu().numpy()
            for i, d in enumerate(defects):
                d["conf_raw"] = d["conf"]
                d["conf"] = round(float(refined_confs[i]), 4)
                d["conf_delta"] = round(float(refined_confs[i]) - d["conf_raw"], 4)

        except Exception as e:
            self._logger.info(f"融合验证跳过: {e}")

        return defects

    def _extract_cnn_features_for_boxes(self, image_np: np.ndarray,
                                         bboxes_xyxy: np.ndarray) -> torch.Tensor:
        """
        从YOLO模型的中间层提取每个ROI的CNN特征。
        使用全局平均池化 + 特征图空间对齐的方式。
        """
        if self.model is None or len(bboxes_xyxy) == 0:
            return torch.zeros(0, cfg.CNN_FEATURE_DIM, device=self.device)

        try:
            import torch.nn.functional as F

            # 预处理图像
            from PIL import Image
            pil_img = Image.fromarray(image_np)
            pil_img = pil_img.resize((self.input_size, self.input_size), Image.BILINEAR)
            img_np_resized = np.array(pil_img).astype(np.float32) / 255.0

            # ImageNet归一化
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_norm = (img_np_resized - mean) / std
            img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(self.device)

            # 获取YOLO模型最后一层卷积特征
            # 通过hook提取中间层特征
            features = {}
            def hook_fn(name):
                def hook(module, input, output):
                    features[name] = output
                return hook

            # 在YOLO模型的最后一个C2PSA或检测层之前注册hook
            model_inner = self.model.model
            hook_handles = []
            target_layers = []

            # 尝试找到合适的中间层（颈部输出前）
            for name, module in model_inner.named_modules():
                if hasattr(module, 'cv2') and hasattr(module, 'cv3'):
                    target_layers.append(name)
                if len(target_layers) >= 3:
                    break

            if len(target_layers) == 0:
                # 回退：使用整个模型对图像提取特征
                with torch.no_grad():
                    # 直接获取模型最后几层的输出
                    try:
                        # 使用model的forward并捕获中间输出
                        out = model_inner(img_tensor)
                        if isinstance(out, (list, tuple)):
                            # 取最大分辨率的特征图
                            feat_map = out[0] if len(out) > 0 else out
                        else:
                            feat_map = out
                    except Exception:
                        return torch.zeros(len(bboxes_xyxy), cfg.CNN_FEATURE_DIM,
                                          device=self.device)
            else:
                # 注册hook并执行前向
                last_target = target_layers[-1]
                for name in target_layers:
                    module = dict(model_inner.named_modules())[name]
                    handle = module.register_forward_hook(hook_fn(name))
                    hook_handles.append(handle)

                with torch.no_grad():
                    _ = model_inner(img_tensor)

                # 清理hooks
                for h in hook_handles:
                    h.remove()

                if last_target not in features:
                    return torch.zeros(len(bboxes_xyxy), cfg.CNN_FEATURE_DIM,
                                      device=self.device)
                feat_map = features[last_target]

            # 对每个bbox执行ROI特征提取
            cnn_features_list = []
            scale = self.input_size / max(image_np.shape[0], image_np.shape[1])

            for bbox in bboxes_xyxy:
                x1, y1, x2, y2 = bbox
                # 缩放到模型输入尺寸
                x1_s = x1 * scale
                y1_s = y1 * scale
                x2_s = x2 * scale
                y2_s = y2 * scale

                # 计算在特征图上的位置
                if isinstance(feat_map, torch.Tensor) and feat_map.dim() == 4:
                    _, _, fh, fw = feat_map.shape
                    fx1 = max(0, min(fw - 1, int(x1_s * fw / self.input_size)))
                    fy1 = max(0, min(fh - 1, int(y1_s * fh / self.input_size)))
                    fx2 = max(fx1 + 1, min(fw, int(x2_s * fw / self.input_size)))
                    fy2 = max(fy1 + 1, min(fh, int(y2_s * fh / self.input_size)))

                    # ROI特征：对该区域做自适应平均池化
                    roi_feat = feat_map[:, :, fy1:fy2, fx1:fx2]
                    if roi_feat.shape[2] > 0 and roi_feat.shape[3] > 0:
                        roi_pooled = F.adaptive_avg_pool2d(roi_feat, (1, 1))
                        cnn_features_list.append(roi_pooled.squeeze(-1).squeeze(-1))
                    else:
                        # 全局池化回退
                        cnn_features_list.append(feat_map.mean(dim=[2, 3]))
                else:
                    # 无法获取有效特征图时的回退
                    cnn_features_list.append(
                        torch.zeros(1, cfg.CNN_FEATURE_DIM, device=self.device))

            if cnn_features_list:
                result = torch.cat(cnn_features_list, dim=0)
                # 确保维度匹配CNN_FEATURE_DIM
                if result.shape[1] != cfg.CNN_FEATURE_DIM:
                    if result.shape[1] > cfg.CNN_FEATURE_DIM:
                        result = result[:, :cfg.CNN_FEATURE_DIM]
                    else:
                        pad = torch.zeros(result.shape[0],
                                         cfg.CNN_FEATURE_DIM - result.shape[1],
                                         device=self.device)
                        result = torch.cat([result, pad], dim=1)
                return result
            else:
                return torch.zeros(0, cfg.CNN_FEATURE_DIM, device=self.device)

        except Exception:
            return torch.zeros(len(bboxes_xyxy), cfg.CNN_FEATURE_DIM, device=self.device)

    def _extract_global_features(self, image_np: np.ndarray) -> np.ndarray:
        """提取全局多模态特征向量"""
        try:
            if self.handcraft_extractor:
                gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY) if _HAS_CV2 else \
                    np.array(Image.fromarray(image_np).convert("L"))
                return self.handcraft_extractor.extract(gray)
        except Exception:
            pass
        return np.zeros(cfg.HANDCRAFT_FEATURE_DIM, dtype=np.float32)

    def get_stats(self) -> dict:
        """获取推理统计信息"""
        avg_time = self.total_infer_time / max(self.infer_count, 1)
        return {
            "total_inferences": self.infer_count,
            "total_time_ms": round(self.total_infer_time, 1),
            "avg_time_ms": round(avg_time, 1),
            "fps": round(1000.0 / max(avg_time, 1e-3), 1),
            "device": str(self.device),
            "weight": self.weight_path,
            "fusion_enabled": self.enable_fusion,
            "alarms": self._logger.alarm_count,
        }


#  独立运行测试
if __name__ == "__main__":
    print("=" * 60)
    print("  钢盾智检 — 推理引擎独立测试")
    print("=" * 60)

    # 创建测试图像（模拟钢材）
    test_img = np.ones((640, 640, 3), dtype=np.uint8) * 128
    test_img += np.random.randint(-8, 8, test_img.shape, dtype=np.int8).astype(np.uint8)
    # 添加模拟缺陷（暗色区域）
    test_img[200:240, 150:200] = [35, 35, 35]
    test_img[350:420, 300:360] = [40, 40, 40]
    test_img = np.clip(test_img, 0, 255).astype(np.uint8)

    # 初始化引擎（首次运行需要权重文件）
    engine = DefectInferEngine()

    # 推理
    print("\n执行推理...")
    result = engine.infer(test_img, image_id="test_001")

    print(f"\n推理结果:")
    print(f"  图像ID: {result['image_id']}")
    print(f"  图像尺寸: {result['pixel_size']}")
    print(f"  推理耗时: {result['infer_time_ms']}ms")
    print(f"  特征向量维度: {result['feature_vector'].shape}")
    print(f"  检测缺陷数: {len(result['defect_info'])}")

    for i, d in enumerate(result["defect_info"]):
        print(f"\n  缺陷 #{i + 1}:")
        print(f"    类别: {d['cls_name']}")
        print(f"    置信度: {d['conf']:.4f}")
        print(f"    bbox(px): {d['bbox']}")
        print(f"    尺寸(mm): {d['width_mm']}×{d['height_mm']}")
        print(f"    面积(px²): {d['area_px']}")

    # 统计
    stats = engine.get_stats()
    print(f"\n推理统计:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print("\n推理引擎测试完成")
