#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

 anomaly_detector.py — 未知缺陷异常检测模块（新增）

 
   在标准6类缺陷检测之外，增加对未知/罕见缺陷类型的异常检测能力。
   当检测到特征空间中偏离已知类分布的样本时，标记为"异常/未知缺陷"。

 算法原理：
   使用 PaDiM (Patch Distribution Modeling) 的轻量变体：
     1. 从YOLO主干中间层提取多尺度特征图
     2. 对每个空间位置建模多元高斯分布 N(μ, Σ)
     3. 推理时计算马氏距离，超过阈值标记为异常

 为什么需要：
   - 产线上可能出现训练集中未见过的缺陷类型（新型涂层脱落等）
   - 标准分类器对未知缺陷可能输出高置信度的错误类别
   - 异常检测可作为"安全网"，捕获所有已知类别之外的异常

 
   from engine.anomaly_detector import AnomalyDetector

   detector = AnomalyDetector()
   detector.fit(normal_images)  # 用正常（无缺陷）钢材图像训练
   is_anomaly, score = detector.predict(image)

 参考：
   - Defard et al., "PaDiM: a Patch Distribution Modeling Framework...", ICPR 2020
   - Cohen & Hoshen, "Sub-Image Anomaly Detection...", 2020

"""

import os
import sys
import pickle
from collections import defaultdict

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
    import torch.nn.functional as F
except ImportError:
    _MISSING_DEPS.append("torch==2.2.0")
try:
    import numpy as np
except ImportError:
    _MISSING_DEPS.append("numpy==1.26.2")
try:
    from PIL import Image
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False
    _MISSING_DEPS.append("pillow==10.1.0")
try:
    from scipy.spatial.distance import mahalanobis
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

if _MISSING_DEPS:
    print(f"[anomaly_detector] 缺失依赖: {', '.join(_MISSING_DEPS)}")
    print(f"    请运行: pip install {' '.join(_MISSING_DEPS)}")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg

torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)


#  特征提取器 — 从YOLO中间层提取多尺度特征

class MultiScaleFeatureExtractor:
    """
    从YOLO模型的不同stage提取多尺度特征图用于异常检测。

    提取层次：
      - Stage 1 (P2/4): 160×160, 浅层纹理特征
      - Stage 2 (P3/8): 80×80, 中层结构特征
      - Stage 3 (P4/16): 40×40, 高层语义特征

    特征降维：使用随机投影将高维特征降到统一维度（减少协方差矩阵存储）
    """

    def __init__(self, model=None, target_dim: int = 128):
        """
        """
        self.model = model
        self.target_dim = target_dim
        self._hooks = []
        self._features = {}
        self._projection_matrix = None  # 随机投影矩阵（固定种子可复现）

    def _register_hooks(self):
        """注册前向钩子，捕获中间层特征"""
        self._hooks = []
        self._features = {}

        def make_hook(name):
            def hook(module, input, output):
                if isinstance(output, (list, tuple)):
                    output = output[0]
                if isinstance(output, torch.Tensor) and output.dim() == 4:
                    # 降采样到统一空间分辨率（取每个空间位置的平均）
                    self._features[name] = output.detach()
            return hook

        if self.model is not None:
            model_inner = self.model.model if hasattr(self.model, 'model') else self.model
            for name, module in model_inner.named_modules():
                # 在C2f/C3k2层后提取（YOLO11的关键特征层）
                if any(k in name.lower() for k in ['c2f', 'c3k2', 'conv']):
                    # 只取最后几个stage的特征
                    depth = name.count('.')
                    if 2 <= depth <= 8:
                        handle = module.register_forward_hook(make_hook(name))
                        self._hooks.append(handle)

    def _init_projection(self, raw_dim: int):
        """初始化随机投影矩阵（固定种子可复现）"""
        rng = np.random.RandomState(cfg.SEED)
        proj = rng.randn(raw_dim, self.target_dim).astype(np.float32)
        # 正交归一化
        proj = proj / np.linalg.norm(proj, axis=0, keepdims=True)
        self._projection_matrix = torch.from_numpy(proj)

    def extract_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """
        从单张图像提取多尺度特征。

        返回：
            (N_patches, target_dim) 特征矩阵（每个空间位置一个特征向量）
        """
        self._features = {}
        with torch.no_grad():
            _ = self.model(image_tensor) if self.model else None

        if not self._features:
            # 回退：使用简单的CNN特征
            return self._extract_fallback(image_tensor)

        # 合并多尺度特征
        all_features = []
        for name, feat in self._features.items():
            # feat: (1, C, H, W)
            feat_2d = feat.squeeze(0).permute(1, 2, 0)  # (H, W, C)
            H, W, C = feat_2d.shape
            feat_flat = feat_2d.reshape(-1, C)  # (H*W, C)

            if self._projection_matrix is None:
                self._init_projection(C)

            if self._projection_matrix.shape[0] != C:
                # 维度不匹配，重新初始化
                self._init_projection(C)

            proj = self._projection_matrix.to(feat.device).to(feat.dtype)
            feat_proj = feat_flat.to(proj.dtype) @ proj  # (H*W, target_dim)
            all_features.append(feat_proj)

        if all_features:
            return torch.cat(all_features, dim=0)  # (total_patches, target_dim)
        return self._extract_fallback(image_tensor)

    def _extract_fallback(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """回退方案：简单的块特征提取"""
        img = image_tensor.squeeze(0)  # (3, H, W)
        H, W = img.shape[1], img.shape[2]
        patch_size = 32
        features = []
        for i in range(0, H, patch_size):
            for j in range(0, W, patch_size):
                patch = img[:, i:i+patch_size, j:j+patch_size]
                if patch.shape[1] >= 8 and patch.shape[2] >= 8:
                    feat = F.adaptive_avg_pool2d(patch.unsqueeze(0), (1, 1)).squeeze()
                    features.append(feat)
        if features:
            result = torch.stack(features)
            if self._projection_matrix is None:
                self._init_projection(result.shape[1])
            proj = self._projection_matrix.to(result.device)
            return result @ proj
        return torch.zeros(1, self.target_dim)

    def cleanup(self):
        """清理注册的钩子"""
        for h in self._hooks:
            h.remove()
        self._hooks = []


#  异常检测器 — PaDiM轻量变体

class AnomalyDetector:
    """
    基于多尺度特征分布建模的异常检测器。

    核心思想：
      1. 用正常图像（无缺陷钢材）提取多尺度特征
      2. 对每个空间位置拟合多元高斯分布 N(μ_i, Σ_i)
      3. 推理时计算马氏距离 → 大于阈值 = 异常

    优势：
      - 不需要异常样本训练
      - 可检测任意类型的未知缺陷
      - 计算高效（仅需存储均值和协方差矩阵的逆）
    """

    def __init__(self, target_dim: int = 128, threshold_percentile: float = 99.5):
        """
        """
        self.target_dim = target_dim
        self.threshold_percentile = threshold_percentile
        self.extractor = MultiScaleFeatureExtractor(target_dim=target_dim)
        self.means = None  # 每个位置的均值 [(D,), ...]
        self.inv_covs = None  # 每个位置的逆协方差矩阵 [(D,D), ...]
        self.threshold = None
        self._fitted = False

    def fit(self, normal_images: list, model=None, verbose: bool = True):
        """
        用正常图像训练异常检测器。

        要求：至少10张正常图像
        """
        if len(normal_images) < 10:
            raise ValueError(f"至少需要10张正常图像进行训练，当前仅{len(normal_images)}张")

        self.extractor.model = model
        self.extractor._register_hooks()

        if verbose:
            print(f"[AnomalyDetector] 训练中... 正常样本: {len(normal_images)} 张")

        # 第一步：收集所有位置的特征
        all_features_per_position = defaultdict(list)

        for idx, img_np in enumerate(normal_images):
            try:
                # 预处理
                img_tensor = self._preprocess(img_np)
                features = self.extractor.extract_features(img_tensor)  # (N_patches, D)

                # 将特征分配到空间位置
                for pos_idx in range(features.shape[0]):
                    all_features_per_position[pos_idx].append(
                        features[pos_idx].cpu().numpy()
                    )
            except Exception as e:
                if verbose:
                    print(f"  [WARN] 样本{idx}特征提取失败: {e}")
                continue

        n_positions = len(all_features_per_position)
        if n_positions == 0:
            raise RuntimeError("特征提取失败，无法拟合异常检测器")

        if verbose:
            print(f"[AnomalyDetector] 特征位置数: {n_positions}")

        # 第二步：对每个位置拟合多元高斯分布
        self.means = []
        self.inv_covs = []
        valid_positions = 0

        for pos_idx in sorted(all_features_per_position.keys()):
            feats = np.array(all_features_per_position[pos_idx])  # (N_samples, D)
            if feats.shape[0] < 3:
                continue  # 样本太少，跳过此位置

            D = feats.shape[1]
            mean = np.mean(feats, axis=0)  # (D,)
            cov = np.cov(feats, rowvar=False)  # (D, D)

            # 正则化协方差矩阵（防止奇异）
            reg = 1e-3 * np.eye(D)
            cov_reg = cov + reg

            try:
                inv_cov = np.linalg.inv(cov_reg)
            except np.linalg.LinAlgError:
                # 伪逆回退
                inv_cov = np.linalg.pinv(cov_reg)

            self.means.append(mean)
            self.inv_covs.append(inv_cov)
            valid_positions += 1

        # 第三步：计算阈值（在训练数据上的马氏距离分布）
        all_distances = []
        for idx in range(min(len(normal_images), 50)):
            try:
                img_tensor = self._preprocess(normal_images[idx])
                features = self.extractor.extract_features(img_tensor)
                dists = self._compute_mahalanobis(features.cpu().numpy().astype(np.float64))
                all_distances.extend(dists)
            except Exception:
                continue

        if all_distances:
            self.threshold = np.percentile(all_distances, self.threshold_percentile)
        else:
            self.threshold = 10.0  # 默认阈值

        self._fitted = True
        self.extractor.cleanup()

        if verbose:
            print(f"[AnomalyDetector] 训练完成: {valid_positions} 个空间位置, "
                  f"阈值={self.threshold:.2f} (p={self.threshold_percentile})")

    def predict(self, image: np.ndarray, model=None) -> dict:
        """
        检测图像中是否存在异常（未知缺陷）。

        返回：
            {
                "is_anomaly": bool,        # 是否存在异常
                "anomaly_score": float,    # 最大马氏距离
                "anomaly_map": np.ndarray, # 异常热力图 (H_map, W_map)
                "anomaly_ratio": float,    # 异常像素占比
            }
        """
        if not self._fitted:
            raise RuntimeError("模型未训练，请先调用 fit()")

        if model is not None and self.extractor.model is None:
            self.extractor.model = model
            self.extractor._register_hooks()

        try:
            img_tensor = self._preprocess(image)
            features = self.extractor.extract_features(img_tensor)  # (N, D)
            distances = self._compute_mahalanobis(features.cpu().numpy().astype(np.float64))

            max_dist = float(np.max(distances)) if len(distances) > 0 else 0.0
            is_anomaly = max_dist > self.threshold
            anomaly_ratio = float(np.mean(distances > self.threshold))

            # 构建异常热力图（降采样到图像尺寸的1/32）
            n_patches = len(distances)
            map_size = int(np.sqrt(n_patches))
            if map_size * map_size <= n_patches:
                anomaly_map = distances[:map_size * map_size].reshape(map_size, map_size)
            else:
                anomaly_map = np.zeros((32, 32))
                flat = anomaly_map.ravel()
                flat[:min(len(flat), len(distances))] = distances[:min(len(flat), len(distances))]
                anomaly_map = anomaly_map.reshape(32, 32)

            return {
                "is_anomaly": is_anomaly,
                "anomaly_score": round(max_dist, 2),
                "anomaly_map": anomaly_map,
                "anomaly_ratio": round(anomaly_ratio, 4),
                "threshold": round(self.threshold, 2),
            }
        except Exception as e:
            return {
                "is_anomaly": False,
                "anomaly_score": 0.0,
                "anomaly_map": np.zeros((32, 32)),
                "anomaly_ratio": 0.0,
                "error": str(e),
            }

    def _compute_mahalanobis(self, features: np.ndarray) -> np.ndarray:
        """计算每个特征向量到对应位置高斯分布的马氏距离"""
        n_features = features.shape[0]
        distances = np.zeros(n_features)

        n_positions = len(self.means)
        if n_positions == 0:
            return distances

        for i in range(n_features):
            # 特征循环映射到预定义位置
            pos_idx = i % n_positions
            mean = self.means[pos_idx]
            inv_cov = self.inv_covs[pos_idx]

            diff = features[i] - mean
            try:
                dist = np.sqrt(diff.T @ inv_cov @ diff)
            except ValueError:
                dist = np.linalg.norm(diff)
            distances[i] = dist

        return distances

    def _preprocess(self, image_np: np.ndarray) -> torch.Tensor:
        """图像预处理：resize + 归一化"""
        if _HAS_PIL:
            pil_img = Image.fromarray(image_np)
            pil_img = pil_img.resize((cfg.INPUT_SIZE, cfg.INPUT_SIZE), Image.BILINEAR)
            img_np = (np.array(pil_img).astype(np.float32) / 255.0).astype(np.float32)
        else:
            img_np = (image_np.astype(np.float32) / 255.0).astype(np.float32)

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_norm = (img_np - mean) / std
        return torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float()

    def save(self, path: str):
        """保存异常检测器状态"""
        state = {
            "means": self.means,
            "inv_covs": self.inv_covs,
            "threshold": self.threshold,
            "target_dim": self.target_dim,
            "threshold_percentile": self.threshold_percentile,
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str):
        """加载异常检测器状态"""
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.means = state["means"]
        self.inv_covs = state["inv_covs"]
        self.threshold = state["threshold"]
        self.target_dim = state["target_dim"]
        self.threshold_percentile = state["threshold_percentile"]
        self._fitted = True


#  快速异常检测（基于重建误差的AutoEncoder）

class AutoEncoderAnomalyDetector(nn.Module):
    """
    基于AutoEncoder重建误差的快速异常检测。

    比PaDiM更轻量，适合实时推理时并行运行。
    用正常图像训练，缺陷图像重建误差更大 → 判定为异常。
    """

    def __init__(self, input_channels: int = 3, latent_dim: int = 64):
        super().__init__()
        # 编码器
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, 4, 2, 1),  # 320
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1),  # 160
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1),  # 80
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, latent_dim, 4, 2, 1),  # 40
        )
        # 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, 4, 2, 1),  # 80
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 160
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),  # 320
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, input_channels, 4, 2, 1),  # 640
            nn.Sigmoid(),
        )
        self.threshold = None

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def compute_reconstruction_error(self, x):
        """计算逐像素重建误差"""
        recon = self.forward(x)
        return F.mse_loss(recon, x, reduction='none').mean(dim=1)  # (B, H, W)

    def fit_threshold(self, normal_images: list, percentile: float = 99.0):
        """计算正常图像上的重建误差阈值"""
        self.eval()
        errors = []
        with torch.no_grad():
            for img_np in normal_images[:100]:
                try:
                    img = self._preprocess(img_np).unsqueeze(0)
                    error = self.compute_reconstruction_error(img).mean().item()
                    errors.append(error)
                except Exception:
                    continue
        if errors:
            self.threshold = np.percentile(errors, percentile)
        else:
            self.threshold = 0.01

    def _preprocess(self, image_np: np.ndarray) -> torch.Tensor:
        img = image_np.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)  # (3, H, W)
        # resize到模型输入大小
        img = F.interpolate(img.unsqueeze(0), size=(cfg.INPUT_SIZE, cfg.INPUT_SIZE),
                           mode='bilinear', align_corners=False).squeeze(0)
        return img


#  独立测试
if __name__ == "__main__":
    print("=" * 60)
    print("  钢盾智检 — 异常检测器独立测试")
    print("=" * 60)

    # 创建模拟正常图像（灰色钢材无缺陷）
    normal_images = []
    for i in range(20):
        img = np.ones((640, 640, 3), dtype=np.uint8) * 128
        img += np.random.randint(-5, 5, img.shape, dtype=np.int8).astype(np.uint8)
        img = np.clip(img, 0, 255)
        normal_images.append(img)

    # 测试PaDiM异常检测器
    print("\n[测试1] PaDiM异常检测器...")
    detector = AnomalyDetector(target_dim=64)
    detector.fit(normal_images, model=None, verbose=True)

    # 正常图像测试
    normal_test = normal_images[0]
    result_normal = detector.predict(normal_test)
    print(f"  正常图像: is_anomaly={result_normal['is_anomaly']}, "
          f"score={result_normal['anomaly_score']}")

    # 异常图像测试（带明显黑色缺陷区域）
    anomaly_img = normal_test.copy()
    anomaly_img[200:250, 150:200] = [20, 20, 20]  # 模拟缺陷
    anomaly_img[400:420, 300:380] = [15, 15, 15]
    result_anomaly = detector.predict(anomaly_img)
    print(f"  异常图像: is_anomaly={result_anomaly['is_anomaly']}, "
          f"score={result_anomaly['anomaly_score']}")

    # 测试AutoEncoder异常检测器
    print("\n[测试2] AutoEncoder异常检测器...")
    ae = AutoEncoderAnomalyDetector()
    ae.fit_threshold(normal_images)

    # 重建误差对比
    with torch.no_grad():
        norm_tensor = ae._preprocess(normal_test).unsqueeze(0)
        anom_tensor = ae._preprocess(anomaly_img).unsqueeze(0)
        norm_error = ae.compute_reconstruction_error(norm_tensor).mean().item()
        anom_error = ae.compute_reconstruction_error(anom_tensor).mean().item()

    print(f"  正常图像重建误差: {norm_error:.6f}")
    print(f"  异常图像重建误差: {anom_error:.6f}")
    print(f"  阈值: {ae.threshold:.6f}")
    print(f"  异常判定: {'是' if anom_error > ae.threshold else '否'}")

    print("\n异常检测器测试完成！")
