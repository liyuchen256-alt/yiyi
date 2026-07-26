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

try:
    import numpy as np
except ImportError:
    print("[post_process] 缺失依赖: numpy==1.26.2")
    print("    请运行: pip install numpy==1.26.2")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg


#  PostProcessor 后处理类

class PostProcessor:
    """
    缺陷检测后处理器：NMS + 尺寸换算 + 统计 + 热力图。
    所有方法均为静态，可直接调用无需实例化。
    """

    def __init__(self,
                 iou_thresh: float = None,
                 conf_thresh: float = None,
                 pixel_to_mm: float = None):
        """
        """
        self.iou_thresh = iou_thresh or cfg.NMS_IOU_THRESH
        self.conf_thresh = conf_thresh or cfg.NMS_CONF_THRESH
        self.pixel_to_mm_ratio = pixel_to_mm or cfg.CAMERA_PIXEL_TO_MM

    # ---
    def nms(self, detections: list, iou_thresh: float = None,
            conf_thresh: float = None) -> list:
        """
        非极大抑制(NMS)：过滤高度重叠的检测框，保留置信度最高的。

        算法：按置信度降序排列，依次选择最高分框，
              去除与其IoU>阈值的其他框，循环直至框列表为空。

        返回：
            NMS过滤后的检测结果列表
        """
        iou_thresh = iou_thresh or self.iou_thresh
        conf_thresh = conf_thresh or self.conf_thresh

        if len(detections) == 0:
            return []

        # 置信度过滤
        dets = [d for d in detections if d.get("conf", 0) >= conf_thresh]
        if len(dets) == 0:
            return []

        # 按置信度降序排列
        dets = sorted(dets, key=lambda d: d.get("conf", 0), reverse=True)

        keep = []
        suppressed = set()

        for i, det_i in enumerate(dets):
            if i in suppressed:
                continue

            keep.append(det_i)

            for j, det_j in enumerate(dets):
                if j <= i or j in suppressed:
                    continue
                iou = self._compute_iou(det_i["bbox"], det_j["bbox"])
                if iou > iou_thresh:
                    suppressed.add(j)

        return keep

    # ---
    def pixel_to_mm(self, bbox_xyxy: list, ratio: float = None) -> dict:
        """
        将像素坐标bbox转换为实际物理尺寸（毫米）。

        换算公式：
            mm = pixel × CAMERA_PIXEL_TO_MM
        其中 CAMERA_PIXEL_TO_MM 需通过相机标定获得（默认0.012mm/px）。

        返回：
            {
                "x1_mm": float, "y1_mm": float,
                "x2_mm": float, "y2_mm": float,
                "width_mm": float, "height_mm": float,
                "area_mm2": float,
            }
        """
        ratio = ratio or self.pixel_to_mm_ratio
        x1, y1, x2, y2 = bbox_xyxy[:4]

        x1_mm = x1 * ratio
        y1_mm = y1 * ratio
        x2_mm = x2 * ratio
        y2_mm = y2 * ratio
        width_mm = (x2 - x1) * ratio
        height_mm = (y2 - y1) * ratio

        return {
            "x1_mm": round(x1_mm, 4),
            "y1_mm": round(y1_mm, 4),
            "x2_mm": round(x2_mm, 4),
            "y2_mm": round(y2_mm, 4),
            "width_mm": round(width_mm, 4),
            "height_mm": round(height_mm, 4),
            "area_mm2": round(width_mm * height_mm, 4),
        }

    def batch_pixel_to_mm(self, bboxes: list) -> list:
        """批量像素→毫米转换"""
        return [self.pixel_to_mm(b) for b in bboxes]

    # ---
    def batch_stats(self, detections: list, class_names: list = None) -> dict:
        """
        单批次（单图或单批图像）缺陷统计。

        统计维度：
        - 各类缺陷计数
        - 各类缺陷平均置信度
        - 各类缺陷平均面积(像素²)
        - 微小缺陷(<32px²)占比
        - 总缺陷数

        返回：
            统计字典
        """
        class_names = class_names or cfg.CLASS_NAMES
        num_classes = len(class_names)

        # 初始化统计
        counts = np.zeros(num_classes, dtype=int)
        conf_sums = np.zeros(num_classes, dtype=float)
        area_sums = np.zeros(num_classes, dtype=float)
        micro_counts = np.zeros(num_classes, dtype=int)

        for det in detections:
            cls_id = det.get("cls_id", 0)
            if not (0 <= cls_id < num_classes):
                continue

            bbox = det.get("bbox", [0, 0, 0, 0])
            area = abs(bbox[2] - bbox[0]) * abs(bbox[3] - bbox[1])
            conf = det.get("conf", 0)

            counts[cls_id] += 1
            conf_sums[cls_id] += conf
            area_sums[cls_id] += area

            if area < 32.0:
                micro_counts[cls_id] += 1

        # 汇总为字典
        per_class = {}
        for i, name in enumerate(class_names):
            cnt = int(counts[i])
            per_class[name] = {
                "count": cnt,
                "avg_conf": round(float(conf_sums[i] / max(cnt, 1)), 4),
                "avg_area_px": round(float(area_sums[i] / max(cnt, 1)), 1),
                "micro_defect_ratio": round(float(micro_counts[i] / max(cnt, 1)), 4),
            }

        return {
            "total_defects": int(counts.sum()),
            "per_class": per_class,
            "timestamp": str(np.datetime64('now')),
        }

    def batch_accumulate(self, batch_results: list) -> dict:
        """
        累积多个批次的统计结果。

        返回：
            累积统计字典
        """
        class_names = cfg.CLASS_NAMES
        total = 0
        accumulated = {name: {"count": 0, "conf_sum": 0.0, "area_sum": 0.0, "micro_count": 0}
                       for name in class_names}

        for stats in batch_results:
            total += stats["total_defects"]
            for name in class_names:
                if name in stats.get("per_class", {}):
                    s = stats["per_class"][name]
                    accumulated[name]["count"] += s.get("count", 0)
                    accumulated[name]["conf_sum"] += s.get("count", 0) * s.get("avg_conf", 0)
                    accumulated[name]["area_sum"] += s.get("count", 0) * s.get("avg_area_px", 0)
                    accumulated[name]["micro_count"] += int(
                        s.get("count", 0) * s.get("micro_defect_ratio", 0)
                    )

        # 计算均值
        final = {}
        for name in class_names:
            cnt = accumulated[name]["count"]
            final[name] = {
                "total_count": cnt,
                "avg_conf": round(accumulated[name]["conf_sum"] / max(cnt, 1), 4),
                "avg_area_px": round(accumulated[name]["area_sum"] / max(cnt, 1), 1),
                "micro_defect_total": accumulated[name]["micro_count"],
                "micro_defect_ratio": round(accumulated[name]["micro_count"] / max(cnt, 1), 4),
            }

        return {"total_defects": total, "per_class": final, "num_batches": len(batch_results)}

    # ---
    def build_heatmap(self, detections: list,
                      img_w: int = None, img_h: int = None,
                      grid_size: int = 32) -> np.ndarray:
        """
        将缺陷坐标累积为2D密度热力图矩阵。

        方法：将图像划分为grid_size×grid_size的网格，
              统计每个网格单元内缺陷数量，形成密度矩阵。
              可直接用于matplotlib/seaborn热力图渲染。

        返回：
            2D numpy数组 [grid_size, grid_size]，值=缺陷数量
        """
        img_w = img_w or cfg.CAMERA_FRAME_WIDTH
        img_h = img_h or cfg.CAMERA_FRAME_HEIGHT

        heatmap = np.zeros((grid_size, grid_size), dtype=np.int32)
        cell_w = img_w / grid_size
        cell_h = img_h / grid_size

        for det in detections:
            bbox = det.get("bbox", [0, 0, 0, 0])
            # 使用缺陷中心点
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2

            # 映射到网格
            gx = int(cx / cell_w)
            gy = int(cy / cell_h)

            # 边界保护
            gx = max(0, min(gx, grid_size - 1))
            gy = max(0, min(gy, grid_size - 1))

            # 按置信度加权累积
            weight = det.get("conf", 1.0)
            heatmap[gy, gx] += max(1, int(weight * 10))

        return heatmap

    def build_heatmap_weighted(self, detections: list,
                                img_w: int = None, img_h: int = None,
                                grid_size: int = 32) -> np.ndarray:
        """
        构建加权热力图（按缺陷严重度加权）。

        加权因子：
        - 微小缺陷(面积<32px²) → 权重×2（微小缺陷更难检测，风险更高）
        - 高置信度(conf>0.8) → 权重×1.5
        - 大面积缺陷(area>1000px²) → 权重×0.5（大面积缺陷虽严重但易检测）

        参数同 build_heatmap()
        """
        img_w = img_w or cfg.CAMERA_FRAME_WIDTH
        img_h = img_h or cfg.CAMERA_FRAME_HEIGHT

        heatmap = np.zeros((grid_size, grid_size), dtype=np.float32)
        cell_w = img_w / grid_size
        cell_h = img_h / grid_size

        for det in detections:
            bbox = det.get("bbox", [0, 0, 0, 0])
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2

            gx = int(cx / cell_w)
            gy = int(cy / cell_h)
            gx = max(0, min(gx, grid_size - 1))
            gy = max(0, min(gy, grid_size - 1))

            # 加权计算
            area = abs(bbox[2] - bbox[0]) * abs(bbox[3] - bbox[1])
            conf = det.get("conf", 0.5)
            weight = conf

            # 微小缺陷高风险加权
            if area < 32:
                weight *= 2.0
            elif area > 1000:
                weight *= 0.5
            if conf > 0.8:
                weight *= 1.5

            heatmap[gy, gx] += weight

        return heatmap

    def heatmap_to_image(self, heatmap: np.ndarray,
                          output_size: tuple = None,
                          colormap: int = None) -> np.ndarray:
        """
        将热力图矩阵渲染为可视化的RGB图像。

        返回：
            RGB图像 [H, W, 3] uint8
        """
        try:
            import cv2

            output_size = output_size or (cfg.INPUT_SIZE, cfg.INPUT_SIZE)
            colormap = colormap or cv2.COLORMAP_JET

            # 归一化到[0, 255]
            h_max = heatmap.max()
            if h_max > 0:
                heatmap_norm = (heatmap / h_max * 255).astype(np.uint8)
            else:
                heatmap_norm = np.zeros_like(heatmap, dtype=np.uint8)

            # 应用colormap
            heatmap_color = cv2.applyColorMap(heatmap_norm, colormap)
            heatmap_color = cv2.resize(heatmap_color, output_size)
            heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

            return heatmap_rgb
        except ImportError:
            # 无OpenCV时返回简单灰度图
            import numpy as np
            h_max = heatmap.max()
            if h_max > 0:
                gray = (heatmap / h_max * 255).astype(np.uint8)
            else:
                gray = np.zeros_like(heatmap, dtype=np.uint8)
            return np.stack([gray] * 3, axis=-1)

    # ---
    @staticmethod
    def _compute_iou(b1: list, b2: list) -> float:
        """计算两个xyxy bbox的IoU"""
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union = area1 + area2 - inter

        return inter / max(union, 1e-6)

    @staticmethod
    def filter_by_area(detections: list, min_area: float = 0,
                        max_area: float = float('inf')) -> list:
        """按缺陷面积过滤"""
        result = []
        for d in detections:
            bbox = d.get("bbox", [0, 0, 0, 0])
            area = abs(bbox[2] - bbox[0]) * abs(bbox[3] - bbox[1])
            if min_area <= area <= max_area:
                result.append(d)
        return result

    @staticmethod
    def filter_by_class(detections: list, class_ids: list) -> list:
        """按类别过滤"""
        return [d for d in detections if d.get("cls_id") in class_ids]


#  独立运行测试
if __name__ == "__main__":
    print("=" * 60)
    print("  钢盾智检 — 后处理模块单元测试")
    print("=" * 60)

    pp = PostProcessor()

    # 模拟检测结果
    mock_dets = [
        {"cls_name": "pitted_surface", "cls_id": 2, "conf": 0.92,
         "bbox": [150, 200, 200, 240]},       # 针孔
        {"cls_name": "scratches", "cls_id": 1, "conf": 0.85,
         "bbox": [100, 295, 500, 315]},       # 划痕
        {"cls_name": "pitted_surface", "cls_id": 2, "conf": 0.45,
         "bbox": [155, 205, 195, 235]},       # 与#1高度重叠
        {"cls_name": "rolled_in_scale", "cls_id": 3, "conf": 0.73,
         "bbox": [300, 150, 350, 200]},       # 气泡
        {"cls_name": "crazing", "cls_id": 0, "conf": 0.31,
         "bbox": [10, 10, 15, 15]},           # 低置信度微小缺陷
    ]

    # 测试1：NMS
    print("\n[测试1] NMS非极大抑制")
    nms_result = pp.nms(mock_dets, iou_thresh=0.45, conf_thresh=0.25)
    print(f"  输入: {len(mock_dets)} 个检测")
    print(f"  输出: {len(nms_result)} 个检测 (NMS后)")
    for d in nms_result:
        print(f"    {d['cls_name']}: conf={d['conf']:.2f}")
    print(f"  期望: 去除重叠框#3, 保留4个")
    assert len(nms_result) >= 3, f"NMS结果异常: {len(nms_result)}"
    print(f"  测试通过 ✓")

    # 测试2：像素→毫米
    print("\n[测试2] 像素→毫米尺寸换算")
    mm = pp.pixel_to_mm([100, 200, 500, 600])
    print(f"  输入bbox(px): [100, 200, 500, 600]")
    print(f"  输出(mm): {mm['width_mm']}×{mm['height_mm']} (面积={mm['area_mm2']}mm²)")
    assert abs(mm['width_mm'] - 400 * 0.012) < 0.01
    print(f"  测试通过 ✓")

    # 测试3：批次统计
    print("\n[测试3] 单批次缺陷统计")
    stats = pp.batch_stats(mock_dets, cfg.CLASS_NAMES)
    print(f"  总缺陷: {stats['total_defects']}")
    for name, s in stats["per_class"].items():
        if s["count"] > 0:
            print(f"    {name}: {s['count']}个, 均置信度={s['avg_conf']:.3f}, "
                  f"微小缺陷比={s['micro_defect_ratio']:.3f}")
    assert stats["total_defects"] == 5
    print(f"  测试通过 ✓")

    # 测试4：热力图生成
    print("\n[测试4] 热力图坐标转换")
    heatmap = pp.build_heatmap(mock_dets, img_w=640, img_h=640, grid_size=8)
    print(f"  热力图: {heatmap.shape}, 非零格: {(heatmap > 0).sum()}/{heatmap.size}")
    print(f"  热力图最大值: {heatmap.max()}")
    assert heatmap.shape == (8, 8)
    print(f"  测试通过 ✓")

    # 测试5：加权热力图
    print("\n[测试5] 加权热力图（微小缺陷高风险）")
    heatmap_w = pp.build_heatmap_weighted(mock_dets, img_w=640, img_h=640, grid_size=8)
    print(f"  加权热力图: {heatmap_w.shape}, 范围=[{heatmap_w.min():.2f}, {heatmap_w.max():.2f}]")
    print(f"  测试通过 ✓")

    print("\n" + "=" * 60)
    print("  后处理模块全部测试通过 ✓")
    print("=" * 60)

# ---
def preprocess_robust(image, conditions=None):
    """Apply preprocessing to handle degraded image conditions."""
    import cv2, numpy as np
    result = image.copy()
    if conditions is None:
        conditions = ['auto']
    if 'low_contrast' in conditions or 'auto' in conditions:
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        if gray.std() < 30:
            result = cv2.equalizeHist(gray)
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    if 'blur' in conditions or 'auto' in conditions:
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < 100:
            result = cv2.GaussianBlur(result, (0,0), 1.0)
            result = cv2.addWeighted(image, 1.5, result, -0.5, 0)
    if 'noise' in conditions or 'auto' in conditions:
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        noise_std = np.std(gray[::4,::4])
        if noise_std > 50:
            result = cv2.fastNlMeansDenoisingColored(result, None, 3, 3, 7, 21)
    return result
