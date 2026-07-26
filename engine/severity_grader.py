#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

 severity_grader.py — 缺陷严重度分级模块（新增）

 
   对检测到的缺陷进行三级严重度评估，支持产线自动决策。

 分级标准（可配置）：
   - CRITICAL (严重): 立即停机，需要人工介入
   - MAJOR (重大):   标记但继续生产，批次完成后复检
   - MINOR (轻微):   仅记录，不影响生产节拍

 判定维度：
   1. 缺陷面积 (mm²) — 面积越大越严重
   2. 缺陷类型 — 某些类型天然更严重（如针孔>气泡）
   3. 缺陷位置 — 边缘/中心区域权重不同
   4. 缺陷密度 — 单位面积缺陷数量
   5. 缺陷纵横比 — 极细长的划痕更危险

 
   from engine.severity_grader import SeverityGrader

   grader = SeverityGrader()
   grade = grader.grade(defect_dict)
   # → {"severity": "CRITICAL", "score": 85, "reason": "大面积针孔缺陷"}

"""

import os
import sys
import json

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    import numpy as np
except ImportError:
    print("[severity_grader] 缺失依赖: numpy==1.26.2")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg


#  严重度分级规则定义

# 各类缺陷的基础严重度权重（0-100）
CLASS_BASE_SEVERITY = {
    "crazing":      70,   # 漏涂 — 涂层缺失直接影响容量
    "scratches":        60,   # 划痕 — 可能破坏隔膜
    "pitted_surface":        85,   # 针孔 — 最危险的缺陷，可能导致短路
    "rolled_in_scale":         35,   # 气泡 — 相对轻微，影响较小
    "inclusion":  65,   # 掉料 — 活性物质脱落影响一致性
    "fold":           45,   # 褶皱 — 局部应力集中
    "unknown":        75,   # 未知缺陷 — 保守估计，按严重处理
}

# 面积阈值 (mm²)
AREA_THRESHOLDS = {
    "CRITICAL_min": 2.0,    # 超过2mm² → 可能严重
    "MAJOR_min":    0.5,    # 超过0.5mm² → 至少重大
    # 低于0.5mm² → 轻微
}

# 纵横比阈值（宽/高或高/宽的max ratio）
ASPECT_RATIO_THRESHOLD = 8.0  # 超过8:1 → 极细长划痕，升级一级

# 位置权重（边缘区域需要额外关注）
EDGE_MARGIN_MM = 5.0  # 距离边缘5mm以内为边缘区域


class SeverityGrader:
    """
    缺陷严重度分级器。

    判定逻辑（多维度综合评分）：
      score = 基础严重度 × 面积因子 × 类型因子 × 位置因子 × 密度因子
      score >= 80 → CRITICAL
      score >= 50 → MAJOR
      score < 50  → MINOR
    """

    # 严重度等级定义
    SEVERITY_LEVELS = ["CRITICAL", "MAJOR", "MINOR"]

    # 各类缺陷的面积-严重度映射参数
    CLASS_AREA_PARAMS = {
        # 格式: (a, b) → severity = a * log(area_mm2 + 1) + b
        "pitted_surface":        (25.0, 60.0),  # 针孔即使小面积也很严重
        "scratches":        (18.0, 42.0),  # 划痕长度影响大
        "crazing":      (15.0, 55.0),  # 漏涂面积影响较大
        "inclusion":  (15.0, 50.0),  # 掉料
        "fold":           (10.0, 35.0),  # 褶皱相对不敏感
        "rolled_in_scale":         (12.0, 23.0),  # 气泡需要较大面积才严重
        "unknown":        (20.0, 55.0),  # 未知保守估计
    }

    def __init__(self, config_path: str = None):
        """
        初始化严重度分级器。
        """
        self._load_config(config_path)

    def _load_config(self, config_path: str = None):
        """加载可选的严重度配置"""
        self.area_thresholds = dict(AREA_THRESHOLDS)
        self.class_base = dict(CLASS_BASE_SEVERITY)
        self.aspect_threshold = ASPECT_RATIO_THRESHOLD
        self.edge_margin = EDGE_MARGIN_MM

        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    user_config = json.load(f)
                if "area_thresholds" in user_config:
                    self.area_thresholds.update(user_config["area_thresholds"])
                if "class_base_severity" in user_config:
                    self.class_base.update(user_config["class_base_severity"])
                if "aspect_ratio_threshold" in user_config:
                    self.aspect_threshold = user_config["aspect_ratio_threshold"]
                if "edge_margin_mm" in user_config:
                    self.edge_margin = user_config["edge_margin_mm"]
            except Exception:
                pass  # 用户配置损坏时使用默认值

    def grade(self, defect: dict, image_size_mm: tuple = None) -> dict:
        """
        对单个缺陷进行严重度分级。

        返回：
            {
                "severity": "CRITICAL" | "MAJOR" | "MINOR",
                "score": 0-100,
                "reasons": ["原因1", "原因2", ...],
            }
        """
        cls_name = defect.get("cls_name", "unknown")
        width_mm = defect.get("width_mm", 0)
        height_mm = defect.get("height_mm", 0)
        area_mm2 = width_mm * height_mm

        reasons = []
        score = 0.0

        # ---- 维度1: 基于缺陷类型的基础严重度 ----
        base_severity = self.class_base.get(cls_name, 50)
        score += base_severity * 0.3  # 基础严重度占30%

        # ---- 维度2: 基于面积的非线性严重度 ----
        area_params = self.CLASS_AREA_PARAMS.get(cls_name, (15.0, 40.0))
        a, b = area_params
        area_score = min(100, a * np.log(max(area_mm2, 1e-3) + 1) + b)
        score += area_score * 0.35  # 面积因子占35%

        if area_mm2 >= self.area_thresholds["CRITICAL_min"]:
            reasons.append(f"大面积缺陷 ({area_mm2:.2f}mm² ≥ {self.area_thresholds['CRITICAL_min']}mm²)")
        elif area_mm2 >= self.area_thresholds["MAJOR_min"]:
            reasons.append(f"中等面积缺陷 ({area_mm2:.2f}mm²)")

        # ---- 维度3: 纵横比（细长缺陷更危险） ----
        if min(width_mm, height_mm) > 1e-3:
            aspect_ratio = max(width_mm, height_mm) / min(width_mm, height_mm)
            if aspect_ratio > self.aspect_threshold:
                aspect_bonus = min(25, (aspect_ratio - self.aspect_threshold) * 3)
                score += aspect_bonus  # 纵横比加成
                reasons.append(f"极细长缺陷 (纵横比 {aspect_ratio:.1f}:1)")
        else:
            aspect_ratio = 1.0

        # ---- 维度4: 位置因子（边缘缺陷更危险） ----
        if image_size_mm and "bbox_mm" in defect:
            img_w, img_h = image_size_mm
            x1, y1, x2, y2 = defect["bbox_mm"]
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # 距离最近图像边缘
            dist_left = center_x
            dist_right = img_w - center_x
            dist_top = center_y
            dist_bottom = img_h - center_y
            min_edge_dist = min(dist_left, dist_right, dist_top, dist_bottom)

            if min_edge_dist < self.edge_margin:
                edge_ratio = 1 - (min_edge_dist / self.edge_margin)
                edge_bonus = edge_ratio * 15  # 边缘加成最多15分
                score += edge_bonus
                reasons.append(f"边缘区域缺陷 (距离边缘 {min_edge_dist:.1f}mm)")

        # ---- 维度5: 缺陷类型特殊规则 ----
        if cls_name == "pitted_surface" and area_mm2 > 1.0:
            score += 10  # 大针孔极其危险（短路风险）
            reasons.append("大直径针孔 — 高短路风险")
        elif cls_name == "scratches" and aspect_ratio > 15:
            score += 15  # 极细长划痕
            reasons.append("极细长划痕 — 隔膜损伤风险")
        elif cls_name == "crazing" and area_mm2 > 3.0:
            score += 10  # 大面积漏涂
            reasons.append("大面积漏涂 — 容量严重不足")

        # ---- 最终判定 ----
        score = min(100, max(0, score))

        if score >= 80:
            severity = "CRITICAL"
        elif score >= 50:
            severity = "MAJOR"
        else:
            severity = "MINOR"

        return {
            "severity": severity,
            "score": round(score, 1),
            "reasons": reasons if reasons else ["符合标准范围内"],
            "area_mm2": round(area_mm2, 4),
            "aspect_ratio": round(aspect_ratio, 2) if aspect_ratio > 1 else None,
            "base_severity": base_severity,
        }

    def grade_batch(self, defects: list, image_size_mm: tuple = None) -> list:
        """
        批量缺陷严重度分级。

        额外增加密度因子：同一图像中缺陷越多，每个缺陷的严重度可能升级。

        返回缺陷列表（每个defect增加severity字段）
        """
        n_defects = len(defects)
        results = []

        for d in defects:
            grade_result = self.grade(d, image_size_mm)

            # 密度因子：缺陷数量多时整体升级
            density_bonus = 0
            if n_defects > 10:
                density_bonus = min(15, (n_defects - 10) * 1.5)
                grade_result["score"] = min(100, grade_result["score"] + density_bonus)
                if density_bonus > 5:
                    grade_result["reasons"].append(
                        f"高密度区域 (同图{n_defects}个缺陷)"
                    )

            # 密度升级后重新判定
            score = grade_result["score"]
            if score >= 80:
                grade_result["severity"] = "CRITICAL"
            elif score >= 50:
                grade_result["severity"] = "MAJOR"
            else:
                grade_result["severity"] = "MINOR"

            # 合并到原始缺陷字典
            d_with_severity = dict(d)
            d_with_severity["severity"] = grade_result
            results.append(d_with_severity)

        return results

    def get_batch_summary(self, graded_defects: list) -> dict:
        """
        生成批次严重度摘要。

        返回：
            {
                "total": int,
                "critical_count": int,
                "major_count": int,
                "minor_count": int,
                "should_stop": bool,         # 是否应该停机
                "stop_reasons": [str, ...],  # 停机原因
                "avg_severity_score": float,
            }
        """
        total = len(graded_defects)
        criticals = [d for d in graded_defects
                    if d.get("severity", {}).get("severity") == "CRITICAL"]
        majors = [d for d in graded_defects
                 if d.get("severity", {}).get("severity") == "MAJOR"]
        minors = [d for d in graded_defects
                 if d.get("severity", {}).get("severity") == "MINOR"]

        stop_reasons = []

        # 停机规则（可扩展）
        if len(criticals) > 0:
            stop_reasons.append(f"检测到{len(criticals)}个严重缺陷")
        if len(criticals) + len(majors) >= 5:
            stop_reasons.append(f"重大及以上缺陷≥5个 (当前{len(criticals) + len(majors)})")
        if total >= 20:
            stop_reasons.append(f"缺陷总数过多 ({total}个)")

        should_stop = len(stop_reasons) > 0

        scores = [d.get("severity", {}).get("score", 0) for d in graded_defects]
        avg_score = np.mean(scores) if scores else 0

        return {
            "total": total,
            "critical_count": len(criticals),
            "major_count": len(majors),
            "minor_count": len(minors),
            "should_stop": should_stop,
            "stop_reasons": stop_reasons,
            "avg_severity_score": round(avg_score, 1),
        }


#  独立测试
if __name__ == "__main__":
    print("=" * 60)
    print("  钢盾智检 — 缺陷严重度分级器测试")
    print("=" * 60)

    grader = SeverityGrader()

    # 测试用例
    test_defects = [
        {"cls_name": "pitted_surface", "width_mm": 2.0, "height_mm": 2.0,
         "bbox": [100, 100, 200, 200], "bbox_mm": [1.2, 1.2, 2.4, 2.4], "conf": 0.95},
        {"cls_name": "scratches", "width_mm": 0.15, "height_mm": 8.0,
         "bbox": [50, 300, 62, 940], "bbox_mm": [0.6, 3.6, 0.75, 11.3], "conf": 0.88},
        {"cls_name": "rolled_in_scale", "width_mm": 0.3, "height_mm": 0.3,
         "bbox": [500, 400, 525, 425], "bbox_mm": [6.0, 4.8, 6.3, 5.1], "conf": 0.72},
        {"cls_name": "crazing", "width_mm": 3.5, "height_mm": 2.5,
         "bbox": [200, 100, 490, 310], "bbox_mm": [2.4, 1.2, 5.9, 3.7], "conf": 0.91},
        {"cls_name": "fold", "width_mm": 1.2, "height_mm": 6.0,
         "bbox": [10, 50, 110, 550], "bbox_mm": [0.12, 0.6, 1.32, 6.6], "conf": 0.85},
    ]

    image_size = (1920 * cfg.CAMERA_PIXEL_TO_MM, 1080 * cfg.CAMERA_PIXEL_TO_MM)

    print("\n单个缺陷分级测试:")
    for i, d in enumerate(test_defects):
        result = grader.grade(d, image_size)
        print(f"\n  缺陷#{i+1} [{d['cls_name']}]:")
        print(f"    面积: {result['area_mm2']:.3f}mm²")
        print(f"    严重度: {result['severity']} (score={result['score']})")
        print(f"    原因: {', '.join(result['reasons'])}")

    print("\n批量分级测试:")
    graded = grader.grade_batch(test_defects, image_size)
    summary = grader.get_batch_summary(graded)
    print(f"  总计: {summary['total']}")
    print(f"  CRITICAL: {summary['critical_count']}")
    print(f"  MAJOR: {summary['major_count']}")
    print(f"  MINOR: {summary['minor_count']}")
    print(f"  平均严重度: {summary['avg_severity_score']}")
    print(f"  建议停机: {'是' if summary['should_stop'] else '否'}")
    if summary['stop_reasons']:
        for r in summary['stop_reasons']:
            print(f"    - {r}")

    print("\n严重度分级器测试完成！")
