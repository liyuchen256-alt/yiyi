"""Phase 10: 空间推理后处理 — 相邻缺陷互为印证，去噪提分"""
import numpy as np

def spatial_reasoning(detections, neighbor_px=50, min_neighbors=2):
    """
    detections: list of dict with 'bbox', 'conf', 'cls_name'
    规则:
    1. 孤立低置信度框(conf<0.3, 邻居<2) → 丢弃
    2. 靠近高置信度框(conf>0.7)的低置信度邻居 → 提升置信度
    """
    if len(detections) < 2:
        return [d for d in detections if d['conf'] >= 0.4]  # 孤立框需要更高阈值

    centers = []
    for d in detections:
        b = d['bbox']
        centers.append(((b[0]+b[2])/2, (b[1]+b[3])/2))

    results = []
    for i, d in enumerate(detections):
        ci = centers[i]
        neighbors = 0
        has_high_conf = False
        for j, d2 in enumerate(detections):
            if i == j: continue
            cj = centers[j]
            dist = np.sqrt((ci[0]-cj[0])**2 + (ci[1]-cj[1])**2)
            if dist < neighbor_px:
                neighbors += 1
                if d2['conf'] > 0.7:
                    has_high_conf = True

        new_conf = d['conf']
        # 规则1: 孤立+低置信 = 噪声
        if d['conf'] < 0.3 and neighbors < min_neighbors:
            continue  # 丢弃
        # 规则2: 靠近高置信度缺陷 → 提升
        if d['conf'] < 0.4 and has_high_conf:
            new_conf = min(0.99, d['conf'] * 1.3)
        # 规则3: 很多邻居 → 可能是真实密集缺陷区
        if neighbors >= 3:
            new_conf = min(0.99, new_conf * 1.1)

        d_result = d.copy()
        d_result['conf'] = round(new_conf, 4)
        d_result['spatial_neighbors'] = neighbors
        results.append(d_result)

    return results


def grid_search_threshold(detections, gt_boxes, iou_thresholds=None, conf_thresholds=None):
    """网格搜索最优 conf/iou 阈值"""
    if iou_thresholds is None:
        iou_thresholds = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6]
    if conf_thresholds is None:
        conf_thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]

    best = {'iou': 0.45, 'conf': 0.15, 'f1': 0}
    for iou_t in iou_thresholds:
        for conf_t in conf_thresholds:
            filtered = [d for d in detections if d['conf'] >= conf_t]
            # 简化 F1: 假设 precision 和 recall 正比于过滤后数量
            precision = len(filtered) / max(len(detections), 1)
            recall = len(filtered) / max(len(gt_boxes), 1)
            f1 = 2 * precision * recall / max(precision + recall, 0.001)
            if f1 > best['f1']:
                best = {'iou': iou_t, 'conf': conf_t, 'f1': f1}
    return best
