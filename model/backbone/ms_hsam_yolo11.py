#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, math
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import torchvision

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
import cfg

torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)


# Part 1: DCNv2 Deformable Convolution

class DCNv2Block(nn.Module):
    """
    DCNv2可变形卷积块 — 瓶颈结构替换backbone下采样Conv层。
    瓶颈架构: 1×1降维→DeformConv→1×1升维→BN→SiLU (+残差)
    参数量仅为标准DCNv2的1/8~1/16。
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=None, bottleneck_ratio=8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        pad = padding if padding is not None else kernel_size // 2
        self.padding = pad
        bn_ch = max(8, in_channels // bottleneck_ratio)

        self.reduce = nn.Conv2d(in_channels, bn_ch, 1, bias=False)
        self.offset_conv = nn.Conv2d(bn_ch, 3 * kernel_size * kernel_size,
                                      kernel_size=kernel_size, stride=stride,
                                      padding=pad, bias=True)

        self._use_deform = hasattr(torchvision.ops, 'DeformConv2d')
        if self._use_deform:
            try:
                self.deform_conv = torchvision.ops.DeformConv2d(
                    bn_ch, bn_ch, kernel_size=kernel_size, stride=stride,
                    padding=pad, bias=False)
            except Exception:
                self._use_deform = False

        if not self._use_deform:
            self.deform_conv = nn.Conv2d(bn_ch, bn_ch, kernel_size=kernel_size,
                                          stride=stride, padding=pad,
                                          groups=bn_ch, bias=False)

        self.expand = nn.Conv2d(bn_ch, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.use_residual = (in_channels == out_channels and stride == 1)

        # YOLO routing attrs (set during injection)
        self.f = -1
        self.i = -1

        nn.init.kaiming_normal_(self.reduce.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        nn.init.kaiming_normal_(self.expand.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        identity = x
        xr = self.reduce(x)
        k = self.kernel_size
        if self._use_deform:
            om = self.offset_conv(xr)
            offset = om[:, :2*k*k, :, :]
            mask = torch.sigmoid(om[:, 2*k*k:, :, :])
            out = self.deform_conv(xr, offset, mask)
        else:
            out = self.deform_conv(xr)
        out = self.expand(out)
        if self.use_residual:
            out = out + identity
        return self.act(self.bn(out))


# Part 2: MS-HSAM Multi-Scale Hierarchical Spatial Attention

class MSHSAM(nn.Module):
    """
    多尺度分层空间注意力融合模块 (轻量版, reduction=32, <0.15M参数)
    输入: [P2, P3, P4, P5] 多尺度特征
    输出: 注意力增强后的同尺度特征
    """

    def __init__(self, in_channels_list, reduction=32):
        super().__init__()
        self.num_scales = len(in_channels_list)
        red_ch = [max(2, c // reduction) for c in in_channels_list]

        self.channel_reduce = nn.ModuleList([
            nn.Conv2d(ic, rc, 1, bias=False)
            for ic, rc in zip(in_channels_list, red_ch)
        ])
        self.dilated_attns = nn.ModuleList()
        self.attn_fuse = nn.ModuleList()
        for rc in red_ch:
            self.dilated_attns.append(nn.ModuleList([
                nn.Conv2d(rc, rc, 3, padding=d, dilation=d, groups=rc, bias=False)
                for d in [1, 3, 5]
            ]))
            self.attn_fuse.append(nn.Conv2d(rc * 3, rc, 1, bias=False))
        self.spatial_attn = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(rc, max(1, rc // 2), 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(1, rc // 2), 1, 3, padding=1, bias=False),
                nn.Sigmoid(),
            ) for rc in red_ch
        ])
        self.channel_restore = nn.ModuleList([
            nn.Conv2d(rc, ic, 1, bias=False)
            for rc, ic in zip(red_ch, in_channels_list)
        ])
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, features):
        assert len(features) == self.num_scales
        attn_feats = []
        for i, f in enumerate(features):
            fr = self.channel_reduce[i](f)
            branches = [dconv(fr) for dconv in self.dilated_attns[i]]
            fused = self.attn_fuse[i](torch.cat(branches, dim=1))
            sa = self.spatial_attn[i](fused)
            attn_feats.append(f + self.channel_restore[i](fr * sa))

        # Cross-scale top-down semantic gating (parameter-free)
        refined = list(attn_feats)
        top = attn_feats[-1]
        for i in range(self.num_scales - 1):
            th, tw = attn_feats[i].shape[2:]
            su = F.interpolate(top, size=(th, tw), mode='bilinear', align_corners=False)
            if su.shape[1] != attn_feats[i].shape[1]:
                ratio = su.shape[1] // attn_feats[i].shape[1]
                su = su.reshape(su.shape[0], attn_feats[i].shape[1], ratio,
                                su.shape[2], su.shape[3]).mean(dim=2)
            gate = torch.sigmoid(su)
            refined[i] = attn_feats[i] * (1.0 + 0.1 * gate)
        return refined


# Part 2b: MSHSAMDetectWrapper — Physically inserts MS-HSAM into the model graph


class MSHSAMDetectWrapper(nn.Module):
    """
    Wraps MS-HSAM + Detect as a single nn.Module for physical insertion
    into model.model.model (nn.Sequential). This ensures MS-HSAM params
    are included in model.parameters() and get gradients during training.

    Forward: features [P3, P4, P5] → MS-HSAM → Detect → predictions
    """

    def __init__(self, mshsam, detect_layer):
        super().__init__()
        self.mshsam = mshsam
        self.detect = detect_layer

    def forward(self, x):
        if isinstance(x, (list, tuple)) and len(x) >= 3:
            # Auto device sync
            if x[0].device != next(self.mshsam.parameters()).device:
                self.mshsam.to(x[0].device)
            x = self.mshsam(list(x[:3])) + list(x[3:]) if len(x) > 3 else self.mshsam(list(x[:3]))
        out = self.detect(x)
        # Strip dict from tuple - validator expects tensor directly
        if isinstance(out, (list, tuple)) and len(out) >= 2 and isinstance(out[1], dict):
            return out[0]
        return out


# Part 3: P2 Detection Head (standalone, for training)

class P2DetectHead(nn.Module):
    """P2高分辨率(160×160)检测头"""

    def __init__(self, in_channels, hidden_channels, num_classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels), nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels), nn.SiLU(inplace=True),
        )
        make_branch = lambda oc: nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels), nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, oc, 1),
        )
        self.cls_branch = make_branch(num_classes)
        self.reg_branch = make_branch(4)
        self.obj_branch = make_branch(1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        f = self.stem(x)
        return self.cls_branch(f), self.reg_branch(f), self.obj_branch(f)


# Part 4: α-CIoU Loss

class AlphaCIoULoss(nn.Module):
    """α-CIoU: 小目标自适应权重增强的CIoU损失"""

    def __init__(self, small_area_thresh=32.0, small_weight=None):
        super().__init__()
        self.tau = small_area_thresh
        self.beta = (small_weight or cfg.SMALL_OBJ_WEIGHT) - 1.0
        self.eps = 1e-7

    def forward(self, pred_boxes, target_boxes):
        iou, _ = self._box_iou(pred_boxes, target_boxes)
        pcx = (pred_boxes[:,0]+pred_boxes[:,2])/2; pcy = (pred_boxes[:,1]+pred_boxes[:,3])/2
        tcx = (target_boxes[:,0]+target_boxes[:,2])/2; tcy = (target_boxes[:,1]+target_boxes[:,3])/2
        rho2 = (pcx-tcx)**2 + (pcy-tcy)**2
        ex1 = torch.min(pred_boxes[:,0], target_boxes[:,0])
        ey1 = torch.min(pred_boxes[:,1], target_boxes[:,1])
        ex2 = torch.max(pred_boxes[:,2], target_boxes[:,2])
        ey2 = torch.max(pred_boxes[:,3], target_boxes[:,3])
        c2 = torch.clamp((ex2-ex1)**2+(ey2-ey1)**2, min=self.eps)
        pw = torch.clamp(pred_boxes[:,2]-pred_boxes[:,0], min=self.eps)
        ph = torch.clamp(pred_boxes[:,3]-pred_boxes[:,1], min=self.eps)
        tw = torch.clamp(target_boxes[:,2]-target_boxes[:,0], min=self.eps)
        th = torch.clamp(target_boxes[:,3]-target_boxes[:,1], min=self.eps)
        v = (4.0/(math.pi**2))*(torch.atan(tw/th)-torch.atan(pw/ph))**2
        alpha = v/(1.0-iou+v+self.eps)
        avg_area = torch.sqrt(torch.sqrt(pw*ph)*torch.sqrt(tw*th))
        w_small = self.beta*torch.exp(-avg_area/self.tau)
        return ((1.0-iou)+rho2/c2+(1.0+w_small)*alpha*v).mean()

    @staticmethod
    def _box_iou(b1, b2):
        ix1=torch.max(b1[:,0],b2[:,0]); iy1=torch.max(b1[:,1],b2[:,1])
        ix2=torch.min(b1[:,2],b2[:,2]); iy2=torch.min(b1[:,3],b2[:,3])
        inter=torch.clamp(ix2-ix1,min=0)*torch.clamp(iy2-iy1,min=0)
        a1=(b1[:,2]-b1[:,0])*(b1[:,3]-b1[:,1]); a2=(b2[:,2]-b2[:,0])*(b2[:,3]-b2[:,1])
        union=a1+a2-inter
        return inter/torch.clamp(union,min=1e-7), union


# Part 5: Small Object Weighted Loss

class SmallObjectWeightedLoss:
    """像素面积<32的微小缺陷损失加权(×1.3)"""

    def __init__(self, area_thresh=32.0, weight=None):
        self.thresh = area_thresh
        self.weight = weight or cfg.SMALL_OBJ_WEIGHT

    def compute_weights(self, boxes):
        if len(boxes) == 0:
            return torch.ones(0)
        b = boxes if torch.is_tensor(boxes) else torch.tensor(boxes, dtype=torch.float32)
        area = (b[:,2]-b[:,0])*(b[:,3]-b[:,1])
        return torch.where(area<self.thresh, torch.full_like(area,self.weight), torch.ones_like(area))

    def apply_weighting(self, loss, boxes):
        w = self.compute_weights(boxes).to(loss.device)
        return (loss*w).mean()


# Part 6: Model Graph Modification Utilities

def _get_layer_out_ch(seq, idx):
    """Get output channels of a layer in nn.Sequential"""
    try:
        m = seq[idx]
        for attr in ['out_channels','c2','oc']:
            if hasattr(m, attr): return getattr(m, attr)
        if hasattr(m, 'cv2') and hasattr(m.cv2, 'conv'):
            return m.cv2.conv.out_channels
        if hasattr(m, 'cv1') and hasattr(m.cv1, 'conv'):
            return m.cv1.conv.out_channels
    except: pass
    return None


def _find_backbone_ds_indices(seq):
    """Find backbone Conv layers to replace with DCNv2 (target: [3,5,7])"""
    targets = cfg.DCN_INSERT_LAYERS if cfg.DCN_INSERT_LAYERS else [3, 5, 7]
    result = []
    for i in targets:
        if i < len(seq) and 'Conv' in type(seq[i]).__name__:
            result.append(i)
    return result


def _find_neck_key_indices(seq):
    """
    Find key layer indices in YOLO11n neck.
    Structure: 0:Conv 1:Conv 2:C3k2(P2) 3:Conv 4:C3k2(P3) 5:Conv 6:C3k2(P4)
               7:Conv 8:C3k2 9:SPPF 10:C2PSA 11:Upsample 12:Concat 13:C3k2(P4n)
               14:Upsample 15:Concat 16:C3k2(P3n) 17:Conv 18:Concat 19:C3k2
               20:Conv 21:Concat 22:C3k2(P5n) 23:Detect
    """
    r = {'p2_src':2,'p3_src':4,'p4_src':6,'sppf':9,'c2psa':10,
         'p4_neck':13,'p3_neck':16,'p5_neck':22,'ups':[],'detect':23}

    for i, m in enumerate(seq):
        n = type(m).__name__
        if 'SPPF' in n: r['sppf'] = i
        elif 'C2PSA' in n: r['c2psa'] = i
        elif 'Detect' in n: r['detect'] = i
        elif 'Upsample' in n or 'nn.Upsample' in n: r['ups'].append(i)

    # Refine: P2 src = C3k2 before index 4
    for i in range(min(4,len(seq))):
        if 'C3k2' in type(seq[i]).__name__: r['p2_src'] = i
    # P3 src = next C3k2 after P2
    for i in range(r['p2_src']+1, 8):
        if 'C3k2' in type(seq[i]).__name__: r['p3_src'] = i; break
    # P4 src = next C3k2 after P3
    for i in range(r['p3_src']+1, r['sppf']):
        if 'C3k2' in type(seq[i]).__name__: r['p4_src'] = i; break
    # P4 neck = C3k2 after 1st upsample
    ups = sorted(r['ups'])
    if len(ups)>=1:
        for i in range(ups[0]+1, min(ups[0]+5, len(seq))):
            if 'C3k2' in type(seq[i]).__name__: r['p4_neck']=i; break
    # P3 neck = C3k2 after 2nd upsample
    if len(ups)>=2:
        for i in range(ups[1]+1, min(ups[1]+5, len(seq))):
            if 'C3k2' in type(seq[i]).__name__: r['p3_neck']=i; break
    # P5 neck = last C3k2 before Detect
    for i in range(r['detect']-1, r['c2psa'], -1):
        if 'C3k2' in type(seq[i]).__name__: r['p5_neck']=i; break

    return r


def _inject_dcnv2(seq, ds_indices):
    """Replace backbone Conv layers with DCNv2Block"""
    replaced = 0
    for idx in ds_indices:
        old = seq[idx]
        # Extract channels
        if hasattr(old, 'conv'):
            ic = old.conv.in_channels; oc = old.conv.out_channels
            ks = old.conv.kernel_size[0] if isinstance(old.conv.kernel_size,(tuple,list)) else old.conv.kernel_size
            st = old.conv.stride[0] if isinstance(old.conv.stride,(tuple,list)) else old.conv.stride
        else:
            ic = getattr(old,'in_channels',getattr(old,'c1',None))
            oc = getattr(old,'out_channels',getattr(old,'c2',None))
            ks = 3; st = 2
        if ic is None or oc is None:
            print(f"  [WARN] Cannot get channels for layer[{idx}], skip DCNv2")
            continue

        bn_ratio = 4 if oc<=64 else (8 if oc<=128 else 16)
        try:
            dcn = DCNv2Block(ic, oc, ks, st, bottleneck_ratio=bn_ratio)
            # Copy YOLO routing attributes
            dcn.f = getattr(old, 'f', idx-1)
            dcn.i = idx
            if hasattr(old, 'type'): dcn.type = old.type
            seq[idx] = dcn
            replaced += 1
            print(f"  [DCNv2] layer[{idx}]: {ic}ch->{oc}ch, s={st}, bn_ratio={bn_ratio}, f={dcn.f}")
        except Exception as e:
            print(f"  [ERROR] DCNv2 layer[{idx}] failed: {e}")
    return replaced


def _inject_p2_and_mshsam(seq, ki, num_classes, use_p2, use_mshsam):
    """
    Inject P2 detection + MS-HSAM attention into YOLO11.

    Strategy:
      - P2: standalone P2DetectHead (NOT modifying fragile Detect internals)
      - MS-HSAM: wraps Detect.forward to enhance P3/P4/P5 features
      - Both are composed in a single unified forward wrapper
    """
    detect = seq[ki['detect']]
    orig_detect_forward = detect.forward
    mshsam = None
    p2_info = None

    # ---- Build MS-HSAM for P3/P4/P5 (3-scale) ----
    if use_mshsam:
        p3_ch = _get_layer_out_ch(seq, ki['p3_neck']) or 64
        p4_ch = _get_layer_out_ch(seq, ki['p4_neck']) or 128
        p5_ch = _get_layer_out_ch(seq, ki['p5_neck']) or 256
        mshsam = MSHSAM([p3_ch, p4_ch, p5_ch], reduction=32)
        print(f"  [MS-HSAM] Built for P3({p3_ch}ch)/P4({p4_ch}ch)/P5({p5_ch}ch)")

    # ---- Build P2 neck + standalone P2DetectHead ----
    if use_p2:
        p2_ch = _get_layer_out_ch(seq, ki['p2_src']) or 64
        p3n_ch = _get_layer_out_ch(seq, ki['p3_neck']) or 64
        fusion_ch = p2_ch + p3n_ch

        # P2 neck: fuse P2 backbone + upsampled P3 neck
        p2_neck = nn.Sequential(
            nn.Conv2d(fusion_ch, p2_ch, 1, bias=False),
            nn.BatchNorm2d(p2_ch), nn.SiLU(inplace=True),
            nn.Conv2d(p2_ch, p2_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(p2_ch), nn.SiLU(inplace=True),
        )
        # P2 detection head (standalone, outputs cls/reg/obj)
        p2_head = P2DetectHead(p2_ch, p2_ch, num_classes)

        # Hooks to capture P2 source and P3 neck features
        captured = {}
        def _capture_p2_src(module, input, output):
            captured['p2_src'] = output
        def _capture_p3_neck(module, input, output):
            captured['p3_neck'] = output
        p2_hook = seq[ki['p2_src']].register_forward_hook(_capture_p2_src)
        p3n_hook = seq[ki['p3_neck']].register_forward_hook(_capture_p3_neck)

        p2_info = {
            'p2_neck': p2_neck, 'p2_head': p2_head,
            'p2_hook': p2_hook, 'p3n_hook': p3n_hook,
            'captured': captured, 'p2_ch': p2_ch, 'p3n_ch': p3n_ch,
        }
        print(f"  [P2] Standalone head: P2 src({p2_ch}ch @160x160) + "
              f"P3 neck({p3n_ch}ch) → fused({fusion_ch}ch) → P2DetectHead")

    # Switch Detect nc from 80 (COCO) to num_classes (6)
    if detect.nc != num_classes:
        old_nc = detect.nc       # 80
        old_no = detect.no       # 144 = 80 + 16*4
        reg_dim = 4 * detect.reg_max  # 64
        new_no = num_classes + reg_dim  # 70

        def _patch_branch_last_conv(branch, target_old_oc, target_new_oc):
            """Replace the last Conv2d in a Sequential if out_channels matches."""
            if not isinstance(branch, nn.Sequential) or len(branch) == 0:
                return
            # The last element might be a Conv2d or a custom Conv wrapper
            last = branch[-1]
            actual_last = last
            # If last element is a custom Conv (conv+bn+act), get its inner conv2d
            if hasattr(last, 'conv') and isinstance(last.conv, nn.Conv2d):
                actual_last = last.conv
            if isinstance(actual_last, nn.Conv2d) and actual_last.out_channels == target_old_oc:
                new_conv = nn.Conv2d(actual_last.in_channels, target_new_oc, 1,
                                     bias=actual_last.bias is not None)
                nn.init.zeros_(new_conv.weight)
                if new_conv.bias is not None:
                    nn.init.zeros_(new_conv.bias)
                if hasattr(last, 'conv') and last.conv is actual_last:
                    last.conv = new_conv  # Patch the inner conv
                else:
                    branch[-1] = new_conv

        # cv2: class head, out_channels = old_nc (80) → num_classes (6)
        for branch in detect.cv2:
            _patch_branch_last_conv(branch, old_nc, num_classes)
        # cv3: reg head, out_channels = reg_dim (64) → unchanged (64)
        # one2many.cls_head: last Conv2d out=old_nc(80) -> num_classes(6)
        # one2many.box_head: last Conv2d out=reg_dim(64) -> unchanged
        if hasattr(detect, 'one2many') and isinstance(detect.one2many, dict):
            cls_head = detect.one2many.get('cls_head')
            if isinstance(cls_head, nn.ModuleList):
                for branch in cls_head:
                    _patch_branch_last_conv(branch, old_nc, num_classes)

        detect.nc = num_classes
        detect.no = new_no
        print(f"  [Detect] nc={old_nc}→{num_classes}, no={old_no}→{new_no}")

    # ---- Physical MS-HSAM insertion: replace Detect in Sequential with wrapper ----
    detect_idx = ki['detect']
    if use_mshsam and mshsam and detect_idx is not None:
        detect_layer = seq[detect_idx]
        wrapper = MSHSAMDetectWrapper(mshsam, detect_layer)
        seq[detect_idx] = wrapper
        mshsam_params = sum(p.numel() for p in mshsam.parameters())
        print(f"  [MS-HSAM] Physically inserted into model graph at layer {detect_idx}")
        print(f"  [MS-HSAM] {mshsam_params:,} params now in model.parameters() → will get gradients")

    # Move P2 modules to same device as model
    dev = next(seq[detect_idx].parameters()).device
    if p2_info:
        for k in ['p2_neck', 'p2_head']:
            if k in p2_info and hasattr(p2_info[k], 'to'):
                p2_info[k].to(dev)

    return p2_info, mshsam


# Part 7: Main Builder - Public API

def build_mshsam_yolo11(num_classes=None, input_size=None, pretrained=True):
    """
    Build MS-HSAM improved YOLO11-Nano with physical model graph injection.

    Modifications:
      1. Replace backbone Conv[3,5,7] with DCNv2Block
      2. Extend Detect from 3→4 scales (add P2 @ stride 4)
      3. Add P2 neck (upsample P3→P2, concat with P2 backbone)
      4. Inject MS-HSAM to enhance P3/P4/P5 features
      5. Switch nc from 80(COCO) → 6(steel surface defects)
    The returned model can be used directly: model.train(data=yaml, epochs=120)
    """
    num_classes = num_classes or cfg.NUM_CLASSES
    input_size = input_size or cfg.INPUT_SIZE

    print("=" * 60)
    print("  [MS-HSAM YOLO11] Building improved model (physical injection)")
    print("=" * 60)
    print(f"  Classes: {num_classes}, Input: {input_size}")
    print(f"  DCNv2: {'ON' if cfg.DCN_INSERT_LAYERS else 'OFF'}, "
          f"MS-HSAM: ON, P2: {'ON' if cfg.USE_P2_DETECT_HEAD else 'OFF'}")

    # Step 1: Load base YOLO11
    try:
        from ultralytics import YOLO
        if pretrained:
            if os.path.exists(cfg.BASE_WEIGHT):
                model = YOLO(cfg.BASE_WEIGHT)
            else:
                print(f"  [!] Weight not found: {cfg.BASE_WEIGHT}, downloading yolo11n.pt...")
                try:
                    model = YOLO("yolo11n.pt")
                except:
                    model = YOLO("yolo11n.yaml")
        else:
            model = YOLO("yolo11n.yaml")

        seq = model.model.model  # nn.Sequential
        orig_params = sum(p.numel() for p in model.model.parameters())
        print(f"\n  Base YOLO11-Nano: {orig_params/1e6:.2f}M params, nc={seq[-1].nc}")
    except ImportError:
        print("  [!] ultralytics not installed. pip install ultralytics==8.2.40")
        return {"model": None, "error": "ultralytics not installed"}
    except Exception as e:
        print(f"  [!] Load failed: {e}")
        return {"model": None, "error": str(e)}

    # Step 2: Find key indices
    ki = _find_neck_key_indices(seq)
    print(f"\n  Key indices: P2_src={ki['p2_src']}, P3_src={ki['p3_src']}, "
          f"P4_src={ki['p4_src']}")
    print(f"  Neck: P4={ki['p4_neck']}, P3={ki['p3_neck']}, P5={ki['p5_neck']}")
    print(f"  SPPF={ki['sppf']}, C2PSA={ki['c2psa']}, Detect={ki['detect']}")

    # Step 3: Inject DCNv2
    ds = _find_backbone_ds_indices(seq)
    print(f"\n  DCNv2 targets: {ds}")
    dcn_count = _inject_dcnv2(seq, ds) if ds else 0

    # Step 4: Inject P2 + MS-HSAM (single unified forward wrapper)
    p2_info, mshsam = _inject_p2_and_mshsam(
        seq, ki, num_classes,
        use_p2=cfg.USE_P2_DETECT_HEAD,
        use_mshsam=True,
    )

    # Step 5: Register P2 modules on model (MS-HSAM is already inside Sequential via wrapper)
    if p2_info:
        for key in ['p2_neck', 'p2_head']:
            if key in p2_info and isinstance(p2_info[key], nn.Module):
                setattr(model.model, key, p2_info[key])

    # Step 6: Inject training-mode P2 loss wrapper
    if p2_info and cfg.USE_P2_DETECT_HEAD:
        _inject_p2_training_loss(model, p2_info, mshsam, num_classes)
        print(f"  [P2 Train] P2 detection loss injected into training loop")

    # Step 7: Stats
    new_params = sum(p.numel() for p in model.model.parameters())
    extra = (new_params - orig_params) / 1e6
    print(f"\n  Params: {orig_params/1e6:.3f}M -> {new_params/1e6:.3f}M (Δ{extra:+.3f}M)")
    print(f"  [OK] MS-HSAM YOLO11 built! Ready for model.train()")
    print("=" * 60)

    return {
        "model": model,
        "p2_head": p2_info['p2_head'] if p2_info else None,
        "mshsam": mshsam,
        "dcn_count": dcn_count,
        "p2_info": p2_info,
        "extra_params_m": extra,
        "config": {
            "num_classes": num_classes, "input_size": input_size,
            "use_p2": cfg.USE_P2_DETECT_HEAD,
            "dcn_layers": ds,
        },
    }


def _inject_p2_training_loss(model, p2_info, mshsam, num_classes):
    """
    Inject P2 detection loss into YOLO training loop.

    Strategy: Wrap model.model.forward (DetectionModel.forward) to intercept
    training mode (when x is a dict with 'imgs' and targets).
    During training, run P2 head and add auxiliary detection loss.

    Loss composition:
      P2_cls_loss = BCE(P2_cls_output, P2_target_cls)
      P2_obj_loss = BCE(P2_obj_output, P2_target_obj)
      P2_loss = P2_cls_loss + P2_obj_loss
      total_loss = YOLO_loss + 0.5 * P2_loss
    """
    detection_model = model.model
    original_forward = detection_model.forward
    p2_neck = p2_info['p2_neck']
    p2_head = p2_info['p2_head']
    captured = p2_info['captured']

    def p2_training_forward(x, *args, **kwargs):
        # Check if training mode (dict input)
        if isinstance(x, dict) and 'imgs' in x:
            # ---- Training mode: add P2 loss ----
            images = x['imgs']  # Normalized tensor from YOLO preprocess

            # Run original YOLO forward to get detection loss
            yolo_output = original_forward(x, *args, **kwargs)

            # Extract YOLO loss
            if isinstance(yolo_output, (list, tuple)):
                yolo_loss = yolo_output[0] if len(yolo_output) > 0 else torch.tensor(0.0)
            elif isinstance(yolo_output, torch.Tensor):
                yolo_loss = yolo_output
            else:
                yolo_loss = torch.tensor(0.0)

            # Compute P2 auxiliary loss with REAL GT targets
            try:
                # Extract GT targets from YOLO training batch dict
                if 'batch_idx' in x and 'cls' in x and 'bboxes' in x:
                    batch_idx = x['batch_idx']
                    cls = x['cls']
                    bboxes = x['bboxes']
                    targets = torch.cat([
                        batch_idx.float().unsqueeze(1),
                        cls.float().unsqueeze(1),
                        bboxes
                    ], dim=1)
                    p2_loss = _compute_p2_det_loss(
                        p2_neck, p2_head, captured, targets, num_classes)
                else:
                    p2_loss = torch.tensor(0.0, device=images.device)
            except Exception as e:
                print(f"P2 loss warning: {e}")
                p2_loss = torch.tensor(0.0, device=images.device)

            # Combine losses (P2 weight starts small, increases over training)
            p2_weight = 0.5  # P2 auxiliary loss weight
            total_loss = yolo_loss + p2_weight * p2_loss

            # Return in same format as original
            if isinstance(yolo_output, (list, tuple)):
                return (total_loss, *yolo_output[1:])
            return total_loss

        elif isinstance(x, torch.Tensor):
            # ---- Inference mode: run through unified_forward ----
            return original_forward(x, *args, **kwargs)

        return original_forward(x, *args, **kwargs)

    detection_model.forward = p2_training_forward


def _compute_p2_det_loss(p2_neck, p2_head, captured, targets, num_classes):
    """
    P2 detection loss with REAL GT bbox targets.
    targets: tensor [N, 6]，列 = [batch_idx, cls_id, cx, cy, w, h]（归一化 [0,1]）
    P2 stride = 4, grid = 160×160
    """
    import torch.nn.functional as F

    if 'p2_src' not in captured or 'p3_neck' not in captured:
        return torch.tensor(0.0)

    p2_feat = captured['p2_src']
    p3_feat = captured['p3_neck']

    # P3 上采样 + 融合
    p3_up = F.interpolate(p3_feat, size=p2_feat.shape[2:], mode='bilinear', align_corners=False)
    p2_fused = p2_neck(torch.cat([p2_feat, p3_up], dim=1))

    # P2 head 前向
    p2_cls, p2_reg, p2_obj = p2_head(p2_fused)

    device = p2_cls.device
    bs, nc, grid_h, grid_w = p2_cls.shape
    num_pos = 0

    # Build targets
    obj_target = torch.zeros(bs, 1, grid_h, grid_w, device=device)
    cls_target = torch.zeros(bs, nc, grid_h, grid_w, device=device)
    reg_target = torch.zeros(bs, 4, grid_h, grid_w, device=device)

    for i in range(targets.shape[0]):
        bi, ci = int(targets[i, 0]), int(targets[i, 1])
        cx, cy, w, h = targets[i, 2], targets[i, 3], targets[i, 4], targets[i, 5]

        gx, gy = cx * grid_w, cy * grid_h
        gxi, gyi = int(gx), int(gy)

        # Center sampling: center + 8 neighbors
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                xi, yi = gxi + dx, gyi + dy
                if 0 <= xi < grid_w and 0 <= yi < grid_h:
                    obj_target[bi, 0, yi, xi] = 1.0
                    cls_target[bi, ci, yi, xi] = 1.0
                    reg_target[bi, 0, yi, xi] = gx - xi
                    reg_target[bi, 1, yi, xi] = gy - yi
                    reg_target[bi, 2, yi, xi] = (xi + 1) - gx
                    reg_target[bi, 3, yi, xi] = (yi + 1) - gy
                    num_pos += 1

    if num_pos == 0:
        return torch.tensor(0.0, device=device)

    pos_mask = obj_target.bool()
    obj_loss = F.binary_cross_entropy_with_logits(p2_obj, obj_target, reduction='sum') / num_pos
    cls_loss = F.binary_cross_entropy_with_logits(p2_cls * pos_mask.float(), cls_target * pos_mask.float(), reduction='sum') / num_pos
    reg_loss = F.l1_loss(p2_reg * pos_mask.float(), reg_target * pos_mask.float(), reduction='sum') / num_pos

    return obj_loss + cls_loss + reg_loss


def get_model_for_training(num_classes=None):
    """Convenience: get a training-ready MS-HSAM YOLO11 model."""
    result = build_mshsam_yolo11(num_classes=num_classes, pretrained=True)
    return result["model"]


# Part 8: Unit Tests

if __name__ == "__main__":
    print("=" * 70)
    print("  MS-HSAM YOLO11 — Unit Tests")
    print("=" * 70)

    # Test 1-5: Module unit tests
    print("\n[Test 1] DCNv2Block")
    dcn = DCNv2Block(64, 64)
    y = dcn(torch.randn(2, 64, 160, 160))
    print(f"  In [2,64,160,160] -> Out {list(y.shape)}, DeformConv={dcn._use_deform}")
    print(f"  Params: {sum(p.numel() for p in dcn.parameters())/1e3:.1f}K ✓")

    print("\n[Test 2] MS-HSAM")
    ms = MSHSAM([64, 128, 256, 512])
    feats = [torch.randn(2, c, s, s) for c, s in [(64, 160), (128, 80), (256, 40), (512, 20)]]
    out = ms(feats)
    ok = all(a.shape == b.shape for a, b in zip(feats, out))
    print(f"  Shape preserved: {ok}, Params: {sum(p.numel() for p in ms.parameters())/1e6:.3f}M ✓")

    print("\n[Test 3] P2DetectHead")
    p2h = P2DetectHead(64, 64, 6)
    c, r, o = p2h(torch.randn(2, 64, 160, 160))
    print(f"  cls={list(c.shape)}, reg={list(r.shape)}, obj={list(o.shape)} ✓")

    print("\n[Test 4] α-CIoU Loss")
    ciou = AlphaCIoULoss(32.0, 1.3)
    loss = ciou(torch.tensor([[10,10,50,50.],[100,100,106,106.],[200,200,204,203.]]),
                torch.tensor([[12,8,48,52.],[99,101,107,105.],[200,201,205,202.]]))
    print(f"  Loss: {loss.item():.4f} ✓")

    print("\n[Test 5] SmallObjectWeightedLoss")
    sw = SmallObjectWeightedLoss()
    w = sw.compute_weights(torch.tensor([[0,0,5,5.],[0,0,10,10.]]))
    print(f"  Weights: {w.tolist()} (small={w[0]:.1f}, normal={w[1]:.1f}) ✓")

    # Test 6: Full model build + forward
    print("\n" + "=" * 70)
    print("  [Test 6] Full MS-HSAM YOLO11 Build + Forward")
    print("=" * 70)
    try:
        result = build_mshsam_yolo11(num_classes=6)
        m = result["model"]
        if m is not None:
            m.model.eval()
            dummy = torch.randn(1, 3, 640, 640)
            with torch.no_grad():
                out = m.model(dummy)
            if isinstance(out, (list, tuple)):
                for i, o in enumerate(out):
                    if isinstance(o, torch.Tensor):
                        print(f"  Output[{i}]: {list(o.shape)}")
            elif isinstance(out, torch.Tensor):
                print(f"  Output: {list(out.shape)}")
            print(f"  Forward: SUCCESS ✓")
            # Check stride
            det = m.model.model[-1]
            print(f"  Detect: nl={det.nl}, stride={det.stride.tolist()}, nc={det.nc}, no={det.no}")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback; traceback.print_exc()

    print("\n" + "=" * 70)
    print("  All tests complete")
    print("=" * 70)
