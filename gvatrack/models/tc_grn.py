"""Target-Conditioned Global Re-Identification Network (TC-GRN, Section 3.1).

Operates on top of the frozen 8-layer MixFormerV2-B backbone (tapping blocks 2, 5, 7)
with 8.17M trainable parameters organized into three stages:
  1. Dual-Template Prototype Gating (DPG, Eq. 1): channel-wise gated fusion of
     center-pooled initial template (z0) and online template (zu) prototypes.
  2. Spatial Prior Matching & Gated Detail Enhancement (Eq. 2–3): learnable-temperature
     spatial cosine similarity prior, Local Contrast Residual (LCR, 3x3 & 7x7) + 3-stage
     2x Space-to-Depth (SPD) detail branch, and residual-preserving gate (0.25 + 0.75*sigmoid).
  3. FiLM-Modulated 4-Scale Pyramid (P2–P5, strides 4/8/16/32), lightweight PANet neck,
     decoupled DFL detection head, and Top-K NMS decoding.

Training loss combines Task-Aligned classification loss, CIoU box loss, DFL loss,
Top-16 OHEM hard-negative mining, and auxiliary spatial similarity loss, optimized
with Model EMA (decay=0.999) over trainable modules only.

Note: Submodule attribute names (`fpn`, `neck`, `detect`, `proto_gate`, `sim_s`, etc.)
preserve exact state_dict key compatibility with locked GVATrack checkpoints.
"""

import copy
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gvatrack.backbone.mv2_adapter import extract_conditioned_vit_features


# ---------------------------------------------------------------------------
# Building Blocks (SPD-Conv, C3k2, SPPF, PANet, Decoupled DFL Head)
# ---------------------------------------------------------------------------

def _make_norm_act(channels: int):
    return nn.BatchNorm2d(channels, eps=1e-3, momentum=0.03), nn.SiLU(inplace=True)


class ConvBNSiLU(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 1, s: int = 1, p: Optional[int] = None, g: int = 1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, groups=g, bias=False)
        self.bn, self.act = _make_norm_act(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SPDConv(nn.Module):
    """Lossless 2x Space-to-Depth rearrangement followed by stride-1 3x3 convolution."""

    def __init__(self, c_in: int, c_out: int, k: int = 3):
        super().__init__()
        self.conv = ConvBNSiLU(c_in * 4, c_out, k=k, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_spd = torch.cat(
            [
                x[..., 0::2, 0::2],
                x[..., 1::2, 0::2],
                x[..., 0::2, 1::2],
                x[..., 1::2, 1::2],
            ],
            dim=1,
        )
        return self.conv(x_spd)


class Bottleneck(nn.Module):
    def __init__(self, c1: int, c2: int, shortcut: bool = True, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = ConvBNSiLU(c1, c_, 3, 1)
        self.cv2 = ConvBNSiLU(c_, c2, 3, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv2(self.cv1(x))
        return x + out if self.add else out


class C3k2(nn.Module):
    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5, shortcut: bool = True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = ConvBNSiLU(c1, 2 * self.c, 1, 1)
        self.cv2 = ConvBNSiLU((2 + n) * self.c, c2, 1, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut=shortcut, e=1.0 if c3k else 0.5)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, dim=1))


class SPPF(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = ConvBNSiLU(c1, c_, 1, 1)
        self.cv2 = ConvBNSiLU(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat((x, y1, y2, y3), dim=1))


class TCGRNPyramidAdapter(nn.Module):
    """DPG + Spatial Prior + LCR/SPD Detail Branch + FiLM Multi-Scale Pyramid (Section 3.1)."""

    def __init__(
        self,
        vit_dim: int = 768,
        ch: Tuple[int, int, int] = (128, 192, 256),
        enable_p2: bool = True,
        tap_blocks: Tuple[int, int, int] = (2, 5, 7),
    ):
        super().__init__()
        c3, c4, c5 = ch
        self.enable_p2 = bool(enable_p2)
        self.tap_blocks = tuple(int(x) for x in tap_blocks)
        if len(self.tap_blocks) != 3:
            raise ValueError(f"Expected 3 tapped ViT blocks, got {self.tap_blocks}")
        sim_dim = 128

        # Stage 1: Dual-Template Prototype Gating (DPG, Eq. 1)
        self.proto_gate = nn.Sequential(
            nn.Linear(vit_dim * 2, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, vit_dim),
            nn.Sigmoid(),
        )

        # Stage 2a: Learnable-temperature spatial cosine similarity prior (Eq. 2)
        self.sim_s = nn.Conv2d(vit_dim, sim_dim, kernel_size=1, bias=False)
        self.sim_t = nn.Conv2d(vit_dim, sim_dim, kernel_size=1, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.sim_bias = nn.Parameter(torch.tensor(-2.0))

        # Stage 2b: LCR (3x3 & 7x7 local contrast residuals) + 3-stage 2x SPD detail stem
        self.spd1 = SPDConv(9, 32, k=3)    # stride 2 (256x320)
        self.spd2 = SPDConv(32, 64, k=3)   # stride 4 (128x160) -> P2 detail
        self.spd3 = SPDConv(64, 64, k=3)   # stride 8 (64x80)   -> P3 detail

        self.up_f3 = nn.Sequential(
            nn.ConvTranspose2d(vit_dim, c3, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(c3, eps=1e-3, momentum=0.03),
            nn.SiLU(inplace=True),
        )
        self.up_f11 = nn.Sequential(
            nn.ConvTranspose2d(vit_dim, c3, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(c3, eps=1e-3, momentum=0.03),
            nn.SiLU(inplace=True),
        )
        # Residual-preserving detail gate: 0.25 + 0.75 * sigmoid(...) (Eq. 3)
        self.p3_gate = nn.Sequential(
            ConvBNSiLU(c3 + 1, 64, 1, 1),
            nn.Conv2d(64, 64, 1),
            nn.Sigmoid(),
        )
        self.p3_fuse = ConvBNSiLU(c3 + c3 + 64 + 1, c3, 3, 1)

        if self.enable_p2:
            c2 = 96
            self.p2_up = nn.Sequential(
                nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2, bias=False),
                nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03),
                nn.SiLU(inplace=True),
            )
            self.p2_gate = nn.Sequential(
                ConvBNSiLU(c2 + 1, 64, 1, 1),
                nn.Conv2d(64, 64, 1),
                nn.Sigmoid(),
            )
            self.p2_fuse = ConvBNSiLU(c2 + 64 + 1, c2, 3, 1)
            self.film_p2 = nn.Linear(vit_dim, c2 * 2)
            nn.init.zeros_(self.film_p2.weight)
            nn.init.zeros_(self.film_p2.bias)

        self.p4_proj = nn.Sequential(
            ConvBNSiLU(vit_dim * 2 + 1, c4, 1, 1),
            ConvBNSiLU(c4, c4, 3, 1),
        )
        self.p5_proj = nn.Sequential(
            ConvBNSiLU(vit_dim + 1, c5, 3, 2),
            SPPF(c5, c5, k=5),
        )

        # Stage 3: FiLM channel-wise conditioning initialized to identity
        self.film_p3 = nn.Linear(vit_dim, c3 * 2)
        self.film_p4 = nn.Linear(vit_dim, c4 * 2)
        self.film_p5 = nn.Linear(vit_dim, c5 * 2)
        for lin in (self.film_p3, self.film_p4, self.film_p5):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    @staticmethod
    def _apply_film(feat: torch.Tensor, z_vec: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
        gb = linear(z_vec)
        gamma, beta = gb.chunk(2, dim=-1)
        scale = 1.0 + torch.tanh(gamma)[:, :, None, None]
        shift = beta[:, :, None, None]
        return feat * scale + shift

    def forward(self, vit_out: Dict[str, object], full_image: torch.Tensor):
        layers = vit_out["layers"]
        f_early = layers[self.tap_blocks[0]]
        f_mid = layers[self.tap_blocks[1]]
        f_deep = layers[self.tap_blocks[2]]

        z0_p = vit_out["z0_proto"]
        zu_p = vit_out["zu_proto"]
        z0_v = z0_p.flatten(1)
        zu_v = zu_p.flatten(1)
        alpha = self.proto_gate(torch.cat([z0_v, zu_v], dim=1))[:, :, None, None]
        z_proto = alpha * z0_p + (1.0 - alpha) * zu_p

        s_emb = F.normalize(self.sim_s(f_deep), dim=1, eps=1e-6)
        t_emb = F.normalize(self.sim_t(z_proto), dim=1, eps=1e-6)
        sim_cos = (s_emb * t_emb).sum(dim=1, keepdim=True)
        scale = self.logit_scale.exp().clamp(max=20.0)
        sim_logits_p4 = scale * sim_cos + self.sim_bias
        sim_p4_feat = (scale * sim_cos) / 10.0
        sim_p3_feat = F.interpolate(sim_p4_feat, scale_factor=2.0, mode="bilinear", align_corners=False)

        c3_diff = full_image - F.avg_pool2d(full_image, kernel_size=3, stride=1, padding=1)
        c7_diff = full_image - F.avg_pool2d(full_image, kernel_size=7, stride=1, padding=3)
        lcr_in = torch.cat([full_image, c3_diff, c7_diff], dim=1)
        s2 = self.spd1(lcr_in)
        s4 = self.spd2(s2)
        s8 = self.spd3(s4)

        u_early = self.up_f3(f_early)
        u_deep = self.up_f11(f_deep)
        stem_p3 = s8 * (0.25 + 0.75 * self.p3_gate(torch.cat([u_deep, sim_p3_feat], dim=1)))
        p3 = self.p3_fuse(torch.cat([u_early, u_deep, stem_p3, sim_p3_feat], dim=1))

        p4 = self.p4_proj(torch.cat([f_mid, f_deep, sim_p4_feat], dim=1))
        p5 = self.p5_proj(torch.cat([f_deep, sim_p4_feat], dim=1))

        z_vec = z_proto.flatten(1)
        p3 = self._apply_film(p3, z_vec, self.film_p3)
        p4 = self._apply_film(p4, z_vec, self.film_p4)
        p5 = self._apply_film(p5, z_vec, self.film_p5)

        if self.enable_p2:
            sim_p2_feat = F.interpolate(sim_p4_feat, scale_factor=4.0, mode="bilinear", align_corners=False)
            u_p2 = self.p2_up(p3)
            stem_p2 = s4 * (0.25 + 0.75 * self.p2_gate(torch.cat([u_p2, sim_p2_feat], dim=1)))
            p2 = self._apply_film(
                self.p2_fuse(torch.cat([u_p2, stem_p2, sim_p2_feat], dim=1)),
                z_vec,
                self.film_p2,
            )
            return (p2, p3, p4, p5), sim_logits_p4

        return (p3, p4, p5), sim_logits_p4


class PANetNeck(nn.Module):
    """Lightweight Path Aggregation Network (PANet) for 4-scale (P2–P5) or 3-scale (P3–P5)."""

    def __init__(self, ch: Tuple[int, ...]):
        super().__init__()
        self.n_scales = len(ch)
        if self.n_scales == 3:
            c3, c4, c5 = ch
            self.reduce_p5 = ConvBNSiLU(c5, c4, 1, 1)
            self.td_p4 = C3k2(c4 + c4, c4, n=1, c3k=False)
            self.reduce_p4 = ConvBNSiLU(c4, c3, 1, 1)
            self.td_p3 = C3k2(c3 + c3, c3, n=1, c3k=False)
            self.down_p3 = ConvBNSiLU(c3, c3, 3, 2)
            self.bu_p4 = C3k2(c3 + c4, c4, n=1, c3k=False)
            self.down_p4 = ConvBNSiLU(c4, c4, 3, 2)
            self.bu_p5 = C3k2(c4 + c5, c5, n=1, c3k=True)
        elif self.n_scales == 4:
            c2, c3, c4, c5 = ch
            self.reduce_p5 = ConvBNSiLU(c5, c4, 1, 1)
            self.td_p4 = C3k2(c4 + c4, c4, n=1, c3k=False)
            self.reduce_p4 = ConvBNSiLU(c4, c3, 1, 1)
            self.td_p3 = C3k2(c3 + c3, c3, n=1, c3k=False)
            self.reduce_p3 = ConvBNSiLU(c3, c2, 1, 1)
            self.td_p2 = C3k2(c2 + c2, c2, n=1, c3k=False)
            self.down_p2 = ConvBNSiLU(c2, c2, 3, 2)
            self.bu_p3 = C3k2(c2 + c3, c3, n=1, c3k=False)
            self.down_p3 = ConvBNSiLU(c3, c3, 3, 2)
            self.bu_p4 = C3k2(c3 + c4, c4, n=1, c3k=False)
            self.down_p4 = ConvBNSiLU(c4, c4, 3, 2)
            self.bu_p5 = C3k2(c4 + c5, c5, n=1, c3k=True)
        else:
            raise ValueError(f"Unsupported scale count: {self.n_scales}")

    def forward(self, feats):
        if self.n_scales == 3:
            p3, p4, p5 = feats
            n4 = self.td_p4(torch.cat([F.interpolate(self.reduce_p5(p5), size=p4.shape[-2:], mode="nearest"), p4], dim=1))
            out_p3 = self.td_p3(torch.cat([F.interpolate(self.reduce_p4(n4), size=p3.shape[-2:], mode="nearest"), p3], dim=1))
            out_p4 = self.bu_p4(torch.cat([self.down_p3(out_p3), n4], dim=1))
            out_p5 = self.bu_p5(torch.cat([self.down_p4(out_p4), p5], dim=1))
            return out_p3, out_p4, out_p5
        p2, p3, p4, p5 = feats
        n4 = self.td_p4(torch.cat([F.interpolate(self.reduce_p5(p5), size=p4.shape[-2:], mode="nearest"), p4], dim=1))
        n3 = self.td_p3(torch.cat([F.interpolate(self.reduce_p4(n4), size=p3.shape[-2:], mode="nearest"), p3], dim=1))
        out_p2 = self.td_p2(torch.cat([F.interpolate(self.reduce_p3(n3), size=p2.shape[-2:], mode="nearest"), p2], dim=1))
        out_p3 = self.bu_p3(torch.cat([self.down_p2(out_p2), n3], dim=1))
        out_p4 = self.bu_p4(torch.cat([self.down_p3(out_p3), n4], dim=1))
        out_p5 = self.bu_p5(torch.cat([self.down_p4(out_p4), p5], dim=1))
        return out_p2, out_p3, out_p4, out_p5


class DFL(nn.Module):
    def __init__(self, reg_max: int = 16):
        super().__init__()
        self.reg_max = reg_max
        self.conv = nn.Conv2d(reg_max, 1, 1, bias=False).requires_grad_(False)
        self.conv.weight.data[:] = torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, A = x.shape
        return self.conv(x.view(B, 4, self.reg_max, A).transpose(2, 1).softmax(1)).view(B, 4, A)


class DecoupledDetectHead(nn.Module):
    """Single-class decoupled DFL detection head."""

    def __init__(self, ch: Tuple[int, ...], reg_max: int = 16, strides: Tuple[int, ...] = (4, 8, 16, 32)):
        super().__init__()
        self.nc = 1
        self.reg_max = reg_max
        self.strides = strides
        c2 = max(16, ch[0] // 4, reg_max * 4)
        c3 = max(ch[0], min(self.nc, 100))

        self.cv2 = nn.ModuleList(
            nn.Sequential(ConvBNSiLU(x, c2, 3), ConvBNSiLU(c2, c2, 3), nn.Conv2d(c2, 4 * reg_max, 1))
            for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(ConvBNSiLU(x, x, 3, g=x), ConvBNSiLU(x, c3, 1)),
                nn.Sequential(ConvBNSiLU(c3, c3, 3, g=c3), ConvBNSiLU(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        self.dfl = DFL(reg_max)
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        for cls_branch in self.cv3:
            nn.init.constant_(cls_branch[-1].bias, prior_bias)

    def make_anchors(self, feats: List[torch.Tensor], offset: float = 0.5):
        anchor_points, stride_tensors = [], []
        dtype, device = feats[0].dtype, feats[0].device
        for feat, stride in zip(feats, self.strides):
            _, _, h, w = feat.shape
            sx = torch.arange(w, device=device, dtype=dtype) + offset
            sy = torch.arange(h, device=device, dtype=dtype) + offset
            gy, gx = torch.meshgrid(sy, sx, indexing="ij")
            anchor_points.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2) * stride)
            stride_tensors.append(torch.full((h * w, 1), float(stride), dtype=dtype, device=device))
        return torch.cat(anchor_points, dim=0), torch.cat(stride_tensors, dim=0)

    def forward(self, feats):
        box_outs, cls_outs = [], []
        B = feats[0].shape[0]
        for i, feat in enumerate(feats):
            box_outs.append(self.cv2[i](feat).reshape(B, 4 * self.reg_max, -1))
            cls_outs.append(self.cv3[i](feat).reshape(B, self.nc, -1))
        pred_dist = torch.cat(box_outs, dim=-1).transpose(1, 2)
        pred_scores = torch.cat(cls_outs, dim=-1).transpose(1, 2)
        anchors, strides = self.make_anchors(feats)
        ltrb_strides = self.dfl(pred_dist.transpose(1, 2)).transpose(1, 2)
        ltrb_px = ltrb_strides * strides[None, :, :]
        lt, rb = ltrb_px.split((2, 2), dim=-1)
        pred_boxes = torch.cat((anchors[None, :, :] - lt, anchors[None, :, :] + rb), dim=-1)
        return {
            "pred_dist": pred_dist,
            "pred_scores": pred_scores,
            "pred_boxes": pred_boxes,
            "anchors": anchors,
            "strides": strides,
        }


class TCGRNDetector(nn.Module):
    """Complete Target-Conditioned Global Re-Identification Network (TC-GRN, Section 3.1)."""

    def __init__(
        self,
        backbone: nn.Module,
        ch: Tuple[int, int, int] = (128, 192, 256),
        reg_max: int = 16,
        enable_p2: bool = True,
        tap_blocks: Tuple[int, int, int] = (2, 5, 7),
    ):
        super().__init__()
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.enable_p2 = bool(enable_p2)
        self.tap_blocks = tuple(int(x) for x in tap_blocks)
        if enable_p2 and len(ch) == 4:
            ch = tuple(ch[1:])
        vit_dim = int(getattr(backbone, "embed_dim", 768))
        self.fpn = TCGRNPyramidAdapter(
            vit_dim=vit_dim,
            ch=ch,
            enable_p2=enable_p2,
            tap_blocks=self.tap_blocks,
        )
        neck_ch = (96, *ch) if enable_p2 else ch
        strides = (4, 8, 16, 32) if enable_p2 else (8, 16, 32)
        self.neck = PANetNeck(ch=neck_ch)
        self.detect = DecoupledDetectHead(ch=neck_ch, reg_max=reg_max, strides=strides)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def trainable_parameter_count(self) -> int:
        return sum(
            sum(p.numel() for p in mod.parameters())
            for mod in (self.fpn, self.neck, self.detect)
        )

    def forward(
        self,
        template: torch.Tensor,
        full_image: torch.Tensor,
        online_template: Optional[torch.Tensor] = None,
    ):
        with torch.no_grad():
            vit_out = extract_conditioned_vit_features(
                self.backbone,
                template,
                full_image,
                online_template=online_template,
                tap_blocks=self.tap_blocks,
            )
        fpn_feats, sim_logits_p4 = self.fpn(vit_out, full_image)
        neck_feats = self.neck(fpn_feats)
        out = self.detect(neck_feats)
        out["sim_logits_p4"] = sim_logits_p4
        return out


class TCGRNEMA:
    """Exponential Moving Average strictly over trainable TC-GRN modules (fpn, neck, detect)."""

    def __init__(self, detector: TCGRNDetector, decay: float = 0.999):
        self.decay = decay
        self.updates = 0
        self.ema_fpn = copy.deepcopy(detector.fpn).eval()
        self.ema_neck = copy.deepcopy(detector.neck).eval()
        self.ema_detect = copy.deepcopy(detector.detect).eval()
        for mod in (self.ema_fpn, self.ema_neck, self.ema_detect):
            mod.requires_grad_(False)

    @torch.no_grad()
    def update(self, detector: TCGRNDetector):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 1500.0))
        for ema_m, src_m in (
            (self.ema_fpn, detector.fpn),
            (self.ema_neck, detector.neck),
            (self.ema_detect, detector.detect),
        ):
            ema_sd = ema_m.state_dict()
            src_sd = src_m.state_dict()
            for k, v in ema_sd.items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(src_sd[k].detach(), alpha=1.0 - d)
                else:
                    v.copy_(src_sd[k])

    def copy_to(self, detector: TCGRNDetector):
        detector.fpn.load_state_dict(self.ema_fpn.state_dict(), strict=True)
        detector.neck.load_state_dict(self.ema_neck.state_dict(), strict=True)
        detector.detect.load_state_dict(self.ema_detect.state_dict(), strict=True)

    def state_dict(self):
        sd = {}
        for prefix, mod in (("fpn.", self.ema_fpn), ("neck.", self.ema_neck), ("detect.", self.ema_detect)):
            for k, v in mod.state_dict().items():
                sd[prefix + k] = v.cpu()
        return sd


# ---------------------------------------------------------------------------
# Losses, Assignment, NMS Decoding, and Checkpoint Utilities
# ---------------------------------------------------------------------------

def box_iou_pairwise(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    ix1 = torch.maximum(box1[..., 0], box2[..., 0])
    iy1 = torch.maximum(box1[..., 1], box2[..., 1])
    ix2 = torch.minimum(box1[..., 2], box2[..., 2])
    iy2 = torch.minimum(box1[..., 3], box2[..., 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    a1 = (box1[..., 2] - box1[..., 0]).clamp(min=0.0) * (box1[..., 3] - box1[..., 1]).clamp(min=0.0)
    a2 = (box2[..., 2] - box2[..., 0]).clamp(min=0.0) * (box2[..., 3] - box2[..., 1]).clamp(min=0.0)
    return inter / (a1 + a2 - inter + eps)


def box_ciou_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    px1, py1, px2, py2 = pred.unbind(-1)
    gx1, gy1, gx2, gy2 = target.unbind(-1)
    pw, ph = (px2 - px1).clamp(min=eps), (py2 - py1).clamp(min=eps)
    gw, gh = (gx2 - gx1).clamp(min=eps), (gy2 - gy1).clamp(min=eps)

    ix1, iy1 = torch.maximum(px1, gx1), torch.maximum(py1, gy1)
    ix2, iy2 = torch.minimum(px2, gx2), torch.minimum(py2, gy2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    union = pw * ph + gw * gh - inter + eps
    iou = inter / union

    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
    rho2 = (pcx - gcx) ** 2 + (pcy - gcy) ** 2

    cx1, cy1 = torch.minimum(px1, gx1), torch.minimum(py1, gy1)
    cx2, cy2 = torch.maximum(px2, gx2), torch.maximum(py2, gy2)
    c2 = (cx2 - cx1) ** 2 + (cy2 - cy1) ** 2 + eps

    v = (4.0 / (math.pi ** 2)) * (torch.atan(gw / gh) - torch.atan(pw / ph)) ** 2
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    return 1.0 - (iou - (rho2 / c2 + alpha * v))


class TaskAlignedAssigner(nn.Module):
    """Task-aligned anchor assigner with finest-stride tiny-target fallback."""

    def __init__(self, topk: int = 10, alpha: float = 0.5, beta: float = 6.0, soft_pow: float = 0.5):
        super().__init__()
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.soft_pow = soft_pow

    @torch.no_grad()
    def forward(
        self,
        pred_probs: torch.Tensor,
        pred_boxes: torch.Tensor,
        anchors: torch.Tensor,
        strides: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_valid: torch.Tensor,
    ):
        B, A, _ = pred_probs.shape
        gt_b = gt_boxes.unsqueeze(1).expand(B, A, 4)
        ax = anchors[:, 0].view(1, A)
        ay = anchors[:, 1].view(1, A)
        gx1, gy1, gx2, gy2 = gt_boxes[:, 0:1], gt_boxes[:, 1:2], gt_boxes[:, 2:3], gt_boxes[:, 3:4]

        in_gts = (ax >= gx1) & (ax <= gx2) & (ay >= gy1) & (ay <= gy2)
        no_cand = (in_gts.sum(dim=1) == 0) & gt_valid
        if no_cand.any():
            gcx = 0.5 * (gx1 + gx2)
            gcy = 0.5 * (gy1 + gy2)
            dist2 = (ax - gcx) ** 2 + (ay - gcy) ** 2
            min_stride = strides[:, 0].min()
            is_finest = (strides[:, 0] <= min_stride + 0.5).view(1, A)
            dist2 = dist2.masked_fill(~is_finest, 1e12)
            k_fb = min(4, max(1, int(is_finest.sum().item())))
            _, nn_idx = dist2.topk(k_fb, dim=1, largest=False)
            fallback = torch.zeros_like(in_gts)
            fallback.scatter_(1, nn_idx, True)
            in_gts = torch.where(no_cand.unsqueeze(1), fallback, in_gts)

        in_gts = in_gts & gt_valid.unsqueeze(1)
        overlaps = box_iou_pairwise(pred_boxes, gt_b)
        align_metric = (pred_probs.squeeze(-1).clamp(1e-6) ** self.alpha) * (overlaps.clamp(0.0) ** self.beta)
        align_metric = align_metric * in_gts.float()

        _, topk_idx = align_metric.topk(min(self.topk, A), dim=1, largest=True)
        topk_mask = torch.zeros_like(in_gts)
        topk_mask.scatter_(1, topk_idx, True)
        fg_mask = topk_mask & in_gts & (align_metric > 0)

        still_empty = (fg_mask.sum(dim=1) == 0) & gt_valid
        if still_empty.any():
            gcx = 0.5 * (gx1 + gx2)
            gcy = 0.5 * (gy1 + gy2)
            dist2 = ((ax - gcx) ** 2 + (ay - gcy) ** 2).masked_fill(~in_gts, 1e12)
            _, best_idx = dist2.topk(min(4, A), dim=1, largest=False)
            fb_mask = torch.zeros_like(in_gts)
            fb_mask.scatter_(1, best_idx, True)
            fg_mask = torch.where(still_empty.unsqueeze(1), fb_mask & in_gts, fg_mask)

        max_align = (align_metric * fg_mask.float()).max(dim=1, keepdim=True).values.clamp(min=1e-8)
        max_iou = (overlaps * fg_mask.float()).max(dim=1, keepdim=True).values.clamp(min=0.15)
        norm_align = (align_metric * fg_mask.float()) * (max_iou / max_align)
        norm_align = torch.where((norm_align == 0) & fg_mask, torch.full_like(norm_align, 0.30), norm_align)
        target_scores = norm_align.clamp(0.0, 1.0).pow(self.soft_pow).unsqueeze(-1)
        return fg_mask, target_scores, gt_b


class TCGRNLoss(nn.Module):
    """Joint TC-GRN loss: aligned classification + CIoU + DFL + Top-16 OHEM + aux spatial similarity."""

    def __init__(
        self,
        reg_max: int = 16,
        box_gain: float = 7.5,
        cls_gain: float = 2.0,
        dfl_gain: float = 1.5,
        ohem_gain: float = 1.0,
        sim_gain: float = 0.5,
        ohem_topk: int = 16,
        neg_hard_mult: float = 2.5,
        pos_weight: float = 1.5,
    ):
        super().__init__()
        self.reg_max = reg_max
        self.box_gain = box_gain
        self.cls_gain = cls_gain
        self.dfl_gain = dfl_gain
        self.ohem_gain = ohem_gain
        self.sim_gain = sim_gain
        self.ohem_topk = ohem_topk
        self.neg_hard_mult = neg_hard_mult
        self.pos_weight = pos_weight
        self.assigner = TaskAlignedAssigner(topk=10, alpha=0.5, beta=6.0, soft_pow=0.5)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def _dfl_loss(self, pred_dist: torch.Tensor, target_ltrb: torch.Tensor) -> torch.Tensor:
        target = target_ltrb.clamp(0.0, float(self.reg_max) - 1.01)
        tl = target.long()
        tr = tl + 1
        wl = tr.float() - target
        wr = 1.0 - wl
        pd = pred_dist.reshape(-1, self.reg_max)
        loss_l = F.cross_entropy(pd, tl.reshape(-1), reduction="none").reshape_as(target) * wl
        loss_r = F.cross_entropy(pd, tr.reshape(-1), reduction="none").reshape_as(target) * wr
        return (loss_l + loss_r).mean(dim=-1, keepdim=True)

    def _sim_contrastive_loss(
        self,
        sim_logits_p4: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_valid: torch.Tensor,
    ) -> torch.Tensor:
        B, _, H, W = sim_logits_p4.shape
        sim_flat = sim_logits_p4.float().reshape(B, H * W)
        losses = []
        stride = 16.0
        gx_grid = (torch.arange(W, device=sim_flat.device, dtype=torch.float32) + 0.5) * stride
        gy_grid = (torch.arange(H, device=sim_flat.device, dtype=torch.float32) + 0.5) * stride
        yy, xx = torch.meshgrid(gy_grid, gx_grid, indexing="ij")
        xx_f = xx.reshape(-1)
        yy_f = yy.reshape(-1)

        for b in range(B):
            sc = sim_flat[b]
            if gt_valid[b]:
                x1, y1, x2, y2 = gt_boxes[b].unbind(-1)
                in_gt = (xx_f >= x1 - 8.0) & (xx_f <= x2 + 8.0) & (yy_f >= y1 - 8.0) & (yy_f <= y2 + 8.0)
                if not in_gt.any():
                    gcx, gcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    idx_min = ((xx_f - gcx) ** 2 + (yy_f - gcy) ** 2).argmin()
                    in_gt = torch.zeros_like(in_gt)
                    in_gt[idx_min] = True
                pos_max = sc[in_gt].max()
                loss_pos = F.binary_cross_entropy_with_logits(pos_max, torch.ones_like(pos_max))

                far_bg = (xx_f < x1 - 24.0) | (xx_f > x2 + 24.0) | (yy_f < y1 - 24.0) | (yy_f > y2 + 24.0)
                if far_bg.any():
                    bg_vals = sc[far_bg].topk(min(8, int(far_bg.sum().item()))).values
                    loss_neg = F.binary_cross_entropy_with_logits(bg_vals, torch.zeros_like(bg_vals))
                else:
                    loss_neg = sc.sum() * 0.0
                losses.append(loss_pos + loss_neg)
            else:
                top_neg = sc.topk(min(16, sc.numel())).values
                losses.append(2.0 * F.binary_cross_entropy_with_logits(top_neg, torch.zeros_like(top_neg)))

        return torch.stack(losses).mean() if losses else sim_flat.sum() * 0.0

    def forward(
        self,
        out: dict,
        gt_boxes: torch.Tensor,
        gt_valid: torch.Tensor,
        sample_kind: Optional[torch.Tensor] = None,
    ):
        pred_dist = out["pred_dist"].float()
        pred_scores = out["pred_scores"].float()
        pred_boxes = out["pred_boxes"].float()
        anchors = out["anchors"].float()
        strides = out["strides"].float()
        B, A, _ = pred_scores.shape

        fg_mask, target_scores, target_boxes = self.assigner(
            pred_scores.detach().sigmoid(),
            pred_boxes.detach(),
            anchors,
            strides,
            gt_boxes.float(),
            gt_valid,
        )

        target_scores_sum = target_scores.sum().clamp(min=1.0)
        bce_raw = self.bce(pred_scores, target_scores)
        probs = pred_scores.detach().sigmoid()
        is_pos = target_scores > 0
        focal_weight = torch.where(is_pos, torch.full_like(probs, self.pos_weight), probs.pow(1.5))
        loss_cls = (bce_raw * focal_weight).sum() / target_scores_sum

        neg_logits = pred_scores.squeeze(-1).masked_fill(is_pos.squeeze(-1), -1e4)
        k_ohem = min(self.ohem_topk, A)
        _, hard_idx = neg_logits.topk(k_ohem, dim=1, largest=True)
        hard_bce = F.binary_cross_entropy_with_logits(
            pred_scores.squeeze(-1).gather(1, hard_idx),
            torch.zeros((B, k_ohem), device=pred_scores.device, dtype=pred_scores.dtype),
            reduction="none",
        )
        if sample_kind is not None:
            is_hard_neg_img = (sample_kind != 0).float().unsqueeze(1)
            mult = torch.where(
                is_hard_neg_img > 0.5,
                torch.full_like(hard_bce, self.neg_hard_mult),
                torch.ones_like(hard_bce),
            )
            hard_bce = hard_bce * mult
        ohem_norm = max(float(B * 4), float(target_scores_sum.item()))
        loss_ohem = hard_bce.sum() / ohem_norm

        if bool(fg_mask.any()):
            weight = target_scores[fg_mask].reshape(-1)
            p_box = pred_boxes[fg_mask]
            t_box = target_boxes[fg_mask]
            loss_box = (box_ciou_loss(p_box, t_box) * weight).sum() / target_scores_sum

            a_fg = anchors.unsqueeze(0).expand_as(pred_boxes[..., :2])[fg_mask]
            s_fg = strides.unsqueeze(0).expand_as(pred_boxes[..., :1])[fg_mask]
            t_ltrb = torch.cat(((a_fg - t_box[:, :2]) / s_fg, (t_box[:, 2:] - a_fg) / s_fg), dim=-1)
            loss_dfl = (self._dfl_loss(pred_dist[fg_mask], t_ltrb).squeeze(-1) * weight).sum() / target_scores_sum
        else:
            loss_box = pred_dist.sum() * 0.0
            loss_dfl = pred_dist.sum() * 0.0

        loss_sim = (
            self._sim_contrastive_loss(out["sim_logits_p4"], gt_boxes.float(), gt_valid)
            if "sim_logits_p4" in out
            else pred_dist.sum() * 0.0
        )

        total = (
            self.box_gain * loss_box
            + self.cls_gain * loss_cls
            + self.dfl_gain * loss_dfl
            + self.ohem_gain * loss_ohem
            + self.sim_gain * loss_sim
        )
        return total, {
            "loss_box": float(loss_box.detach()),
            "loss_cls": float(loss_cls.detach()),
            "loss_dfl": float(loss_dfl.detach()),
            "loss_ohem": float(loss_ohem.detach()),
            "loss_sim": float(loss_sim.detach()),
            "n_fg": int(fg_mask.sum().item()),
        }


@torch.inference_mode()
def decode_topk_detections(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    topk: int = 5,
    iou_thresh: float = 0.45,
    pre_nms_topk: int = 200,
    img_hw: Tuple[int, int] = (512, 640),
):
    """Class-agnostic Top-K NMS decoding on 512x640 letterboxed global predictions."""
    B = pred_boxes.shape[0]
    H, W = img_hw
    probs = pred_scores.squeeze(-1).sigmoid()
    results = []
    for b in range(B):
        sc = probs[b]
        bx = pred_boxes[b].clone()
        bx[:, 0::2] = bx[:, 0::2].clamp(0.0, float(W))
        bx[:, 1::2] = bx[:, 1::2].clamp(0.0, float(H))

        k = min(pre_nms_topk, sc.numel())
        top_sc, idx = sc.topk(k)
        top_bx = bx[idx]

        keep = []
        order = torch.arange(k, device=sc.device)
        while order.numel() > 0 and len(keep) < topk:
            i = order[0]
            keep.append(int(i.item()))
            if order.numel() == 1:
                break
            rest = order[1:]
            ious = box_iou_pairwise(top_bx[i].unsqueeze(0), top_bx[rest])
            order = rest[ious <= iou_thresh]
        if keep:
            sel = torch.tensor(keep, device=sc.device, dtype=torch.long)
            dets = torch.cat([top_bx[sel], top_sc[sel].unsqueeze(-1)], dim=-1)
        else:
            dets = torch.zeros((0, 5), device=sc.device, dtype=top_bx.dtype)
        results.append(dets)
    return results


def probe_detector_structure(det: TCGRNDetector, device: Optional[torch.device] = None) -> dict:
    """Record tapped ViT block indices, pyramid feature shapes, strides, and trainable param count."""
    if device is None:
        device = next(det.parameters()).device
    det_was_training = det.training
    det.eval()
    z0 = torch.zeros((1, 3, 128, 128), device=device)
    full = torch.zeros((1, 3, 512, 640), device=device)
    with torch.inference_mode():
        vit_out = extract_conditioned_vit_features(
            det.backbone, z0, full, online_template=z0, tap_blocks=det.tap_blocks
        )
        layers = vit_out["layers"]
        fpn_feats, _ = det.fpn(vit_out, full)
        neck_feats = det.neck(fpn_feats)
        _ = det.detect(neck_feats)
    if det_was_training:
        det.train()

    strides_raw = det.detect.strides
    strides_list = (
        strides_raw.view(-1).tolist()
        if isinstance(strides_raw, torch.Tensor)
        else list(strides_raw)
    )
    return {
        "tap_blocks": [int(x) for x in det.tap_blocks],
        "vit_layer_keys": sorted(int(k) for k in layers.keys()),
        "enable_p2": bool(det.enable_p2),
        "fpn_shapes": [list(t.shape) for t in fpn_feats],
        "detect_strides": [int(round(float(s))) for s in strides_list],
        "trainable_params": int(det.trainable_parameter_count()),
    }


def load_tc_grn(
    backbone: nn.Module,
    ckpt_path: Path,
    device: torch.device,
    require_explicit_config: bool = True,
) -> Tuple[TCGRNDetector, dict]:
    """Load a TC-GRN checkpoint strictly onto the frozen shared backbone."""
    payload = torch.load(ckpt_path, map_location="cpu")
    cfg = payload.get("config")
    if require_explicit_config:
        if not isinstance(cfg, dict):
            raise ValueError(f"Missing 'config' metadata in TC-GRN checkpoint: {ckpt_path}")
        for req_k in ("ch", "reg_max", "enable_p2", "tap_blocks"):
            if req_k not in cfg:
                raise ValueError(f"Missing required config key '{req_k}' in {ckpt_path}")
    else:
        cfg = cfg or {}

    ch = tuple(int(x) for x in cfg.get("ch", (128, 192, 256)))
    if len(ch) == 4:
        ch = ch[1:]
    reg_max = int(cfg.get("reg_max", 16))
    enable_p2 = bool(cfg["enable_p2"]) if require_explicit_config else bool(cfg.get("enable_p2", True))
    tap_blocks = tuple(
        int(x) for x in (cfg["tap_blocks"] if require_explicit_config else cfg.get("tap_blocks", (2, 5, 7)))
    )

    det = TCGRNDetector(
        backbone=backbone,
        ch=ch,
        reg_max=reg_max,
        enable_p2=enable_p2,
        tap_blocks=tap_blocks,
    )
    sd = payload.get("ema_state_dict") or payload.get("state_dict") or payload
    det.fpn.load_state_dict({k[len("fpn."):]: v for k, v in sd.items() if k.startswith("fpn.")}, strict=True)
    det.neck.load_state_dict({k[len("neck."):]: v for k, v in sd.items() if k.startswith("neck.")}, strict=True)
    det.detect.load_state_dict({k[len("detect."):]: v for k, v in sd.items() if k.startswith("detect.")}, strict=True)
    det = det.to(device).eval()
    det.requires_grad_(False)
    return det, payload
