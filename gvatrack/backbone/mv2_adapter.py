"""Shared frozen MixFormerV2-B backbone adapter (Section 3.1 & 3.3).

Wraps the 8-layer MixFormerV2-B ViT-B/16 backbone (4 regression tokens, MlpHead,
MlpScoreDecoder) without modifying upstream MixFormerV2 source files:
  - Safe checkpoint loading and parameter accounting.
  - Stateless and cached (`set_online` + `forward_test`) local tracking forwards.
  - Dynamic 2D bilinear interpolation of `pos_embed_s` (18x18 -> 32x40 for 512x640
    global frames) and multi-layer feature tapping at blocks (2, 5, 7), strictly
    read-only with respect to cached template states and positional embeddings.
  - Stateless dual-template self-attention extraction for Anchor-Gated Template
    updating (AGT, Section 3.3).
  - 1D boundary distribution statistics (peak, +-2-bin masked PSR, Shannon entropy)
    and 13-dimensional causal geometric/response scalar features for CCV (Section 3.2).
  - Differentiable 4x4 bilinear RoI grid sampler.
"""

from copy import deepcopy
import hashlib
import math
import os
import sys
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


SCALAR_FEATURE_NAMES = (
    "peak_x_mean_log",
    "peak_y_mean_log",
    "peak_min_log",
    "psr_x_mean_log1p",
    "psr_y_mean_log1p",
    "psr_min_log1p",
    "entropy_x_mean",
    "entropy_y_mean",
    "mv2_score_logit",
    "center_motion_per_prev_side",
    "abs_log_area_change",
    "log_side",
    "log_aspect_ratio",
)


def ensure_mixformerv2_path(mv2_root: Optional[Path] = None) -> Path:
    """Resolve and prepend the external MixFormerV2 repository to `sys.path`."""
    if mv2_root is None:
        env_dir = os.environ.get("MIXFORMERV2_ROOT")
        if env_dir:
            mv2_root = Path(env_dir)
        else:
            mv2_root = Path(__file__).resolve().parents[2] / "third_party" / "MixFormerV2"
    mv2_root = Path(mv2_root).resolve()
    if not mv2_root.is_dir():
        raise FileNotFoundError(
            f"MixFormerV2 repository not found at {mv2_root}. "
            "Clone https://github.com/MCG-NJU/MixFormerV2 to third_party/MixFormerV2 "
            "or set MIXFORMERV2_ROOT."
        )
    sp = str(mv2_root)
    if sp not in sys.path:
        sys.path.insert(0, sp)
    return mv2_root


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def module_state_sha256(module: nn.Module) -> str:
    h = hashlib.sha256()
    sd = module.state_dict()
    for k in sorted(sd.keys()):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def count_backbone_params(network: nn.Module) -> Dict[str, int]:
    bb = sum(p.numel() for p in network.backbone.parameters())
    bh = sum(p.numel() for p in network.box_head.parameters())
    sh = sum(p.numel() for p in network.score_head.parameters())
    tot = sum(p.numel() for p in network.parameters())
    return {"backbone": bb, "box_head": bh, "score_head": sh, "total": tot}


def load_mv2_checkpoint_raw(ckpt_path: Path) -> dict:
    """Safely load a MixFormerV2 checkpoint even if pickled with `lib.train.admin.local`."""
    if "lib.train.admin.local" not in sys.modules:
        try:
            import lib.train.admin.local  # noqa: F401
        except ImportError:
            stub = types.ModuleType("lib.train.admin.local")

            class EnvironmentSettings:
                pass

            stub.EnvironmentSettings = EnvironmentSettings
            sys.modules["lib.train.admin.local"] = stub
    return torch.load(ckpt_path, map_location="cpu")


def load_mv2_config(
    mv2_root: Optional[Path] = None,
    yaml_name: str = "288_depth8_score",
    search_factor: Optional[float] = None,
    template_factor: Optional[float] = None,
):
    mv2_root = ensure_mixformerv2_path(mv2_root)
    from lib.config.mixformer2_vit_online.config import cfg as base_cfg, update_config_from_file

    yaml_path = mv2_root / "experiments" / "mixformer2_vit_online" / f"{yaml_name}.yaml"
    update_config_from_file(str(yaml_path))
    cfg = deepcopy(base_cfg)
    if search_factor is not None:
        cfg.DATA.SEARCH.FACTOR = float(search_factor)
        cfg.TEST.SEARCH_FACTOR = float(search_factor)
    if template_factor is not None:
        cfg.DATA.TEMPLATE.FACTOR = float(template_factor)
        cfg.TEST.TEMPLATE_FACTOR = float(template_factor)
    return cfg


def build_and_load_mv2_network(
    ckpt_path: Path,
    device: torch.device,
    mv2_root: Optional[Path] = None,
    yaml_name: str = "288_depth8_score",
    search_factor: Optional[float] = 4.5,
    template_factor: Optional[float] = 2.0,
    freeze: bool = True,
):
    mv2_root = ensure_mixformerv2_path(mv2_root)
    from lib.models.mixformer2_vit.mixformer2_vit_online import build_mixformer_vit_online

    cfg = load_mv2_config(
        mv2_root=mv2_root,
        yaml_name=yaml_name,
        search_factor=search_factor,
        template_factor=template_factor,
    )
    net = build_mixformer_vit_online(cfg, settings=None, train=False)
    ckpt = load_mv2_checkpoint_raw(ckpt_path)
    sd = ckpt["net"] if "net" in ckpt else ckpt
    net.load_state_dict(sd, strict=True)
    net = net.to(device)
    if freeze:
        net.eval()
        net.requires_grad_(False)
    return net, cfg


class RoiGridSampler(nn.Module):
    """Differentiable 4x4 bilinear RoI feature sampler over normalized xyxy boxes."""

    def __init__(self, pool_size: int = 4):
        super().__init__()
        self.pool_size = int(pool_size)

    def forward(self, features: torch.Tensor, boxes_xyxy: torch.Tensor) -> torch.Tensor:
        b = boxes_xyxy.float()
        x1, y1, x2, y2 = b.unbind(-1)
        x1 = x1.clamp(0.0, 1.0)
        y1 = y1.clamp(0.0, 1.0)
        x2 = torch.maximum(x2.clamp(0.0, 1.0), x1 + 1e-4)
        y2 = torch.maximum(y2.clamp(0.0, 1.0), y1 + 1e-4)

        axis = torch.linspace(0.0, 1.0, self.pool_size, device=features.device, dtype=features.dtype)
        grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
        gx = x1[:, None, None] + (x2 - x1)[:, None, None] * grid_x[None]
        gy = y1[:, None, None] + (y2 - y1)[:, None, None] * grid_y[None]
        sample_grid = torch.stack((gx * 2.0 - 1.0, gy * 2.0 - 1.0), dim=-1)
        return F.grid_sample(
            features,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )


def forward_mv2_with_features(
    network: nn.Module,
    template: torch.Tensor,
    online_template: torch.Tensor,
    search: torch.Tensor,
    softmax: bool = True,
    run_score_head: bool = True,
) -> Tuple[dict, torch.Tensor, torch.Tensor]:
    """Stateless MixFormerV2 forward returning `(out_dict, search_feat_2d, template_feat_2d)`."""
    if template.dim() == 5:
        template = template.squeeze(0)
    if online_template.dim() == 5:
        online_template = online_template.squeeze(0)
    if search.dim() == 5:
        search = search.squeeze(0)
    t_2d, _ot_2d, s_2d, reg_tokens, _ = network.backbone(template, online_template, search)
    out = network.forward_head(s_2d, reg_tokens=reg_tokens, run_score_head=run_score_head, softmax=softmax)
    return out, s_2d, t_2d


def forward_mv2_cached_with_features(
    network: nn.Module,
    search: torch.Tensor,
    softmax: bool = True,
    run_score_head: bool = True,
) -> Tuple[dict, torch.Tensor, torch.Tensor]:
    """Cached local forward (`forward_test`) returning `(out_dict, search_feat_2d, template_feat_2d)`."""
    if search.dim() == 5:
        search = search.squeeze(0)
    t_2d, s_2d, reg_tokens = network.backbone.forward_test(search)
    out = network.forward_head(s_2d, reg_tokens=reg_tokens, run_score_head=run_score_head, softmax=softmax)
    return out, s_2d, t_2d


def edge_1d_stats_torch(prob_1d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(peak, 1D PSR outside +-2 peak bins, Shannon entropy)` on `[B, L]` boundary probs."""
    if prob_1d.ndim != 2:
        raise ValueError(f"Expected [B, L] edge probability tensor, got {tuple(prob_1d.shape)}")
    _, L = prob_1d.shape
    p = prob_1d.float().clamp(min=1e-12)
    p = p / p.sum(dim=-1, keepdim=True)
    p_max, max_idx = p.max(dim=-1)
    entropy = -(p * p.log()).sum(dim=-1)

    idx = torch.arange(L, device=p.device).unsqueeze(0)
    side_mask = (idx - max_idx.unsqueeze(1)).abs() > 2
    side_f = side_mask.float()
    cnt = side_f.sum(dim=-1).clamp(min=1.0)
    mean_s = (p * side_f).sum(dim=-1) / cnt
    var_s = (((p - mean_s.unsqueeze(1)) ** 2) * side_f).sum(dim=-1) / cnt
    std_s = var_s.sqrt()
    psr = (p_max - mean_s) / (std_s + 1e-6)
    return p_max, psr, entropy


def build_causal_scalar_features(
    peak_l: float,
    peak_r: float,
    peak_t: float,
    peak_b: float,
    psr_l: float,
    psr_r: float,
    psr_t: float,
    psr_b: float,
    entropy_l: float,
    entropy_r: float,
    entropy_t: float,
    entropy_b: float,
    score_logit: float,
    box: Sequence[float],
    prev_box: Sequence[float],
) -> List[float]:
    """Build the 13-dimensional causal boundary/response/geometry feature vector for CCV (Section 3.2)."""
    x, y, w, h = [float(v) if math.isfinite(float(v)) else 0.0 for v in box]
    px, py, pw, ph = [float(v) if math.isfinite(float(v)) else 0.0 for v in prev_box]
    w, h, pw, ph = [max(abs(v), 1e-3) for v in (w, h, pw, ph)]
    area, prev_area = w * h, pw * ph

    pl, pr, pt, pb = [max(float(v), 1e-8) for v in (peak_l, peak_r, peak_t, peak_b)]
    px_mean = max(0.5 * (pl + pr), 1e-8)
    py_mean = max(0.5 * (pt + pb), 1e-8)
    p_min = max(min(pl, pr, pt, pb), 1e-8)

    rl, rr, rt, rb = [max(float(v), 0.0) for v in (psr_l, psr_r, psr_t, psr_b)]
    rx_mean = max(0.5 * (rl + rr), 0.0)
    ry_mean = max(0.5 * (rt + rb), 0.0)
    r_min = max(min(rl, rr, rt, rb), 0.0)

    ex_mean = max(0.5 * (float(entropy_l) + float(entropy_r)), 0.0)
    ey_mean = max(0.5 * (float(entropy_t) + float(entropy_b)), 0.0)
    sc_logit = max(-12.0, min(12.0, float(score_logit) if math.isfinite(float(score_logit)) else 0.0))

    motion = math.hypot((x + 0.5 * w) - (px + 0.5 * pw), (y + 0.5 * h) - (py + 0.5 * ph)) / max(
        math.sqrt(prev_area), 1.0
    )
    feats = [
        max(-20.0, min(0.0, math.log(px_mean))),
        max(-20.0, min(0.0, math.log(py_mean))),
        max(-20.0, min(0.0, math.log(p_min))),
        min(10.0, math.log1p(rx_mean)),
        min(10.0, math.log1p(ry_mean)),
        min(10.0, math.log1p(r_min)),
        min(12.0, ex_mean),
        min(12.0, ey_mean),
        sc_logit,
        min(10.0, motion),
        min(10.0, abs(math.log(area / prev_area))),
        min(10.0, math.log(max(math.sqrt(area), 1.0))),
        max(-5.0, min(5.0, math.log(w / h))),
    ]
    if not all(math.isfinite(v) for v in feats):
        raise ValueError(f"Non-finite scalar feature vector: {feats}")
    return feats


def extract_template_only_features(
    backbone: nn.Module,
    z0: torch.Tensor,
    zk: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Stateless dual-template self-attention through the frozen 8-layer backbone (AGT, Section 3.3).

    Evaluates `(z0, z0)` at initialization to cache the anchor prototype and `(z0, zk)`
    online to obtain the candidate prototype from the second template slot via central
    4x4 pooling (`2:6, 2:6`) and L2 normalization, without mutating cached KV states.
    """
    if z0.dim() == 5:
        z0 = z0.squeeze(0)
    if zk.dim() == 5:
        zk = zk.squeeze(0)

    B = z0.shape[0]
    H_t = W_t = int(backbone.feat_sz_t)
    n_t = H_t * W_t

    x_t = backbone.patch_embed(z0) + backbone.pos_embed_t
    x_ot = backbone.patch_embed(zk) + backbone.pos_embed_t
    x = torch.cat([x_t, x_ot], dim=1)
    x = backbone.pos_drop(x)

    for blk in backbone.blocks:
        normed = blk.norm1(x)
        attn_mod = blk.attn
        _, N, C = normed.shape
        qkv = attn_mod.qkv(normed).reshape(
            B, N, 3, attn_mod.num_heads, C // attn_mod.num_heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * attn_mod.scale
        attn = attn.softmax(dim=-1)
        attn = attn_mod.attn_drop(attn)
        x_attn = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x_attn = attn_mod.proj_drop(attn_mod.proj(x_attn))
        x = x + blk.drop_path1(x_attn)
        x = x + blk.drop_path2(blk.mlp(blk.norm2(x)))

    C = x.shape[-1]
    t_map = x[:, :n_t, :].transpose(1, 2).reshape(B, C, H_t, W_t)
    ot_map = x[:, n_t:, :].transpose(1, 2).reshape(B, C, H_t, W_t)
    raw_t = t_map[:, :, 2:6, 2:6].mean(dim=(-2, -1), keepdim=True)
    raw_ot = ot_map[:, :, 2:6, 2:6].mean(dim=(-2, -1), keepdim=True)
    unit_ot = F.normalize(raw_ot.flatten(1), dim=-1, eps=1e-6)
    return {
        "t_map": t_map,
        "ot_map": ot_map,
        "raw_t": raw_t,
        "raw_ot": raw_ot,
        "unit_ot": unit_ot,
    }


def interpolate_pos_embed_2d(
    pos_embed: torch.Tensor,
    src_hw: Tuple[int, int],
    dst_hw: Tuple[int, int],
) -> torch.Tensor:
    """Bilinearly interpolate `[B, H_src*W_src, C]` spatial positional embeddings to `dst_hw`."""
    if src_hw == dst_hw:
        return pos_embed
    h_src, w_src = src_hw
    h_dst, w_dst = dst_hw
    B, N, C = pos_embed.shape
    if N != h_src * w_src:
        raise ValueError(f"pos_embed length {N} != {h_src}x{w_src}")
    pe = pos_embed.transpose(1, 2).reshape(B, C, h_src, w_src)
    pe = F.interpolate(pe.float(), size=(h_dst, w_dst), mode="bilinear", align_corners=False)
    return pe.to(pos_embed.dtype).flatten(2).transpose(1, 2)


def extract_conditioned_vit_features(
    backbone: nn.Module,
    template: torch.Tensor,
    full_image: torch.Tensor,
    online_template: Optional[torch.Tensor] = None,
    tap_blocks: Tuple[int, ...] = (2, 5, 7),
) -> Dict[str, object]:
    """Run the frozen 8-layer MixFormerV2 ViT-B/16 on `(z0, zu, full_frame)` (Section 3.1).

    Dynamically interpolates `pos_embed_s` from `(18, 18)` to `(32, 40)` for `512x640`
    full-frame inputs without mutating `backbone.pos_embed_s` or `qkv_mem`, and slices
    the 4 trailing regression tokens off search feature maps before reshaping.
    """
    if template.dim() == 5:
        template = template.squeeze(0)
    if online_template is not None and online_template.dim() == 5:
        online_template = online_template.squeeze(0)

    B, _, H_img, W_img = full_image.shape
    patch_sz = 16
    if H_img % patch_sz != 0 or W_img % patch_sz != 0:
        raise ValueError(f"full_image H,W must be divisible by 16, got {H_img}x{W_img}")

    H_s, W_s = H_img // patch_sz, W_img // patch_sz
    H_t = W_t = int(backbone.feat_sz_t)
    n_t = H_t * W_t
    n_mt = 2 * n_t
    n_s = H_s * W_s

    src_hw = (int(backbone.feat_sz_s), int(backbone.feat_sz_s))
    pos_s = interpolate_pos_embed_2d(backbone.pos_embed_s, src_hw, (H_s, W_s))

    x_t_tok = backbone.patch_embed(template) + backbone.pos_embed_t
    x_ot_tok = (
        x_t_tok
        if online_template is None
        else (backbone.patch_embed(online_template) + backbone.pos_embed_t)
    )
    x_s_tok = backbone.patch_embed(full_image) + pos_s
    reg_tok = backbone.reg_tokens.expand(B, -1, -1) + backbone.pos_embed_reg

    x = torch.cat([x_t_tok, x_ot_tok, x_s_tok, reg_tok], dim=1)
    x = backbone.pos_drop(x)

    tap_set = set(tap_blocks)
    max_tap = max(tap_blocks)
    feats: Dict[int, torch.Tensor] = {}
    last_t = None
    last_ot = None

    for idx, blk in enumerate(backbone.blocks):
        x = blk(x, H_t, W_t, H_s, W_s)
        if idx in tap_set:
            C = x.shape[-1]
            s_tok = x[:, n_mt : n_mt + n_s, :]
            feats[idx] = s_tok.transpose(1, 2).reshape(B, C, H_s, W_s)
            if idx == max_tap:
                t_tok = x[:, :n_t, :]
                ot_tok = x[:, n_t:n_mt, :]
                last_t = t_tok.transpose(1, 2).reshape(B, C, H_t, W_t)
                last_ot = ot_tok.transpose(1, 2).reshape(B, C, H_t, W_t)

    z0_proto = last_t[:, :, 2:6, 2:6].mean(dim=(-2, -1), keepdim=True)
    zu_proto = last_ot[:, :, 2:6, 2:6].mean(dim=(-2, -1), keepdim=True)
    return {
        "layers": feats,
        "template_map": last_t,
        "online_template_map": last_ot,
        "z0_proto": z0_proto,
        "zu_proto": zu_proto,
    }


def clip_box_margin(box: Sequence[float], H: int, W: int, margin: int = 10) -> List[float]:
    x1, y1, w, h = [float(v) for v in box]
    x2, y2 = x1 + w, y1 + h
    x1 = min(max(0.0, x1), float(W - margin))
    x2 = min(max(float(margin), x2), float(W))
    y1 = min(max(0.0, y1), float(H - margin))
    y2 = min(max(float(margin), y2), float(H))
    return [x1, y1, max(float(margin), x2 - x1), max(float(margin), y2 - y1)]


def map_box_back_around(
    state_box: Sequence[float],
    pred_box: Sequence[float],
    resize_factor: float,
    search_size: int,
) -> List[float]:
    cx_prev = float(state_box[0]) + 0.5 * float(state_box[2])
    cy_prev = float(state_box[1]) + 0.5 * float(state_box[3])
    cx, cy, w, h = [float(v) for v in pred_box]
    half_side = 0.5 * float(search_size) / float(resize_factor)
    cx_real = cx + (cx_prev - half_side)
    cy_real = cy + (cy_prev - half_side)
    return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]
