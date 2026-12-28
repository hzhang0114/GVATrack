"""Candidate Consistency Verification (CCV) module (Section 3.2).

Combines:
  1. Visual-geometric dual-path reliability network (`CCVHead`, 0.56M params):
     - Upper path (Eq. 4): 4-head multi-head cross-attention aligning initial-template
       tokens (K, V) to candidate RoI tokens (Q) in a 192-dim space, followed by
       elementwise interaction `[r, attn, |r - attn|, r * attn]` and mean pooling.
     - Lower path: 5-dim unprojected token cosine similarity statistics
       `(mean, max, std, top4_mean, global_cos)` concatenated with the standardized
       13-dim causal geometric/response scalar vector.
     - Fusion head + temperature/bias probability calibration (Eq. 5).
  2. Candidate selection and weighted resynchronization scoring (`p_rel + 0.25 * det_score`).
  3. Decoupled causal presence/absence hysteresis (`update_presence_hysteresis`, Eq. 6),
     independent of bounding-box prediction and template maintenance.

Note: `CCVHead` preserves exact `state_dict` parameter/buffer names for strict
checkpoint compatibility.
"""

from pathlib import Path
from typing import List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - allows pure-Python unit testing of decision logic
    torch = None
    nn = None
    F = None


if nn is not None:

    class CCVHead(nn.Module):
        """Dual-path visual-geometric candidate reliability head (Section 3.2, Eq. 4–5)."""

        def __init__(
            self,
            in_dim: int = 768,
            proj_dim: int = 192,
            num_heads: int = 4,
            scalar_dim: int = 13,
            dropout: float = 0.2,
        ):
            super().__init__()
            self.in_dim = int(in_dim)
            self.proj_dim = int(proj_dim)
            self.scalar_dim = int(scalar_dim)

            self.roi_proj = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.LayerNorm(proj_dim))
            self.tpl_proj = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.LayerNorm(proj_dim))
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=proj_dim, num_heads=num_heads, dropout=dropout, batch_first=True
            )
            self.visual_mlp = nn.Sequential(
                nn.Linear(proj_dim * 4, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout)
            )
            self.scalar_mlp = nn.Sequential(
                nn.Linear(scalar_dim + 5, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout * 0.5)
            )
            self.fusion = nn.Sequential(
                nn.Linear(128 + 64, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(64, 1),
            )
            self.register_buffer("scalar_mean", torch.zeros(scalar_dim))
            self.register_buffer("scalar_std", torch.ones(scalar_dim))
            self.register_buffer("cal_temp", torch.tensor(1.0))
            self.register_buffer("cal_bias", torch.tensor(0.0))

        def set_scalar_stats(self, mean: torch.Tensor, std: torch.Tensor):
            self.scalar_mean.copy_(mean.float())
            self.scalar_std.copy_(std.float().clamp(min=1e-5))

        def set_calibration(self, temp: float, bias: float):
            self.cal_temp.fill_(float(max(temp, 1e-3)))
            self.cal_bias.fill_(float(bias))

        def forward_logits(
            self,
            roi_feat: torch.Tensor,
            tpl_feat: torch.Tensor,
            scalar_feat: torch.Tensor,
        ) -> torch.Tensor:
            if roi_feat.ndim == 4:
                roi_tokens = roi_feat.flatten(2).transpose(1, 2)
            else:
                roi_tokens = roi_feat
            if tpl_feat.ndim == 4:
                if tpl_feat.shape[-2:] != (4, 4):
                    tpl_feat = F.adaptive_avg_pool2d(tpl_feat, (4, 4))
                tpl_tokens = tpl_feat.flatten(2).transpose(1, 2)
            else:
                tpl_tokens = tpl_feat

            roi_tokens = roi_tokens.float()
            tpl_tokens = tpl_tokens.float()
            scalar_feat = scalar_feat.float()

            # Lower path: unprojected token cosine similarity statistics (4 distribution + 1 global)
            roi_unit = F.normalize(roi_tokens, dim=-1, eps=1e-6)
            tpl_unit = F.normalize(tpl_tokens, dim=-1, eps=1e-6)
            sim_mat = torch.bmm(roi_unit, tpl_unit.transpose(1, 2))
            sim_flat = sim_mat.flatten(1)
            sim_mean = sim_flat.mean(dim=-1, keepdim=True)
            sim_max = sim_flat.max(dim=-1, keepdim=True).values
            sim_std = sim_flat.std(dim=-1, keepdim=True, unbiased=False)
            k = min(4, sim_flat.shape[-1])
            sim_top4 = sim_flat.topk(k, dim=-1).values.mean(dim=-1, keepdim=True)
            roi_global = F.normalize(roi_tokens.mean(dim=1), dim=-1, eps=1e-6)
            tpl_global = F.normalize(tpl_tokens.mean(dim=1), dim=-1, eps=1e-6)
            global_cos = (roi_global * tpl_global).sum(dim=-1, keepdim=True)
            sim_stats = torch.cat([sim_mean, sim_max, sim_std, sim_top4, global_cos], dim=-1)

            # Upper path: 4-head cross-attention visual consistency (Eq. 4)
            r_proj = self.roi_proj(roi_tokens)
            t_proj = self.tpl_proj(tpl_tokens)
            attn_out, _ = self.cross_attn(r_proj, t_proj, t_proj, need_weights=False)
            inter = torch.cat(
                [r_proj, attn_out, (r_proj - attn_out).abs(), r_proj * attn_out],
                dim=-1,
            ).mean(dim=1)
            visual_emb = self.visual_mlp(inter)

            scalar_norm = ((scalar_feat - self.scalar_mean) / self.scalar_std).clamp(-10.0, 10.0)
            scalar_emb = self.scalar_mlp(torch.cat([scalar_norm, sim_stats], dim=-1))
            return self.fusion(torch.cat([visual_emb, scalar_emb], dim=-1)).squeeze(-1)

        def forward(
            self,
            roi_feat: torch.Tensor,
            tpl_feat: torch.Tensor,
            scalar_feat: torch.Tensor,
        ) -> torch.Tensor:
            """Return temperature-and-bias calibrated reliability probability (Eq. 5)."""
            logits = self.forward_logits(roi_feat, tpl_feat, scalar_feat)
            return torch.sigmoid((logits + self.cal_bias) / self.cal_temp)

else:  # pragma: no cover

    class CCVHead:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to instantiate CCVHead.")


def load_ccv_head(
    ckpt_path: Path,
    device,
    expected_scalar_dim: int = 13,
):
    """Load a calibrated CCV reliability checkpoint strictly."""
    if torch is None:
        raise ImportError("PyTorch is required to load CCVHead.")
    payload = torch.load(ckpt_path, map_location="cpu")
    cfg = payload["config"]
    if int(cfg["scalar_dim"]) != int(expected_scalar_dim):
        raise ValueError(f"Expected scalar_dim={expected_scalar_dim}, got {cfg['scalar_dim']}")
    head = CCVHead(
        in_dim=int(cfg["in_dim"]),
        proj_dim=int(cfg["proj_dim"]),
        num_heads=int(cfg.get("num_heads", 4)),
        scalar_dim=int(cfg["scalar_dim"]),
    )
    head.load_state_dict(payload["state_dict"], strict=True)
    head = head.to(device).eval()
    head.requires_grad_(False)
    return head, payload


def select_candidates_from_dets(
    dets_xyxy_score: List[List[float]],
    img_w: int,
    img_h: int,
    lb_scale: float,
    lb_ox: float,
    lb_oy: float,
    tau_det: float = 0.24,
    adaptive_relax: bool = True,
    max_topk: int = 5,
    relax_factor: float = 0.75,
    relax_cap: int = 3,
) -> Tuple[List[List[float]], List[float]]:
    """Map letterboxed TC-GRN detections back to image coordinates with adaptive relaxation."""

    def _unbox(r):
        x1 = max(0.0, min(float(img_w), (r[0] - lb_ox) / lb_scale))
        y1 = max(0.0, min(float(img_h), (r[1] - lb_oy) / lb_scale))
        x2 = max(x1 + 2.0, min(float(img_w), (r[2] - lb_ox) / lb_scale))
        y2 = max(y1 + 2.0, min(float(img_h), (r[3] - lb_oy) / lb_scale))
        return [x1, y1, x2, y2]

    cands_xyxy: List[List[float]] = []
    cands_scores: List[float] = []
    used = set()
    for i, r in enumerate(dets_xyxy_score[:max_topk]):
        if r[4] >= tau_det:
            cands_xyxy.append(_unbox(r))
            cands_scores.append(float(r[4]))
            used.add(i)

    if adaptive_relax and len(cands_xyxy) < 2:
        low_thr = relax_factor * tau_det
        for i, r in enumerate(dets_xyxy_score[:max_topk]):
            if i in used:
                continue
            if r[4] >= low_thr:
                cands_xyxy.append(_unbox(r))
                cands_scores.append(float(r[4]))
                used.add(i)
                if len(cands_xyxy) >= relax_cap:
                    break
    return cands_xyxy, cands_scores


def select_verified_candidate(
    verified: List[dict],
    tau_verify: float = 0.50,
    det_score_weight: float = 0.25,
) -> Optional[dict]:
    """Select the highest-scoring candidate passing CCV reliability threshold `tau_verify`."""
    passing = [v for v in verified if float(v["p_rel"]) >= float(tau_verify)]
    if not passing:
        return None
    return max(passing, key=lambda v: float(v["p_rel"]) + float(det_score_weight) * float(v["det_score"]))


def update_presence_hysteresis(
    active_lost: bool,
    jumped: bool,
    lost_streak: int,
    det_max: Optional[float],
    max_v_rel: Optional[float],
    p_rel_local: float,
    p_rel_ema: float,
    in_absent: bool,
    params: dict,
) -> Tuple[bool, bool]:
    """Decoupled causal presence/absence hysteresis state machine (Section 3.2, Eq. 6).

    Strictly read-only with respect to predicted boxes and template state, enabling
    both continuous-box and empty-on-absent deployment with identical weights.

    Returns:
        `(present, next_in_absent)`.
    """
    if not bool(params.get("enable_presence_gating", True)):
        return True, False
    if (not active_lost) or jumped:
        return True, False

    tau_recover = float(params.get("presence_tau_recover", 0.50))
    if float(p_rel_local) >= tau_recover:
        return True, False

    tau_abs = float(params["tau_abs"])
    tau_verify = float(params["tau_verify"])
    k_enter = int(params.get("presence_k_enter", 1))
    tau_rel_abs = float(params.get("presence_tau_rel_abs", 0.35))
    tau_ema_abs = params.get("presence_tau_ema_abs", 0.60)
    latched = bool(params.get("presence_latched", True))

    enter_ok = (
        det_max is not None
        and float(det_max) < tau_abs
        and (max_v_rel is None or float(max_v_rel) < tau_verify)
        and int(lost_streak) >= k_enter
        and float(p_rel_local) < tau_rel_abs
        and (tau_ema_abs is None or float(p_rel_ema) < float(tau_ema_abs))
    )
    if latched:
        if in_absent or enter_ok:
            return False, True
        return True, False
    return (False, False) if enter_ok else (True, False)
