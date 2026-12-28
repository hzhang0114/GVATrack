"""Anchor-Gated Template Update (AGT) controller and causal reliability tracker (Section 3.3).

Zero trainable parameters: uses only NumPy and Python standard library so all
gating, hysteresis, and reset invariants can be verified without GPU dependencies.
"""

from collections import deque
from typing import Dict, List, Optional, Sequence

import numpy as np


def box_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = [float(v) for v in a]
    bx, by, bw, bh = [float(v) for v in b]
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / max(aw * ah + bw * bh - inter, 1e-9)


class CausalTrajectoryTracker:
    """Tracks EMA-smoothed CCV reliability and consecutive high-reliability streak.

    On global resynchronization (`jumped=True`), resets the EMA directly to the
    accepted candidate's reliability score (Section 3.2, dashed line in Fig. 4).
    """

    def __init__(
        self,
        window: int = 10,
        ema_alpha: float = 0.4,
        stable_thresh: float = 0.70,
        norm_jump_frames: float = 50.0,
    ):
        self.window = int(window)
        self.ema_alpha = float(ema_alpha)
        self.stable_thresh = float(stable_thresh)
        self.norm_jump_frames = float(norm_jump_frames)
        self.reset(init_box=None)

    def reset(self, init_box: Optional[Sequence[float]] = None):
        self.p_rel_hist: deque = deque(maxlen=self.window)
        self.p_rel_ema: float = 1.0
        self.stable_streak: int = 0
        self.since_jump: int = 0
        self.prev_box: Optional[List[float]] = [float(v) for v in init_box] if init_box is not None else None
        self.iou_prev: float = 1.0

    def update(self, p_rel: float, box: Sequence[float], jumped: bool = False) -> Dict[str, float]:
        p_val = float(p_rel)
        box_f = [float(v) for v in box]
        if jumped:
            self.p_rel_hist.clear()
            self.p_rel_hist.append(p_val)
            self.p_rel_ema = p_val
            self.stable_streak = 1 if p_val >= self.stable_thresh else 0
            self.since_jump = 0
            self.iou_prev = 1.0
            self.prev_box = box_f
            return {
                "p_rel_ema": float(self.p_rel_ema),
                "p_rel_delta": 0.0,
                "stable_streak": float(self.stable_streak),
                "iou_prev": float(self.iou_prev),
                "since_jump_frac": 0.0,
            }

        prev_recent = list(self.p_rel_hist)[-5:]
        recent_mean = float(np.mean(prev_recent)) if prev_recent else self.p_rel_ema
        self.p_rel_ema = self.ema_alpha * p_val + (1.0 - self.ema_alpha) * self.p_rel_ema
        self.p_rel_hist.append(p_val)
        if p_val >= self.stable_thresh:
            self.stable_streak += 1
        else:
            self.stable_streak = 0
        self.since_jump += 1
        self.iou_prev = box_iou_xywh(self.prev_box, box_f) if self.prev_box is not None else 1.0
        self.prev_box = box_f
        delta = p_val - recent_mean
        return {
            "p_rel_ema": float(self.p_rel_ema),
            "p_rel_delta": float(delta),
            "stable_streak": float(self.stable_streak),
            "iou_prev": float(self.iou_prev),
            "since_jump_frac": float(min(1.0, self.since_jump / self.norm_jump_frames)),
        }


class AGTTemplateController:
    """Anchor-Gated Template update policy (Section 3.3, Eq. 7).

    Supported policies (matching Table 5):
      - `fixed_z0`: never updates online template (always initial anchor `z0`).
      - `agt_150` (GVATrack default): minimum interval 150 frames,
        reliability >= `tau_tpl`, consecutive stable streak >= `min_stable_streak`,
        and anchor cosine similarity >= `tau_anchor` (0.55).
      - `agt_60`: same anchor-gated rules with minimum interval 60 frames.
    """

    VALID_POLICIES = ("fixed_z0", "agt_150", "agt_60")

    def __init__(
        self,
        policy: str = "agt_150",
        tau_tpl: float = 0.8931000232696533,
        tau_anchor: float = 0.55,
        min_stable_streak: int = 5,
    ):
        if policy not in self.VALID_POLICIES:
            raise ValueError(f"Unknown template policy {policy}; expected one of {self.VALID_POLICIES}")
        self.policy = policy
        self.tau_tpl = float(tau_tpl)
        self.tau_anchor = float(tau_anchor)
        self.min_stable_streak = int(min_stable_streak)
        self.interval = 0 if policy == "fixed_z0" else (150 if policy == "agt_150" else 60)
        self.last_update_frame = 0

    def reset_on_jump(self, frame_id: int):
        """Priority reset on global resynchronization: restarts minimum interval counter."""
        self.last_update_frame = int(frame_id)

    def should_update(
        self,
        frame_id: int,
        active_lost: bool,
        cooldown: int,
        p_rel_local: float,
        stable_streak: int,
        cos_cur_z0: Optional[float],
    ) -> bool:
        if self.policy == "fixed_z0":
            return False
        if active_lost or cooldown > 0:
            return False
        if (int(frame_id) - self.last_update_frame) < self.interval:
            return False
        if float(p_rel_local) < self.tau_tpl or int(stable_streak) < self.min_stable_streak:
            return False
        if cos_cur_z0 is not None and float(cos_cur_z0) < self.tau_anchor:
            return False
        return True

    def mark_updated(self, frame_id: int):
        self.last_update_frame = int(frame_id)
