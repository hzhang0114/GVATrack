"""Core GVATrack modules: TC-GRN (Sec. 3.1), CCV (Sec. 3.2), and AGT (Sec. 3.3)."""

from .agt import AGTTemplateController, CausalTrajectoryTracker
from .ccv import (
    CCVHead,
    load_ccv_head,
    select_candidates_from_dets,
    select_verified_candidate,
    update_presence_hysteresis,
)

_TC_GRN_EXPORTS = {
    "TCGRNDetector",
    "TCGRNEMA",
    "TCGRNLoss",
    "TCGRNPyramidAdapter",
    "box_iou_pairwise",
    "decode_topk_detections",
    "load_tc_grn",
    "probe_detector_structure",
}

__all__ = [
    "AGTTemplateController",
    "CausalTrajectoryTracker",
    "CCVHead",
    "load_ccv_head",
    "select_candidates_from_dets",
    "select_verified_candidate",
    "update_presence_hysteresis",
    *_TC_GRN_EXPORTS,
]


def __getattr__(name: str):
    if name in _TC_GRN_EXPORTS:
        from . import tc_grn

        return getattr(tc_grn, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
