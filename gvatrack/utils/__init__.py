"""Evaluation metrics (OPE AUC/P/NP, State Accuracy mSA, paired cluster bootstrap)."""

from .metrics import (
    aggregate_sequence_metrics,
    box_iou_single,
    compute_jump_events_audit,
    compute_presence_confusion,
    evaluate_sequence,
    paired_cluster_bootstrap,
)

__all__ = [
    "aggregate_sequence_metrics",
    "box_iou_single",
    "compute_jump_events_audit",
    "compute_presence_confusion",
    "evaluate_sequence",
    "paired_cluster_bootstrap",
]
