"""Closed-loop GVATrack dual-branch inference runner."""

from .gvatrack_tracker import (
    VALID_MODES,
    GVATrackPreprocessor,
    extract_candidate_descriptors_batch,
    run_sequence,
    verify_candidates,
)

__all__ = [
    "VALID_MODES",
    "GVATrackPreprocessor",
    "extract_candidate_descriptors_batch",
    "run_sequence",
    "verify_candidates",
]
