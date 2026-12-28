"""Dataset loaders and source-group disjoint split manifests."""

from .splits import DEFAULT_SPLITS_DIR, group_partition, load_split_manifests

__all__ = [
    "DEFAULT_SPLITS_DIR",
    "CalibrationAuditDataset",
    "TCGRNTrainDataset",
    "build_cal_audit_items",
    "build_train_rollout_index",
    "crop_template_patch",
    "frame_path",
    "group_partition",
    "letterbox_full_frame",
    "load_image_rgb",
    "load_sequences",
    "load_split_manifests",
    "normalize_tensor",
]


def __getattr__(name: str):
    if name in __all__:
        from . import datasets

        return getattr(datasets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
