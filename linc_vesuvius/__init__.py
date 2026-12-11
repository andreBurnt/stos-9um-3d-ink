"""LINC Vesuvius toolkit: Lift9 3D ink detection (Vesuvius Challenge Track A)."""

from linc_vesuvius.guard import (
    CLEAN_TRAINING_SCROLLS,
    EVAL_ONLY_SCROLLS,
    RESERVED_REGIONS,
    GuardError,
    canonical_scroll_id,
    check_infer_crop_edge,
    check_z_range,
    guard_sha,
    verify_guard_sha,
)

__all__ = [
    "CLEAN_TRAINING_SCROLLS",
    "EVAL_ONLY_SCROLLS",
    "RESERVED_REGIONS",
    "GuardError",
    "canonical_scroll_id",
    "check_infer_crop_edge",
    "check_z_range",
    "guard_sha",
    "verify_guard_sha",
]
