"""Fail-closed legal & provenance guard for the Vesuvius Challenge 3D Ink Detection Prize.

Enforces three hard invariants:
1. Zero overlap with the 13 Grand Prize 2027 reserved highest-z thirds (with explicit safety margin).
2. Zero training leakage onto the held-out evaluation scroll (PHerc0841); training is allowlist-only.
3. Fail-closed on unknown scrolls, corrupted provenance manifests, or missing guard_sha hashes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DATA_PATH = Path(__file__).with_name("reserved_regions.json")

# Safety margin in native voxels: half max 256^3 crop (128) + bag half-length (4) + interpolation pad (2)
DEFAULT_MARGIN_VOXELS = 134

# Max 3D Ink Prize inference crop physical edge length in micrometers (2.5 mm)
MAX_INFER_EDGE_UM = 2500.0


class GuardError(RuntimeError):
    """Raised whenever a scroll, crop, or dataset violates prize provenance rules."""


@dataclass(frozen=True)
class ReservedSpec:
    scroll: str
    volume: str
    voxel_um: float
    shape_zyx: tuple[int, int, int]
    z_reserved_start: int
    z_reserved_end: int


def canonical_scroll_id(raw: str) -> str:
    """Normalize scroll identifiers such as '0139', 'pherc0139', 'PHerc. 0139', '0009B' -> 'PHerc0139'."""
    if not isinstance(raw, str) or not raw.strip():
        raise GuardError(f"Empty or invalid scroll id: {raw!r}")
    s = re.sub(r"[\s._-]+", "", raw.strip())
    low = s.lower()
    if low == "phercparis4" or low == "paris4":
        return "PHercParis4"
    if low.startswith("pherc"):
        rest = s[5:]
    else:
        rest = s
    # Match digits + optional trailing suffix (e.g. 0500P2, 0009B, 0343P)
    m = re.fullmatch(r"(\d+)([A-Za-z]\d*|[A-Za-z]*)", rest)
    if not m:
        raise GuardError(f"Cannot canonicalize scroll id: {raw!r}")
    num_str, suffix = m.group(1), m.group(2).upper()
    if len(num_str) < 4:
        num_str = num_str.zfill(4)
    return f"PHerc{num_str}{suffix}"


def _load_manifest() -> tuple[dict, str]:
    raw_bytes = DATA_PATH.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    doc = json.loads(raw_bytes.decode("utf-8"))
    reserved = doc.get("reserved_grand_prize_2027", {})
    if len(reserved) != 13:
        raise GuardError(f"Expected exactly 13 reserved Grand Prize regions, got {len(reserved)}")
    for scroll, entry in reserved.items():
        z_full = int(entry["shape_zyx"][0])
        expected_start = (2 * z_full) // 3
        if int(entry["z_reserved_start"]) != expected_start or int(entry["z_reserved_end"]) != z_full:
            raise GuardError(
                f"Reserved z-bounds mismatch for {scroll}: "
                f"[{entry['z_reserved_start']}, {entry['z_reserved_end']}) vs expected [{expected_start}, {z_full})"
            )
    return doc, sha


_MANIFEST, _GUARD_SHA = _load_manifest()

RESERVED_REGIONS: dict[str, ReservedSpec] = {
    k: ReservedSpec(
        scroll=k,
        volume=str(v["volume"]),
        voxel_um=float(v["voxel_um"]),
        shape_zyx=(int(v["shape_zyx"][0]), int(v["shape_zyx"][1]), int(v["shape_zyx"][2])),
        z_reserved_start=int(v["z_reserved_start"]),
        z_reserved_end=int(v["z_reserved_end"]),
    )
    for k, v in _MANIFEST["reserved_grand_prize_2027"].items()
}

CLEAN_TRAINING_SCROLLS: frozenset[str] = frozenset(_MANIFEST["clean_training_scrolls"].keys())
EVAL_ONLY_SCROLLS: frozenset[str] = frozenset(_MANIFEST["eval_only_scrolls"].keys())
ALL_KNOWN_SCROLLS: frozenset[str] = (
    frozenset(RESERVED_REGIONS.keys())
    | CLEAN_TRAINING_SCROLLS
    | EVAL_ONLY_SCROLLS
)


def guard_sha() -> str:
    """Return SHA-256 of the pinned reserved_regions.json + guard rules."""
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    return f"{_GUARD_SHA[:16]}-{code_hash}"


def verify_guard_sha(stamped_sha: str | None) -> None:
    if not stamped_sha or stamped_sha != guard_sha():
        raise GuardError(
            f"Stale or missing guard_sha on dataset: got {stamped_sha!r}, expected {guard_sha()!r}"
        )


def check_z_range(
    scroll: str,
    z_lo: float,
    z_hi: float,
    voxel_um: float,
    *,
    purpose: Literal["train", "val", "eval0841", "infer_reserved"] = "train",
    margin_voxels: int = DEFAULT_MARGIN_VOXELS,
) -> tuple[float, float]:
    """Verify that [z_lo, z_hi] at `voxel_um` does not violate reserved/split rules.

    Returns (z_lo_native, z_hi_native) in native volume voxels on success; raises GuardError on violation.
    """
    if not (math.isfinite(z_lo) and math.isfinite(z_hi) and math.isfinite(voxel_um) and voxel_um > 0):
        raise GuardError(f"Non-finite z-range or voxel_um: z=[{z_lo}, {z_hi}], voxel_um={voxel_um}")
    if z_hi < z_lo:
        raise GuardError(f"Inverted z-range: [{z_lo}, {z_hi}]")

    cid = canonical_scroll_id(scroll)
    if cid not in ALL_KNOWN_SCROLLS:
        raise GuardError(f"Fail-closed: unknown scroll {scroll!r} (canonical={cid!r}) not in manifest")

    if purpose in ("train", "val"):
        if cid in EVAL_ONLY_SCROLLS:
            raise GuardError(f"Leakage blocked: {cid} is eval-only and forbidden in {purpose}")

    if purpose == "eval0841" and cid != "PHerc0841":
        raise GuardError(f"eval0841 split expects PHerc0841, got {cid}")

    spec = RESERVED_REGIONS.get(cid)
    if spec is None:
        return (float(z_lo), float(z_hi))

    # Convert [z_lo, z_hi] to the reserved scroll's native scan voxels using exact full-precision ratio
    scale = voxel_um / spec.voxel_um
    z_lo_nat = (z_lo + 0.5) * scale - 0.5
    z_hi_nat = (z_hi + 0.5) * scale - 0.5

    if purpose in ("train", "val"):
        limit = spec.z_reserved_start - margin_voxels
        if z_hi_nat >= limit:
            raise GuardError(
                f"Reserved z-third violation on {cid} ({purpose}): "
                f"z_hi_native={z_hi_nat:.1f} >= allowed limit {limit} "
                f"(reserved starts at {spec.z_reserved_start}, margin={margin_voxels})"
            )

    return (z_lo_nat, z_hi_nat)


def check_infer_crop_edge(crop_shape_zyx: tuple[int, int, int], voxel_um: float) -> None:
    """Enforce the 3D Ink Detection Prize <= 2.5 mm physical crop edge limit at inference."""
    if not (math.isfinite(voxel_um) and voxel_um > 0):
        raise GuardError(f"Invalid voxel_um={voxel_um}")
    for axis_name, n in zip(("z", "y", "x"), crop_shape_zyx):
        if n <= 0:
            raise GuardError(f"Non-positive crop size on axis {axis_name}: {n}")
        edge_um = n * voxel_um
        if edge_um > MAX_INFER_EDGE_UM:
            raise GuardError(
                f"Inference crop exceeds 2.5 mm limit on axis {axis_name}: "
                f"{n} vox * {voxel_um:.4f} um = {edge_um:.1f} um > {MAX_INFER_EDGE_UM:.1f} um"
            )
