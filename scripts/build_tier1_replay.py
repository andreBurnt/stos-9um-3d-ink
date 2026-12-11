#!/usr/bin/env python3
"""Tier-1 synthetic 9 um replay data prep for Lift9 v7 (Track A, public scrolls only).

Implements docs/FABLE_V6_BREAKTHROUGH_AUDIT.md section 3.5 "Tier 1: synthetic 9 um replay":

1. Fetches the upstream human 3D scribble labels (``stos_ink_labels.parquet``) anonymously from the
   public Hugging Face bucket ``hf://buckets/scrollprize/datasets/stos`` and verifies SHA-256 against both
   the bucket's ``SHA256SUMS`` and the hashes pinned below (fail-closed on upstream drift).
2. Splits by scroll with a hard allowlist: PHerc1667, PHerc0139, PHercParis4, PHerc0009B, PHerc0500P2 ->
   ``train``; PHerc0814 -> ``val`` (written to a separate file). Eval-only scrolls (PHerc0841) are dropped
   and any scroll outside the allowlist raises ``GuardError``. Every row's z envelope (and therefore every
   point) goes through ``guard.check_z_range`` with ``purpose="train"``/``"val"``, plus a vectorised
   per-point finiteness and level-0/level-2 bounds check.
3. Rescales level-0 coordinates to OME-Zarr level 2 with ``p_L2 = (p_L0 - 1.5) / 4``. Level 2 of every
   Open Data CT pyramid is a two-stage 2x2x2 mean (``round_half_even``), so level-2 voxel ``j`` covers
   level-0 voxels ``4j .. 4j+3`` and is centred at ``4j + 1.5``. The builder re-verifies this bit-exactly
   against the voxel data of each volume (``--no-verify-convention`` skips it).
   Points are deduplicated per scribble row on the level-2 grid (centroid of the members, first-occurrence
   order kept so seed polylines stay ordered), and level-2 voxels holding both ``ink`` and a negative label
   are dropped (upstream ``_dedup_drop_contested`` semantics). ``tube_radius = 0`` is intended at load.
4. Estimates the extra Gaussian PSF blur and the white-noise floor that separate PHerc0139's native
   9.362 um scan from its 2.399 um scan's level 2 (9.596 um), by matching radially averaged power spectra
   of papyrus-filled crops (CPU only: numpy/scipy, no torch, so no MPS contention):

       S_native(f) = c * exp(-4 pi^2 sigma^2 f^2) * S_L2(f) + n0        (f in cycles/um)

   The audit's linear form ``ln[S_native/S_L2] = -4 pi^2 sigma^2 f^2 + const`` over k in [0.05, 0.25]
   cycles/voxel is reported too. Crop-bootstrap CIs and a closed-loop check (blur + noise applied to the
   level-2 crops must flatten the spectral residual) are included.

Outputs (default ``$VESUVIUS_DATA/data/tier1_replay``):
  manifest.json               upstream ``stos.data.load_manifest``-compatible (``scrolls`` = train only,
                              ``val_scrolls`` = PHerc0814), ``resolution: 2``, guard_sha-stamped
  labels_L2_train.parquet     zstd, upstream label schema + ``split``/``n_points_l0``, one row group/scroll
  labels_L2_val.parquet       PHerc0814 only
  psd_calibration.json        sigma / noise fit, CIs, closed-loop check, augmentation recipe

Usage::

    PYTHONPATH=. \\
      python scripts/build_tier1_replay.py
    # quick end-to-end check into a scratch directory
    ... scripts/build_tier1_replay.py --smoke --out-dir /tmp/tier1_smoke
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from linc_vesuvius import guard  # noqa: E402
from linc_vesuvius.guard import GuardError, canonical_scroll_id, check_z_range, guard_sha, verify_guard_sha  # noqa: E402

# --------------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------------

SCHEMA = "tier1_replay/v1"
UPSTREAM_BUCKET_URI = "hf://buckets/scrollprize/datasets/stos"
UPSTREAM_RESOLVE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/stos"
UPSTREAM_TREE_API = "https://huggingface.co/api/buckets/scrollprize/datasets/tree/stos"
UPSTREAM_FILES = ("SHA256SUMS", "manifest.json", "README.md", "stos_ink_labels.parquet")
# Pinned 2026-12-05 upload (verified 2026-12-10). A different upstream file is refused unless
# --allow-upstream-update is passed, so a silent relabel can never flow into training.
PINNED_SHA256 = {
    "stos_ink_labels.parquet": "cca25004a999cf847677d3979f6c4ab192ee7705f20236da3703e9bdae3151b8",
    "manifest.json": "a2814352549a82e978d32ca9bc60a49febf8dc46255239007985b62ba5371f42",
    "README.md": "6b508d71d275642b2dc806e6a31eb7d128bc8bebe699c893b459340c9c05227f",
}
HTTP_HEADERS = {"User-Agent": "tier1-replay-builder/1.0"}

TRAIN_SCROLLS = ("PHerc1667", "PHerc0139", "PHercParis4", "PHerc0009B", "PHerc0500P2")
VAL_SCROLLS = ("PHerc0814",)
CATEGORIES = ("ink", "no_ink", "verso", "verso_fibre", "air")

L2_LEVEL = 2
L2_FACTOR = 4.0
L2_OFFSET = (L2_FACTOR - 1.0) / 2.0  # 1.5: centre of a 4-voxel block-reduced cell in level-0 voxels
CHUNK = 128

PSD_SCROLL = "PHerc0139"
PSD_NATIVE_VOLUME = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr"
)
DEFAULT_NATIVE_CENTERS = os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "data/lift9/stos_by_scroll/PHerc0139_9um_scribbles.parquet")
DEFAULT_OUT = os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "data/tier1_replay")
DEFAULT_CACHE = os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "cache/tier1_zarr")

LIN_BAND = (0.05, 0.25)  # cycles / native voxel (audit section 3.5)
JOINT_BAND_LO = 0.05
HF_BAND = (0.40, 0.47)  # cycles / native voxel, for the direct noise-floor read-out

_VOXEL_RE = re.compile(r"-(\d+(?:\.\d+)?)um-")


def peak_rss_gb() -> float:
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6  # bytes on macOS, KiB on Linux


def log(msg: str) -> None:
    print(f"[tier1 {time.strftime('%H:%M:%S')} peak {peak_rss_gb():.1f}GB] {msg}", flush=True)


# --------------------------------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------------------------------


def l0_to_l2(p_l0: np.ndarray) -> np.ndarray:
    """Level-0 voxel coordinates -> OME-Zarr level-2 voxel coordinates (``(p - 1.5) / 4``)."""
    return (np.asarray(p_l0, dtype=np.float64) - L2_OFFSET) / L2_FACTOR


def l2_to_l0(p_l2: np.ndarray) -> np.ndarray:
    return np.asarray(p_l2, dtype=np.float64) * L2_FACTOR + L2_OFFSET


def pyramid_shape(shape_l0: Sequence[int], level: int) -> tuple[int, ...]:
    """Shape of a 2x block-reduced pyramid level (each level is ceil(previous / 2))."""
    out = [int(s) for s in shape_l0]
    for _ in range(level):
        out = [(s + 1) // 2 for s in out]
    return tuple(out)


def voxel_um_from_url(url: str) -> float:
    m = _VOXEL_RE.search(url)
    if not m:
        raise ValueError(f"cannot parse voxel size from volume URL {url!r}")
    return float(m.group(1))


def round_half_even_box_mean(a: np.ndarray, f: int) -> np.ndarray:
    """Open Data pyramid reduction: mean over f^3 blocks, rounded half-to-even (numpy rint)."""
    d, h, w = (s // f for s in a.shape)
    b = a[: d * f, : h * f, : w * f].astype(np.float64).reshape(d, f, h, f, w, f).mean(axis=(1, 3, 5))
    return np.rint(b)


def l2_convention_stats(a0: np.ndarray, a1: np.ndarray, a2: np.ndarray, pad: int = 4) -> dict[str, Any]:
    """Compare a level-2 block against its level-0/level-1 sources.

    ``a2`` covers level-2 voxels ``j0 .. j0+n``; ``a1`` covers level-1 voxels ``2*j0 .. 2*j0+2n``; ``a0``
    covers level-0 voxels ``4*j0 - pad .. 4*j0 + 4n + pad``. A 4^3 box mean at zero shift aligns level-2
    voxel j with level-0 voxels 4j..4j+3, i.e. centre 4j + 1.5.
    """
    n = a2.shape[0]
    a0f, a2f = a0.astype(np.float64), a2.astype(np.float64)
    shifts = []
    for dz in range(-2, 3):
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                s = (pad + dz, pad + dy, pad + dx)
                b = a0f[s[0] : s[0] + 4 * n, s[1] : s[1] + 4 * n, s[2] : s[2] + 4 * n]
                b = b.reshape(n, 4, n, 4, n, 4).mean(axis=(1, 3, 5))
                shifts.append((float(np.abs(b - a2f).mean()), (dz, dy, dx)))
    shifts.sort()
    core0 = a0[pad : pad + 4 * n, pad : pad + 4 * n, pad : pad + 4 * n]
    l1_pred = round_half_even_box_mean(core0, 2)
    l2_pred = round_half_even_box_mean(a1, 2)
    sub = a0f[pad : pad + 4 * n : 4, pad : pad + 4 * n : 4, pad : pad + 4 * n : 4]
    with np.errstate(invalid="ignore"):
        r_stride = float(np.corrcoef(sub.ravel(), a2f.ravel())[0, 1])
    return {
        "best_shift_l0": list(shifts[0][1]),
        "mae_shift0": next(m for m, s in shifts if s == (0, 0, 0)),
        "mae_next_best": shifts[1][0],
        "l1_exact_frac": float(np.mean(l1_pred == a1)),
        "l2_exact_frac": float(np.mean(l2_pred == a2)),
        "stride4_subsample_r": r_stride,
        "block_l2_voxels": int(n),
    }


# --------------------------------------------------------------------------------------------------
# Guard
# --------------------------------------------------------------------------------------------------


def split_for_scroll(raw: str) -> str | None:
    """Return ``"train"``/``"val"`` for allowlisted scrolls, ``None`` for eval-only scrolls (dropped).

    Anything else raises ``GuardError`` (fail-closed): reserved Grand Prize scrolls
    (a different scan's z cannot be mapped onto the reserved scan's thirds) and unknown scrolls.
    """
    cid = canonical_scroll_id(raw)
    if cid in guard.EVAL_ONLY_SCROLLS:
        return None
    if cid in guard.RESERVED_REGIONS:
        raise GuardError(f"Reserved Grand Prize scroll {cid} is not supported by Tier-1 replay")
    if cid in VAL_SCROLLS:
        return "val"
    if cid in TRAIN_SCROLLS:
        return "train"
    raise GuardError(f"Fail-closed: scroll {raw!r} (canonical {cid!r}) is not on the Tier-1 allowlist")


def guard_points(
    scroll: str,
    purpose: str,
    points_l2: np.ndarray,
    counts: np.ndarray,
    *,
    voxel_um_l0: float,
    shape_l0: Sequence[int],
    shape_l2: Sequence[int],
) -> dict[str, Any]:
    """Fail-closed checks on every point of one scroll; returns a small audit record.

    ``check_z_range`` is a monotone threshold on each z envelope, so checking every row's
    ``[z_min, z_max]`` (and the scroll's) is exactly equivalent to checking every point individually.
    Both the level-2 and the equivalent level-0 envelopes are checked.
    """
    if purpose not in ("train", "val"):
        raise GuardError(f"unexpected purpose {purpose!r}")
    if canonical_scroll_id(scroll) in guard.EVAL_ONLY_SCROLLS:
        raise GuardError(f"{scroll} is eval-only")
    pts = np.asarray(points_l2)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) != int(np.sum(counts)):
        raise GuardError(f"{scroll}: malformed points array {pts.shape} vs counts sum {int(np.sum(counts))}")
    if len(pts) == 0:
        raise GuardError(f"{scroll}: no points left")
    if not np.isfinite(pts).all():
        raise GuardError(f"{scroll}: non-finite level-2 coordinates")
    hi_l2 = np.asarray(shape_l2, dtype=np.float64) - 0.5
    if (pts < -0.5).any() or (pts > hi_l2).any():
        raise GuardError(f"{scroll}: level-2 point outside volume {tuple(shape_l2)}")
    p0 = l2_to_l0(pts)
    hi_l0 = np.asarray(shape_l0, dtype=np.float64) - 0.5
    if (p0 < -0.5).any() or (p0 > hi_l0).any():
        raise GuardError(f"{scroll}: level-0 point outside volume {tuple(shape_l0)}")

    voxel_um_l2 = voxel_um_l0 * L2_FACTOR
    nz = np.asarray(counts) > 0
    starts = np.r_[0, np.cumsum(counts)[:-1]][nz]
    z = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    zmin_r = np.minimum.reduceat(z, starts)
    zmax_r = np.maximum.reduceat(z, starts)
    for lo, hi in zip(zmin_r.tolist(), zmax_r.tolist()):
        check_z_range(scroll, lo, hi, voxel_um_l2, purpose=purpose)  # raises GuardError
    zlo, zhi = float(z.min()), float(z.max())
    check_z_range(scroll, zlo, zhi, voxel_um_l2, purpose=purpose)
    check_z_range(scroll, float(l2_to_l0(zlo)), float(l2_to_l0(zhi)), voxel_um_l0, purpose=purpose)
    return {
        "purpose": purpose,
        "rows_checked": int(nz.sum()),
        "points_checked": int(len(pts)),
        "z_l2_range": [zlo, zhi],
        "z_l0_range": [float(l2_to_l0(zlo)), float(l2_to_l0(zhi))],
        "reserved_region": canonical_scroll_id(scroll) in guard.RESERVED_REGIONS,
        "status": "pass",
    }


# --------------------------------------------------------------------------------------------------
# Upstream download
# --------------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def _http_download(url: str, dest: Path, timeout: float = 120.0) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
        while True:
            block = resp.read(1 << 23)
            if not block:
                break
            out.write(block)
    os.replace(tmp, dest)


def probe_upstream_tree(timeout: float = 30.0) -> list[dict[str, Any]] | None:
    """Anonymous listing of the bucket prefix (``None`` when offline)."""
    try:
        req = urllib.request.Request(UPSTREAM_TREE_API, headers=HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        return [{"path": e["path"], "size": int(e.get("size", 0)), "type": e.get("type")} for e in entries]
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        log(f"upstream tree probe failed ({exc}); continuing with local files")
        return None


def parse_sha256sums(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def fetch_upstream(upstream_dir: Path, *, offline: bool, allow_update: bool) -> dict[str, Any]:
    upstream_dir.mkdir(parents=True, exist_ok=True)
    sums_path = upstream_dir / "SHA256SUMS"
    if not offline:
        _http_download(f"{UPSTREAM_RESOLVE}/SHA256SUMS", sums_path)
    if not sums_path.exists():
        raise FileNotFoundError(f"{sums_path} missing (run once without --offline)")
    sums = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    records: dict[str, Any] = {}
    for name in UPSTREAM_FILES:
        if name == "SHA256SUMS":
            continue
        dest = upstream_dir / name
        expected = sums.get(name)
        if expected is None:
            raise GuardError(f"upstream SHA256SUMS has no entry for {name}")
        pinned = PINNED_SHA256.get(name)
        if pinned and expected != pinned and not allow_update:
            raise GuardError(
                f"upstream {name} changed: SHA256SUMS={expected} pinned={pinned}; "
                "review the new labels, then re-run with --allow-upstream-update"
            )
        have = sha256_file(dest) if dest.exists() else None
        if have != expected:
            if offline:
                raise FileNotFoundError(f"{dest} missing or stale and --offline was given")
            log(f"downloading {UPSTREAM_RESOLVE}/{name}")
            t0 = time.time()
            _http_download(f"{UPSTREAM_RESOLVE}/{name}", dest, timeout=900.0)
            have = sha256_file(dest)
            log(f"  {dest.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s")
        if have != expected:
            raise GuardError(f"SHA-256 mismatch for {dest}: {have} != {expected}")
        records[name] = {
            "url": f"{UPSTREAM_RESOLVE}/{name}",
            "path": str(dest),
            "size": dest.stat().st_size,
            "sha256": have,
            "pinned": have == pinned if pinned else None,
        }
    return records


# --------------------------------------------------------------------------------------------------
# Volumes
# --------------------------------------------------------------------------------------------------


def open_pyramid(url: str, cache_dir: str | None):
    from vc_reader.reader.zarr_group import open_group

    return open_group(url, cache_dir=cache_dir) if cache_dir else open_group(url)


@dataclass
class VolumeInfo:
    scroll: str
    url: str
    voxel_um_l0: float
    shape_l0: tuple[int, int, int]
    shape_l2: tuple[int, int, int]
    placement_l2: dict[str, list[float]]
    convention: dict[str, Any] | None

    @property
    def voxel_um_l2(self) -> float:
        return self.voxel_um_l0 * L2_FACTOR


def check_l2_convention(group, center_l0: Sequence[float], n: int = 16, pad: int = 4) -> dict[str, Any]:
    l0, l1, l2 = group.level(0), group.level(1), group.level(2)
    shape2 = np.array(l2.shape)
    j0 = np.floor(l0_to_l2(np.asarray(center_l0))).astype(np.int64) - n // 2
    j0 = np.clip(j0, 2, shape2 - n - 2)
    a2 = l2.read(tuple(slice(int(j), int(j) + n) for j in j0))
    a1 = l1.read(tuple(slice(int(2 * j), int(2 * j) + 2 * n) for j in j0))
    a0 = l0.read(tuple(slice(int(4 * j) - pad, int(4 * j) + 4 * n + pad) for j in j0))
    stats = l2_convention_stats(a0, a1, a2, pad=pad)
    stats["block_origin_l2"] = [int(j) for j in j0]
    stats["block_l2_mean"] = float(a2.mean())
    ok = (
        stats["best_shift_l0"] == [0, 0, 0]
        and stats["l1_exact_frac"] >= 0.999
        and stats["l2_exact_frac"] >= 0.999
        and float(a2.std()) > 0
    )
    stats["status"] = "pass" if ok else "FAIL"
    return stats


def inspect_volume(
    scroll: str, url: str, cache_dir: str | None, *, verify_center_l0: Sequence[float] | None
) -> VolumeInfo:
    g = open_pyramid(url, cache_dir)
    shape0 = tuple(int(s) for s in g.level(0).shape)
    shape2 = tuple(int(s) for s in g.level(L2_LEVEL).shape)
    scale, offset = g.placement(str(L2_LEVEL))
    if tuple(scale) != (L2_FACTOR,) * 3 or tuple(offset) != (L2_OFFSET,) * 3:
        raise GuardError(f"{url}: level-2 placement {scale}/{offset} is not block-reduced 4x (+1.5)")
    if shape2 != pyramid_shape(shape0, L2_LEVEL):
        raise GuardError(f"{url}: level-2 shape {shape2} != ceil-pyramid of {shape0}")
    conv = None
    if verify_center_l0 is not None:
        conv = check_l2_convention(g, verify_center_l0)
        if conv["status"] != "pass":
            raise GuardError(f"{url}: level-2 voxel convention check failed: {conv}")
    return VolumeInfo(
        scroll=scroll,
        url=url,
        voxel_um_l0=voxel_um_from_url(url),
        shape_l0=shape0,  # type: ignore[arg-type]
        shape_l2=shape2,  # type: ignore[arg-type]
        placement_l2={"scale": [float(s) for s in scale], "offset": [float(o) for o in offset]},
        convention=conv,
    )


# --------------------------------------------------------------------------------------------------
# Label conversion
# --------------------------------------------------------------------------------------------------

_VOX_BITS = 15  # level-2 axes are < 32768 for every Open Data scan in scope
_ROW_BITS = 63 - 3 * _VOX_BITS  # 18


def _voxel_keys(vox: np.ndarray) -> np.ndarray:
    if vox.size and (vox.min() < 0 or vox.max() >= (1 << _VOX_BITS)):
        raise GuardError("level-2 voxel index outside the 15-bit key range")
    return (vox[:, 0] << (2 * _VOX_BITS)) | (vox[:, 1] << _VOX_BITS) | vox[:, 2]


def dedup_rows_to_l2(points_l0: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map rows of level-0 points to level 2 and keep one point per (row, level-2 voxel).

    The kept point is the centroid of the row's members in that voxel (sub-voxel precise); points keep
    first-occurrence order within each row so seed polylines stay ordered. Returns
    ``(points_l2 float32 [U, 3], counts_l2 int64 [M])``.
    """
    counts = np.asarray(counts, dtype=np.int64)
    m = len(counts)
    if m >= (1 << _ROW_BITS):
        raise ValueError(f"too many rows in one batch: {m}")
    if len(points_l0) == 0:
        return np.zeros((0, 3), np.float32), np.zeros(m, np.int64)
    p = l0_to_l2(points_l0)
    vox = np.rint(p).astype(np.int64)
    row = np.repeat(np.arange(m, dtype=np.int64), counts)
    key = (row << (3 * _VOX_BITS)) | _voxel_keys(vox)
    uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
    n_u = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    cent = np.empty((len(uniq), 3), dtype=np.float64)
    for a in range(3):
        cent[:, a] = np.bincount(inv, weights=p[:, a], minlength=len(uniq)) / n_u
    order = np.argsort(first, kind="stable")
    urow = (uniq >> (3 * _VOX_BITS))[order]
    return cent[order].astype(np.float32), np.bincount(urow, minlength=m).astype(np.int64)


def drop_contested_voxels(
    points_l2: np.ndarray, counts: np.ndarray, ink_rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Drop every point whose level-2 voxel holds both ``ink`` and a negative label (any rows)."""
    counts = np.asarray(counts, dtype=np.int64)
    if len(points_l2) == 0:
        return points_l2, counts, {"contested_voxels": 0, "dropped_points": 0}
    ink_pts = np.repeat(np.asarray(ink_rows, dtype=bool), counts)
    key = _voxel_keys(np.rint(points_l2.astype(np.float64)).astype(np.int64))
    uniq, inv = np.unique(key, return_inverse=True)
    has_pos = np.zeros(len(uniq), bool)
    has_neg = np.zeros(len(uniq), bool)
    has_pos[inv[ink_pts]] = True
    has_neg[inv[~ink_pts]] = True
    contested = has_pos & has_neg
    keep = ~contested[inv]
    row = np.repeat(np.arange(len(counts)), counts)
    new_counts = np.bincount(row[keep], minlength=len(counts)).astype(np.int64)
    return (
        points_l2[keep],
        new_counts,
        {"contested_voxels": int(contested.sum()), "dropped_points": int((~keep).sum())},
    )


def _row_batches(counts: np.ndarray, max_points: int) -> list[tuple[int, int]]:
    out, start, acc = [], 0, 0
    for i, c in enumerate(counts.tolist()):
        if acc and acc + c > max_points:
            out.append((start, i))
            start, acc = i, 0
        acc += c
    if start < len(counts):
        out.append((start, len(counts)))
    return out


@dataclass
class ScrollResult:
    scroll: str
    split: str
    table: Any  # pyarrow.Table
    stats: dict[str, Any]


def _points_type():
    import pyarrow as pa

    return pa.list_(pa.field("element", pa.list_(pa.field("element", pa.float32()), 3)))


def _labels_schema(metadata: dict[str, str] | None = None):
    import pyarrow as pa

    return pa.schema(
        [
            ("scroll", pa.string()),
            ("split", pa.string()),
            ("scribble_id", pa.string()),
            ("label", pa.string()),
            ("grown", pa.bool_()),
            ("parent_id", pa.string()),
            ("n_points_l0", pa.int32()),
            ("points_zyx", _points_type()),
        ],
        metadata=metadata,
    )


def check_l0_points(scroll: str, points_l0: np.ndarray, shape_l0: Sequence[int]) -> None:
    """Fail-closed level-0 finiteness and bounds check, before any rounding."""
    if len(points_l0) and (
        not np.isfinite(points_l0).all()
        or (points_l0 < -0.5).any()
        or (points_l0 > np.asarray(shape_l0, dtype=np.float64) - 0.5).any()
    ):
        raise GuardError(f"{scroll}: level-0 point outside {tuple(shape_l0)} or non-finite")


def finalize_scroll(
    scroll: str,
    split: str,
    meta: dict[str, list],
    counts_l0: np.ndarray,
    pts: np.ndarray,
    cnts: np.ndarray,
    vol: VolumeInfo,
) -> ScrollResult:
    """Contested-voxel drop, guard and Arrow table for one scroll's per-row deduplicated level-2 points."""
    import pyarrow as pa

    if split_for_scroll(scroll) != split:
        raise GuardError(f"{scroll}: split {split!r} disagrees with the allowlist ({split_for_scroll(scroll)!r})")
    labels = meta["label"]
    bad = sorted({lab for lab in labels if lab not in CATEGORIES})
    if bad:
        raise GuardError(f"{scroll}: unknown label categories {bad}")
    counts_l0 = np.asarray(counts_l0, dtype=np.int64)
    n_dedup = int(len(pts))

    ink_rows = np.array([lab == "ink" for lab in labels], dtype=bool)
    pts, cnts, contested = drop_contested_voxels(pts, cnts, ink_rows)

    keep_rows = cnts > 0
    cnts_kept = cnts[keep_rows]  # points of empty rows are already gone
    audit = guard_points(
        scroll, split, pts, cnts_kept, voxel_um_l0=vol.voxel_um_l0, shape_l0=vol.shape_l0, shape_l2=vol.shape_l2
    )

    idx = np.flatnonzero(keep_rows)
    offsets = np.r_[0, np.cumsum(cnts_kept)].astype(np.int64)
    if offsets[-1] >= 2**31:
        raise ValueError(f"{scroll}: {offsets[-1]} level-2 points exceed int32 list offsets")
    values = pa.array(np.ascontiguousarray(pts, dtype=np.float32).ravel(), type=pa.float32())
    fsl = pa.FixedSizeListArray.from_arrays(values, type=_points_type().value_type)
    points_arr = pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), fsl, type=_points_type())

    def take(col: str) -> list:
        src = meta[col]
        return [src[i] for i in idx.tolist()]

    table = pa.Table.from_arrays(
        [
            pa.array([scroll] * len(idx), pa.string()),
            pa.array([split] * len(idx), pa.string()),
            pa.array(take("scribble_id"), pa.string()),
            pa.array(take("label"), pa.string()),
            pa.array(take("grown"), pa.bool_()),
            pa.array(take("parent_id"), pa.string()),
            pa.array(counts_l0[idx].astype(np.int32), pa.int32()),
            points_arr,
        ],
        schema=_labels_schema(),
    )

    lab_arr = np.array(labels, dtype=object)
    grown_arr = np.array(meta["grown"], dtype=bool)
    per_cat = {}
    for cat in CATEGORIES:
        sel = lab_arr == cat
        per_cat[cat] = {
            "rows_in": int(sel.sum()),
            "rows_out": int((sel & keep_rows).sum()),
            "points_l0": int(counts_l0[sel].sum()),
            "points_l2": int(cnts[sel].sum()),
        }
    stats = {
        "rows_in": len(labels),
        "rows_out": int(keep_rows.sum()),
        "rows_out_seed": int((keep_rows & ~grown_arr).sum()),
        "rows_out_grown": int((keep_rows & grown_arr).sum()),
        "points_l0": int(counts_l0.sum()),
        "points_l2_after_dedup": n_dedup,
        "points_l2_out": int(cnts_kept.sum()),
        "points_l2_out_seed": int(cnts[~grown_arr].sum()),
        "contested_voxels": contested["contested_voxels"],
        "contested_points_dropped": contested["dropped_points"],
        "categories": per_cat,
        "guard": audit,
    }
    return ScrollResult(scroll=scroll, split=split, table=table, stats=stats)


def convert_scroll(
    scroll: str,
    split: str,
    meta: dict[str, list],
    points_l0_rows: list[np.ndarray],
    vol: VolumeInfo,
    *,
    batch_points: int,
) -> ScrollResult:
    """In-memory convenience path: level-0 rows -> per-row level-2 dedup -> ``finalize_scroll``."""
    if split_for_scroll(scroll) != split:
        raise GuardError(f"{scroll}: split {split!r} disagrees with the allowlist ({split_for_scroll(scroll)!r})")
    counts_l0 = np.array([len(p) for p in points_l0_rows], dtype=np.int64)
    pts_parts, cnt_parts = [], []
    for a, b in _row_batches(counts_l0, batch_points):
        block = np.concatenate(points_l0_rows[a:b], axis=0) if b > a else np.zeros((0, 3), np.float32)
        check_l0_points(scroll, block, vol.shape_l0)
        p2, c2 = dedup_rows_to_l2(block, counts_l0[a:b])
        pts_parts.append(p2)
        cnt_parts.append(c2)
    pts = np.concatenate(pts_parts, axis=0) if pts_parts else np.zeros((0, 3), np.float32)
    cnts = np.concatenate(cnt_parts) if cnt_parts else np.zeros(0, np.int64)
    return finalize_scroll(scroll, split, meta, counts_l0, pts, cnts, vol)


@dataclass
class _ScrollAcc:
    split: str
    meta: dict[str, list]
    counts_l0: list[np.ndarray]
    pts: list[np.ndarray]
    cnts: list[np.ndarray]
    seed_pts_l2: list[np.ndarray]
    n_seed_rows: int = 0
    n_grown_rows: int = 0


META_COLUMNS = ("scribble_id", "label", "grown", "parent_id")


def stream_convert_upstream(
    path: Path,
    volume_for: Any,
    *,
    max_rows_per_scroll: int | None,
    batch_rows: int,
    batch_points: int = 4_000_000,
) -> tuple[dict[str, _ScrollAcc], dict[str, int], int]:
    """Stream the upstream parquet in record batches and deduplicate each row onto level 2 as it arrives.

    Peak memory is one record batch plus the (16-64x smaller) level-2 points. ``volume_for(cid)`` returns the
    scroll's ``VolumeInfo`` (shapes) for the level-0 bounds check. Returns per-scroll accumulators,
    eval-only row counts that were dropped, and the total upstream row count.
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    if not {"scroll", "label", "points_zyx"} <= names:
        raise KeyError(f"{path}: missing {{'scroll', 'label', 'points_zyx'}} - {names}")
    cols = ["scroll", *[c for c in META_COLUMNS if c in names], "points_zyx"]
    split_cache: dict[str, tuple[str, str | None]] = {}
    acc: dict[str, _ScrollAcc] = {}
    dropped: dict[str, int] = {}
    n_rows = 0
    k_seed_cap = max(1, (2 * max_rows_per_scroll) // 3) if max_rows_per_scroll else None
    for batch in pf.iter_batches(batch_size=batch_rows, columns=cols):
        n = batch.num_rows
        n_rows += n
        scrolls = batch.column("scroll").to_pylist()
        meta_b = {c: (batch.column(c).to_pylist() if c in names else [None] * n) for c in META_COLUMNS}
        if "grown" not in names:
            meta_b["grown"] = [False] * n
        col = batch.column("points_zyx")
        offs = col.offsets.to_numpy().astype(np.int64)
        offs = offs - offs[0]
        flat = col.flatten().flatten().to_numpy(zero_copy_only=False).reshape(-1, 3)
        groups: dict[str, list[int]] = {}
        for i, raw in enumerate(scrolls):
            if raw not in split_cache:
                split_cache[raw] = (canonical_scroll_id(raw), split_for_scroll(raw))  # raises off-allowlist
            cid, split = split_cache[raw]
            if split is None:
                dropped[cid] = dropped.get(cid, 0) + 1
                continue
            a = acc.get(cid)
            if a is None:
                a = acc[cid] = _ScrollAcc(split, {c: [] for c in META_COLUMNS}, [], [], [], [])
            if k_seed_cap is not None:
                if meta_b["grown"][i]:
                    if a.n_grown_rows >= max_rows_per_scroll - k_seed_cap:
                        continue
                elif a.n_seed_rows >= k_seed_cap:
                    continue
            if meta_b["grown"][i]:
                a.n_grown_rows += 1
            else:
                a.n_seed_rows += 1
            groups.setdefault(cid, []).append(i)
        for cid, rows_all in groups.items():
            a = acc[cid]
            vol = volume_for(cid)
            rows_arr = np.asarray(rows_all)
            counts_all = (offs[rows_arr + 1] - offs[rows_arr]).astype(np.int64)
            # bound the dedup temporaries (~110 B/point) by points, not rows: verso-wall rows are huge
            for lo, hi in _row_batches(counts_all, batch_points):
                rows, counts = rows_all[lo:hi], counts_all[lo:hi]
                block = np.concatenate([flat[offs[r] : offs[r + 1]] for r in rows], axis=0)
                check_l0_points(cid, block, vol.shape_l0)
                p2, c2 = dedup_rows_to_l2(block, counts)
                del block
                a.pts.append(p2)
                a.cnts.append(c2)
                a.counts_l0.append(counts)
                for c in META_COLUMNS:
                    a.meta[c].extend(meta_b[c][r] for r in rows)
                seed_mask = ~np.repeat(np.array([bool(meta_b["grown"][r]) for r in rows]), c2)
                if seed_mask.any():
                    a.seed_pts_l2.append(p2[seed_mask])
        del flat, col, batch
    return acc, dropped, n_rows


# --------------------------------------------------------------------------------------------------
# PSD calibration
# --------------------------------------------------------------------------------------------------


def hann3(n: int) -> np.ndarray:
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(n) + 0.5) / n)
    return w[:, None, None] * w[None, :, None] * w[None, None, :]


def radial_psd(crop: np.ndarray, window: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged power spectrum (intensity^2 per voxel; white noise of variance s^2 -> flat s^2).

    Returns ``(mean |k| per shell in cycles/voxel, psd)`` over shells of width 1/n up to 0.5.
    """
    from scipy import fft as sfft

    n = crop.shape[0]
    if crop.shape != (n, n, n):
        raise ValueError("cubic crops only")
    w = hann3(n) if window is None else window
    x = crop.astype(np.float64)
    x = x - (x * w).sum() / w.sum()
    spec = np.abs(sfft.fftn(x * w, workers=-1)) ** 2 / (w**2).sum()
    k1 = np.fft.fftfreq(n)
    kr = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k1[None, None, :] ** 2)
    nb = n // 2
    idx = np.floor(kr * n).astype(np.int64)
    sel = idx < nb
    sums = np.bincount(idx[sel], weights=spec[sel], minlength=nb)
    cnt = np.maximum(np.bincount(idx[sel], minlength=nb), 1)
    k_mean = np.bincount(idx[sel], weights=kr[sel], minlength=nb) / cnt
    return k_mean, sums / cnt


def otsu_threshold(values: np.ndarray) -> float:
    hist = np.bincount(np.asarray(values, dtype=np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * omega - mu) ** 2 / (omega * (1.0 - omega))
    return float(np.nanargmax(sb)) + 0.5


def central(a: np.ndarray, size: int) -> np.ndarray:
    o = [(s - size) // 2 for s in a.shape]
    return a[o[0] : o[0] + size, o[1] : o[1] + size, o[2] : o[2] + size]


def gate_crops(chunks: Sequence[np.ndarray], crop: int, min_papyrus: float) -> tuple[list[tuple[int, float]], float]:
    """Chunks inside the scroll mask (>= 99.5% non-zero central crop, >= 99% non-zero chunk; isolated zeros
    are dark air clipped to 0, large zero regions are mask boundaries whose step edges would dominate the
    spectrum), with papyrus fraction >= ``min_papyrus``.

    Papyrus = voxels at or above the Otsu threshold of the pooled candidates of this volume (scans differ in
    energy, so each volume gets its own threshold). Returns ``([(index, papyrus_frac), ...], threshold)``.
    """
    cents = [central(c, crop) for c in chunks]
    thr = otsu_threshold(np.concatenate([c.ravel()[::7] for c in cents])) if cents else 0.0
    out = []
    for i, (c, cc) in enumerate(zip(chunks, cents)):
        if np.mean(cc > 0) >= 0.995 and np.mean(c > 0) >= 0.99 and cc.std() > 0:
            pap = float(np.mean(cc >= thr))
            if pap >= min_papyrus:
                out.append((i, pap))
    return out, thr


def papyrus_match_target(frac_a: Sequence[float], frac_b: Sequence[float]) -> float | None:
    """Common papyrus fraction for two scans: mean of medians, clipped into the overlap of their ranges."""
    if not len(frac_a) or not len(frac_b):
        return None
    t = 0.5 * (float(np.median(frac_a)) + float(np.median(frac_b)))
    lo, hi = max(min(frac_a), min(frac_b)), min(max(frac_a), max(frac_b))
    return float(np.clip(t, lo, hi)) if lo <= hi else t


def select_crops(
    chunks: Sequence[np.ndarray], crop: int, n: int, min_papyrus: float, target: float | None = None
) -> tuple[list[int], dict]:
    """Pick ``n`` gated crops: highest papyrus fraction, or closest to ``target`` (content matching)."""
    passing, thr = gate_crops(chunks, crop, min_papyrus)
    if target is None:
        ranked = sorted(passing, key=lambda r: (-r[1], r[0]))
    else:
        ranked = sorted(passing, key=lambda r: (abs(r[1] - target), r[0]))
    chosen = [i for i, _ in ranked[:n]]
    fr = dict(passing)
    info = {
        "otsu_threshold_uint8": thr,
        "candidates": len(chunks),
        "passing_gate": len(passing),
        "papyrus_frac_passing_median": float(np.median([f for _, f in passing])) if passing else None,
        "target_papyrus_frac": target,
        "chosen": len(chosen),
        "papyrus_frac_chosen": [round(fr[i], 4) for i in chosen],
        "papyrus_frac_chosen_mean": float(np.mean([fr[i] for i in chosen])) if chosen else None,
        "mean_intensity_chosen": float(np.mean([central(chunks[i], crop).mean() for i in chosen])) if chosen else None,
    }
    return chosen, info


def _fit_linear(f: np.ndarray, ln_ratio: np.ndarray) -> tuple[float, float, float]:
    """Least-squares ln_ratio = a + b f^2; returns (sigma_um, intercept, rms)."""
    x = f**2
    A = np.stack([np.ones_like(x), x], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, ln_ratio, rcond=None)
    sigma = math.sqrt(-b / (4 * math.pi**2)) if b < 0 else 0.0
    rms = float(np.sqrt(np.mean((A @ np.array([a, b]) - ln_ratio) ** 2)))
    return sigma, float(a), rms


def _fit_joint(f: np.ndarray, ln_nat: np.ndarray, ln_l2: np.ndarray, init: tuple[float, float, float]):
    """Fit ln S_nat = ln(c exp(-4 pi^2 s^2 f^2) S_l2 + n0) for (ln c, s, ln n0)."""
    from scipy.optimize import least_squares

    def model(th):
        lnc, s, lnn0 = th
        return np.logaddexp(lnc - 4 * math.pi**2 * s**2 * f**2 + ln_l2, lnn0)

    res = least_squares(
        lambda th: model(th) - ln_nat,
        x0=np.asarray(init, dtype=np.float64),
        bounds=([-50.0, 0.0, -80.0], [50.0, 200.0, 80.0]),
        x_scale=[1.0, 1.0, 1.0],
        method="trf",
    )
    return res.x, float(np.sqrt(np.mean(res.fun**2))), bool(res.success)


def fit_blur_noise(
    k: np.ndarray, psd_nat: np.ndarray, psd_l2: np.ndarray, v_nat: float, v_l2: float
) -> dict[str, Any]:
    """Fit blur sigma and white-noise floor from mean radial PSDs on the same k grid (cycles/voxel)."""
    f_nat, f_l2 = k / v_nat, k / v_l2
    s_nat = psd_nat * v_nat**3  # physical PSD: intensity^2 um^3
    s_l2 = psd_l2 * v_l2**3
    ln_l2_at = np.interp(f_nat, f_l2, np.log(s_l2), left=np.nan, right=np.nan)
    k_max = min(0.5, float(k[-1]) * v_nat / v_l2)  # L2 spectrum only defined up to its own last shell
    lin = (k >= LIN_BAND[0]) & (k <= LIN_BAND[1]) & np.isfinite(ln_l2_at)
    joint = (k >= JOINT_BAND_LO) & (k <= k_max) & np.isfinite(ln_l2_at)
    if lin.sum() < 4 or joint.sum() < 6:
        raise ValueError("too few PSD shells in the fit band; use a larger crop")
    ln_nat = np.log(s_nat)
    sig_lin, a_lin, rms_lin = _fit_linear(f_nat[lin], ln_nat[lin] - ln_l2_at[lin])
    hfl = (k >= LIN_BAND[1]) & (k <= k_max) & np.isfinite(ln_l2_at)
    sig_hfl, _, rms_hfl = _fit_linear(f_nat[hfl], ln_nat[hfl] - ln_l2_at[hfl]) if hfl.sum() >= 3 else (float('nan'), 0.0, float('nan'))
    hf = joint & (k >= HF_BAND[0])
    lnn0_init = float(np.log(max(np.min(s_nat[hf]) if hf.any() else s_nat[joint].min(), 1e-30))) - 1.0
    th, rms_joint, ok = _fit_joint(f_nat[joint], ln_nat[joint], ln_l2_at[joint], (a_lin, max(sig_lin, 0.5), lnn0_init))
    lnc, sig, lnn0 = (float(t) for t in th)
    c, n0 = math.exp(lnc), math.exp(lnn0)
    # white noise to add on the L2 grid, in L2 uint8 units: (n0 / c) physical PSD -> per-voxel variance
    noise_l2 = math.sqrt(n0 / c / v_l2**3)
    blurred = c * np.exp(-4 * math.pi**2 * sig**2 * f_nat**2) * np.exp(ln_l2_at)
    hf_sel = hf if hf.any() else joint
    nat_hf = float(np.mean(s_nat[hf_sel]))
    blur_hf = float(np.mean(blurred[hf_sel]))
    return {
        "sigma_um": sig,
        "sigma_native_vox": sig / v_nat,
        "sigma_l2_vox": sig / v_l2,
        "power_gain_c": c,
        "amplitude_gain": math.sqrt(c),
        "noise_floor_phys": n0,
        "noise_std_native_uint8": math.sqrt(n0 / v_nat**3),
        "noise_std_l2_uint8": noise_l2,
        "noise_std_l2_normalized": noise_l2 / 255.0,
        "joint_fit_rms_ln": rms_joint,
        "joint_fit_success": ok,
        "joint_band_k_native": [JOINT_BAND_LO, k_max],
        "linear_fit": {
            "band_k_native": list(LIN_BAND),
            "sigma_um": sig_lin,
            "sigma_native_vox": sig_lin / v_nat,
            "sigma_l2_vox": sig_lin / v_l2,
            "intercept_ln": a_lin,
            "rms_ln": rms_lin,
        },
        "hf_band_linear_fit": {
            "band_k_native": [LIN_BAND[1], k_max],
            "sigma_um": sig_hfl,
            "sigma_l2_vox": sig_hfl / v_l2,
            "rms_ln": rms_hfl,
            "note": "a single Gaussian fits both bands only if this matches linear_fit.sigma_um",
        },
        "hf_floor": {
            "band_k_native": [HF_BAND[0], k_max],
            "native_per_voxel_uint8sq": nat_hf / v_nat**3,
            "l2_raw_scaled_per_voxel_uint8sq": float(np.mean(c * np.exp(ln_l2_at[hf_sel]))) / v_nat**3,
            "l2_blurred_scaled_per_voxel_uint8sq": blur_hf / v_nat**3,
            "delta_per_voxel_uint8sq": (nat_hf - blur_hf) / v_nat**3,
            "delta_db_native_over_blurred_l2": 10 * math.log10(nat_hf / blur_hf) if blur_hf > 0 else None,
        },
    }


def calibrate_psd(
    native_crops: Sequence[np.ndarray],
    l2_chunks: Sequence[np.ndarray],
    *,
    v_nat: float,
    v_l2: float,
    crop: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Pure calibration on in-memory arrays (native crops are ``crop``^3; L2 chunks may be larger).

    L2 chunks are blurred whole before taking their central crop in the closed-loop check, so the
    Gaussian filter never sees an artificial boundary.
    """
    from scipy.ndimage import gaussian_filter

    w = hann3(crop)
    k, _ = radial_psd(np.zeros((crop,) * 3), w)
    p_nat = np.stack([radial_psd(central(c, crop), w)[1] for c in native_crops])
    p_l2 = np.stack([radial_psd(central(c, crop), w)[1] for c in l2_chunks])
    fit = fit_blur_noise(k, p_nat.mean(0), p_l2.mean(0), v_nat, v_l2)

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(p_nat), len(p_nat))
        j = rng.integers(0, len(p_l2), len(p_l2))
        try:
            b = fit_blur_noise(k, p_nat[i].mean(0), p_l2[j].mean(0), v_nat, v_l2)
            boots.append((b["sigma_um"], b["noise_std_l2_uint8"], b["linear_fit"]["sigma_um"]))
        except ValueError:
            continue
    boots_a = np.array(boots) if boots else np.zeros((0, 3))

    def ci(col: int) -> list[float] | None:
        if len(boots_a) < 10:
            return None
        lo, med, hi = np.percentile(boots_a[:, col], [2.5, 50, 97.5])
        return [float(lo), float(med), float(hi)]

    # closed loop: degrade the L2 chunks with the fitted blur + noise and compare spectra again
    sig_vox = fit["sigma_l2_vox"]
    s_noise = fit["noise_std_l2_uint8"]
    rng2 = np.random.default_rng(seed + 1)
    p_syn = []
    for c in l2_chunks:
        blurred = gaussian_filter(c.astype(np.float64), sigma=sig_vox, mode="reflect") if sig_vox > 0 else c.astype(np.float64)
        cc = central(blurred, crop) + rng2.normal(0.0, s_noise, size=(crop,) * 3)
        p_syn.append(radial_psd(cc, w)[1])
    p_syn_m = np.stack(p_syn).mean(0)

    f_nat, f_l2 = k / v_nat, k / v_l2
    band = (k >= JOINT_BAND_LO) & (k <= min(0.5, float(k[-1]) * v_nat / v_l2))
    ln_nat = np.log(p_nat.mean(0) * v_nat**3)

    def resid(p_l2_like: np.ndarray) -> dict[str, float]:
        ln_x = np.interp(f_nat, f_l2, np.log(p_l2_like * v_l2**3), left=np.nan, right=np.nan)
        d = (ln_nat - ln_x)[band & np.isfinite(ln_x)]
        d = d - d.mean()  # best global gain
        hf = (k >= HF_BAND[0])[band & np.isfinite(ln_x)]
        return {"rms_ln": float(np.sqrt(np.mean(d**2))), "hf_mean_ln_offset": float(d[hf].mean()) if hf.any() else 0.0}

    before, after = resid(p_l2.mean(0)), resid(p_syn_m)
    return {
        "fit": fit,
        "bootstrap": {
            "n": int(len(boots_a)),
            "sigma_um_ci95_median": ci(0),
            "noise_std_l2_uint8_ci95_median": ci(1),
            "linear_sigma_um_ci95_median": ci(2),
        },
        "closed_loop": {
            "residual_before": before,
            "residual_after_blur_noise": after,
            "rms_reduction_factor": before["rms_ln"] / after["rms_ln"] if after["rms_ln"] > 0 else None,
        },
        "spectra": {
            "k_cycles_per_voxel": [round(float(x), 6) for x in k],
            "native_mean_psd_uint8sq": [float(x) for x in p_nat.mean(0)],
            "l2_mean_psd_uint8sq": [float(x) for x in p_l2.mean(0)],
            "l2_blur_noise_mean_psd_uint8sq": [float(x) for x in p_syn_m],
        },
        "n_native_crops": len(native_crops),
        "n_l2_crops": len(l2_chunks),
    }


def _chunk_candidates(points: np.ndarray, shape: Sequence[int], n: int, seed: int) -> list[tuple[int, int, int]]:
    """Up to ``n`` distinct, fully in-bounds 128^3 chunks holding ``points``: one seeded pick per z stratum."""
    shape_a = np.asarray(shape)
    cidx = np.floor(points / CHUNK).astype(np.int64)
    full = ((cidx + 1) * CHUNK <= shape_a).all(axis=1) & (cidx >= 0).all(axis=1)
    uniq = np.unique(cidx[full], axis=0)  # lexicographic, i.e. sorted by z first
    if len(uniq) <= n:
        return [tuple(int(v) for v in r) for r in uniq]
    rng = np.random.default_rng(seed)
    return [tuple(int(v) for v in s[rng.integers(len(s))]) for s in np.array_split(uniq, n)]


def _read_chunks(reader, coords: Sequence[tuple[int, int, int]]) -> list[np.ndarray]:
    sels = [tuple(slice(c * CHUNK, (c + 1) * CHUNK) for c in cc) for cc in coords]
    return list(reader.read_many(sels)) if sels else []


def _native_centers(path: str | None, l2_info: VolumeInfo, l2_pts_l0: np.ndarray, seed: int):
    """Native-scan papyrus centres: lift9 PHerc0139 9 um scribble points in the same physical z band."""
    if path and Path(path).exists():
        import pyarrow.parquet as pq

        # stream + seeded Bernoulli subsample (~200k of ~50M points) so the centres never cost GBs of RAM
        pf = pq.ParquetFile(path)
        rng = np.random.default_rng(seed)
        target, rate, parts = 200_000, None, []
        for batch in pf.iter_batches(batch_size=65_536, columns=["points_zyx"]):
            flat = batch.column(0).flatten().flatten().to_numpy(zero_copy_only=False).reshape(-1, 3)
            if rate is None:
                est_total = len(flat) / max(batch.num_rows, 1) * pf.metadata.num_rows
                rate = min(1.0, target / max(est_total, 1.0))
            parts.append(flat[rng.random(len(flat)) < rate].astype(np.float64))
        pts = np.concatenate(parts, axis=0) if parts else np.zeros((0, 3))
        v_nat = voxel_um_from_url(PSD_NATIVE_VOLUME)
        z_mm = l2_pts_l0[:, 0] * l2_info.voxel_um_l0 * 1e-3
        lo, hi = float(z_mm.min()) - 5.0, float(z_mm.max()) + 5.0
        band = (pts[:, 0] * v_nat * 1e-3 >= lo) & (pts[:, 0] * v_nat * 1e-3 <= hi)
        src = f"{path} (z band {lo:.1f}-{hi:.1f} mm)"
        if band.sum() >= 1000:
            return pts[band], src
        return pts, f"{path} (all z; band too sparse)"
    raise FileNotFoundError(
        f"native centres parquet {path!r} not found; pass --native-centers with PHerc0139 9.362 um surface points"
    )


def run_psd(
    args: argparse.Namespace,
    l2_info: VolumeInfo,
    l2_seed_pts_l0: np.ndarray,
    volume_urls: dict[str, str],
) -> dict[str, Any]:
    t0 = time.time()
    v_nat = voxel_um_from_url(PSD_NATIVE_VOLUME)
    clean = json.loads(Path(guard.DATA_PATH).read_text(encoding="utf-8"))["clean_training_scrolls"][PSD_SCROLL]
    if clean["volume"] not in PSD_NATIVE_VOLUME:
        raise GuardError(f"native PSD volume does not match guard manifest volume {clean['volume']}")
    g_nat = open_pyramid(PSD_NATIVE_VOLUME, args.cache_dir)
    nat0 = g_nat.level(0)
    g_l2 = open_pyramid(l2_info.url, args.cache_dir)
    l2 = g_l2.level(L2_LEVEL)

    l2_pts = l0_to_l2(l2_seed_pts_l0)
    l2_coords = _chunk_candidates(l2_pts, l2.shape, args.psd_candidates, args.seed)
    nat_pts, nat_src = _native_centers(args.native_centers, l2_info, l2_seed_pts_l0, args.seed)
    nat_coords = _chunk_candidates(nat_pts, nat0.shape, args.psd_candidates, args.seed)
    for cc in nat_coords:
        check_z_range(PSD_SCROLL, cc[0] * CHUNK, (cc[0] + 1) * CHUNK - 1, v_nat, purpose="train")
    for cc in l2_coords:
        check_z_range(PSD_SCROLL, cc[0] * CHUNK, (cc[0] + 1) * CHUNK - 1, l2_info.voxel_um_l2, purpose="train")

    log(f"PSD: reading {len(nat_coords)} native + {len(l2_coords)} L2 candidate chunks (128^3 uint8)")
    nat_chunks = _read_chunks(nat0, nat_coords)
    l2_chunks = _read_chunks(l2, l2_coords)
    t_read = time.time() - t0
    target = papyrus_match_target(
        [f for _, f in gate_crops(nat_chunks, args.psd_crop_size, args.min_papyrus)[0]],
        [f for _, f in gate_crops(l2_chunks, args.psd_crop_size, args.min_papyrus)[0]],
    )
    nat_sel, nat_info = select_crops(nat_chunks, args.psd_crop_size, args.psd_crops, args.min_papyrus, target)
    l2_sel, l2_info_sel = select_crops(l2_chunks, args.psd_crop_size, args.psd_crops, args.min_papyrus, target)
    need = 4 if args.smoke else max(8, args.psd_crops // 2)
    if len(nat_sel) < need or len(l2_sel) < need:
        raise RuntimeError(f"too few papyrus-filled crops (native {len(nat_sel)}, L2 {len(l2_sel)}; need {need})")
    log(f"PSD: {len(nat_sel)} native + {len(l2_sel)} L2 crops selected; fitting")
    cal = calibrate_psd(
        [central(nat_chunks[i], args.psd_crop_size) for i in nat_sel],
        [l2_chunks[i] for i in l2_sel],
        v_nat=v_nat,
        v_l2=l2_info.voxel_um_l2,
        crop=args.psd_crop_size,
        n_boot=args.psd_bootstrap,
        seed=args.seed,
    )
    fit = cal["fit"]
    sig_um = fit["sigma_um"]
    # Other scrolls: a 4^3 box at their own L2 pitch has variance b^2/12; keep the same total PSF variance.
    box_var_ref = l2_info.voxel_um_l2**2 / 12.0
    recipe = {
        "apply_to": "raw OME-Zarr level-2 crops of the 2.4 um scans, before rotation/zoom resampling and before /255",
        "order": ["gaussian_blur", "additive_gaussian_noise"],
        "blur_sigma_um": sig_um,
        "blur_sigma_l2_vox": fit["sigma_l2_vox"],
        "blur_sigma_draw_range_l2_vox": [0.7 * fit["sigma_l2_vox"], 1.3 * fit["sigma_l2_vox"]],
        "noise_std_uint8": fit["noise_std_l2_uint8"],
        "noise_std_normalized": fit["noise_std_l2_normalized"],
        "noise_std_draw_range_normalized": [0.7 * fit["noise_std_l2_normalized"], 1.3 * fit["noise_std_l2_normalized"]],
        "per_l2_pitch_um_sigma_um": {},
        "notes": [
            "sigma measured on PHerc0139 (2.399 um L2 = 9.596 um vs native 9.362 um, 113 keV, 1.2 m)",
            "other L2 pitches keep total PSF variance: sigma^2 = sigma_ref^2 + (b_ref^2 - b^2)/12 [inferred]",
            "energy/propagation differences (78 keV/0.2 m vs 113 keV/1.2 m) are folded into this effective "
            "Gaussian; keep gamma/contrast jitter, the first-layer instance norm absorbs global gain",
        ],
    }
    if fit["noise_std_l2_normalized"] < 0.002:
        recipe["notes"].append(
            "fitted extra noise is ~0: after the fitted blur the native high-frequency floor is at or below the "
            "L2 floor, so no added noise is needed beyond the existing 0-0.01 noise jitter"
        )
    if math.isfinite(fit["hf_band_linear_fit"]["sigma_um"]) and abs(
        fit["hf_band_linear_fit"]["sigma_um"] - fit["linear_fit"]["sigma_um"]
    ) > 0.3 * max(fit["sigma_um"], 1e-6):
        recipe["notes"].append(
            "the native/L2 transfer is not Gaussian (mid-band vs high-band sigma differ, see fit.linear_fit and "
            "fit.hf_band_linear_fit); the joint sigma is the best single-Gaussian compromise, which is why the "
            "0.7-1.3x draw range matters"
        )
    pitches = {}
    for s, url in volume_urls.items():
        v = voxel_um_from_url(url) * L2_FACTOR
        var = sig_um**2 + box_var_ref - v**2 / 12.0
        pitches[s] = {"l2_pitch_um": v, "sigma_um": math.sqrt(max(var, 0.0)), "sigma_l2_vox": math.sqrt(max(var, 0.0)) / v}
    recipe["per_l2_pitch_um_sigma_um"] = pitches
    return {
        "schema": "tier1_replay/psd_calibration/v1",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "guard_sha": guard_sha(),
        "scroll": PSD_SCROLL,
        "native": {"volume": PSD_NATIVE_VOLUME, "level": 0, "voxel_um": v_nat, "centres": nat_src, "selection": nat_info},
        "l2": {"volume": l2_info.url, "level": L2_LEVEL, "voxel_um": l2_info.voxel_um_l2, "centres": "upstream seed scribbles", "selection": l2_info_sel},
        "method": {
            "crop": args.psd_crop_size,
            "window": "3D periodic Hann; mean removed; |FFT|^2 / sum(w^2); radial shells of width 1/crop",
            "model": "S_nat(f) = c * exp(-4 pi^2 sigma^2 f^2) * S_L2(f) + n0, f in cycles/um, log-domain least squares",
            "linear_model": "ln[S_nat/S_L2] = -4 pi^2 sigma^2 f^2 + const over k in [0.05, 0.25] cycles/native voxel",
            "device": "cpu (numpy/scipy)",
        },
        **cal,
        "augmentation": recipe,
        "timing_s": {"read": round(t_read, 1), "total": round(time.time() - t0, 1)},
    }


# --------------------------------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------------------------------


def _atomic_write_json(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_labels(path: Path, results: Sequence[ScrollResult], metadata: dict[str, str]) -> dict[str, Any]:
    import pyarrow.parquet as pq

    schema = _labels_schema({k: v.encode() if isinstance(v, str) else v for k, v in metadata.items()})
    tmp = path.with_suffix(path.suffix + ".tmp")
    with pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=9) as w:
        for r in results:
            w.write_table(r.table.cast(schema), row_group_size=max(1, r.table.num_rows))
    os.replace(tmp, path)
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha256_file(path)}


def verify_outputs(train_path: Path, val_path: Path | None) -> dict[str, Any]:
    """Re-read outputs and assert the split invariants (belt and braces)."""
    import pyarrow.parquet as pq

    out = {}
    for name, p, allowed in (("train", train_path, set(TRAIN_SCROLLS)), ("val", val_path, set(VAL_SCROLLS))):
        if p is None:
            continue
        t = pq.read_table(p, columns=["scroll", "split", "label"])
        scrolls = set(t["scroll"].to_pylist())
        splits = set(t["split"].to_pylist())
        labels = set(t["label"].to_pylist())
        if any(canonical_scroll_id(s) in guard.EVAL_ONLY_SCROLLS for s in scrolls):
            raise GuardError(f"{p}: eval-only scroll leaked")
        if not scrolls <= allowed or splits != {name}:
            raise GuardError(f"{p}: scrolls {scrolls} / splits {splits} violate the {name} split")
        if not labels <= set(CATEGORIES):
            raise GuardError(f"{p}: unexpected labels {labels}")
        md = pq.read_schema(p).metadata or {}
        verify_guard_sha(md.get(b"guard_sha", b"").decode() or None)
        out[name] = {"scrolls": sorted(scrolls), "rows": t.num_rows, "labels": sorted(labels)}
    return out


def build(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    upstream_dir = Path(args.upstream_dir or out_dir / "upstream_stos")

    tree = None if args.offline else probe_upstream_tree()
    files = fetch_upstream(upstream_dir, offline=args.offline, allow_update=args.allow_upstream_update)
    up_manifest = json.loads(Path(files["manifest.json"]["path"]).read_text(encoding="utf-8"))
    vol_urls = {canonical_scroll_id(e["scroll"]): e["volume"] for e in up_manifest}
    weights = {canonical_scroll_id(e["scroll"]): float(e.get("weight", 1.0)) for e in up_manifest}
    for s in (*TRAIN_SCROLLS, *VAL_SCROLLS):
        if s not in vol_urls:
            raise GuardError(f"upstream manifest has no volume for {s}")

    volumes: dict[str, VolumeInfo] = {}

    def volume_for(cid: str) -> VolumeInfo:
        if cid not in volumes:
            volumes[cid] = inspect_volume(cid, vol_urls[cid], args.cache_dir, verify_center_l0=None)
        return volumes[cid]

    log("streaming upstream labels -> level 2")
    t0 = time.time()
    acc, dropped, n_rows_total = stream_convert_upstream(
        Path(files["stos_ink_labels.parquet"]["path"]),
        volume_for,
        max_rows_per_scroll=args.max_rows_per_scroll,
        batch_rows=args.batch_rows,
        batch_points=args.batch_points,
    )
    log(f"  {n_rows_total:,} upstream rows streamed in {time.time() - t0:.1f}s")
    excluded: dict[str, Any] = {}
    for s in sorted(set(guard.EVAL_ONLY_SCROLLS) | set(dropped)):
        rows = dropped.get(s, 0)
        excluded[s] = {
            "rows": rows,
            "reason": "eval-only (guard.EVAL_ONLY_SCROLLS)" + ("" if rows else "; absent upstream, would be dropped"),
        }
        if rows:
            log(f"DROP {s}: eval-only, {rows} rows")

    results: list[ScrollResult] = []
    psd_seed_pts = None
    for cid in sorted(acc):
        a = acc[cid]
        vol = volume_for(cid)
        seed_l2 = np.concatenate(a.seed_pts_l2, axis=0) if a.seed_pts_l2 else np.zeros((0, 3), np.float32)
        t0 = time.time()
        res = finalize_scroll(
            cid,
            a.split,
            a.meta,
            np.concatenate(a.counts_l0),
            np.concatenate(a.pts, axis=0),
            np.concatenate(a.cnts),
            vol,
        )
        if not args.no_verify_convention:
            if not len(seed_l2):
                raise GuardError(f"{cid}: no seed points to anchor the level-2 convention check")
            g = open_pyramid(vol.url, args.cache_dir)
            vol.convention = check_l2_convention(g, l2_to_l0(np.median(seed_l2, axis=0)))
            if vol.convention["status"] != "pass":
                raise GuardError(f"{vol.url}: level-2 voxel convention check failed: {vol.convention}")
        results.append(res)
        st, conv = res.stats, vol.convention or {}
        log(
            f"{cid} [{a.split}] L0 {vol.shape_l0} -> L2 {vol.shape_l2} @ {vol.voxel_um_l2:.3f} um | rows "
            f"{st['rows_in']}->{st['rows_out']} | points L0 {st['points_l0']:,} -> L2 {st['points_l2_out']:,} | "
            f"contested voxels {st['contested_voxels']:,} | guard {st['guard']['status']} | convention "
            f"{conv.get('status', 'skipped')} (shift {conv.get('best_shift_l0')}) [{time.time() - t0:.1f}s]"
        )
        if cid == PSD_SCROLL:
            psd_seed_pts = l2_to_l0(seed_l2)

    md = {
        "schema": SCHEMA,
        "guard_sha": guard_sha(),
        "coordinate_frame": "OME-Zarr level-2 voxels zyx; p_L2 = (p_L0 - 1.5) / 4",
        "upstream_sha256": files["stos_ink_labels.parquet"]["sha256"],
        "tube_radius": "0",
    }
    smoke_tag = "_smoke" if args.smoke else ""
    train_res = [r for r in results if r.split == "train"]
    val_res = [r for r in results if r.split == "val"]
    if not train_res:
        raise GuardError("no training scrolls survived")
    train_file = write_labels(out_dir / f"labels_L2_train{smoke_tag}.parquet", train_res, {**md, "split": "train"})
    val_file = write_labels(out_dir / f"labels_L2_val{smoke_tag}.parquet", val_res, {**md, "split": "val"}) if val_res else None
    verified = verify_outputs(Path(train_file["path"]), Path(val_file["path"]) if val_file else None)
    log(f"wrote + re-verified labels: train {train_file['size'] / 1e6:.1f} MB, val {(val_file or {}).get('size', 0) / 1e6:.1f} MB")

    psd_doc = None
    psd_path = out_dir / f"psd_calibration{smoke_tag}.json"
    if not args.skip_psd:
        if psd_seed_pts is None or PSD_SCROLL not in volumes:
            raise RuntimeError("PSD calibration needs PHerc0139 labels")
        psd_doc = run_psd(
            args, volumes[PSD_SCROLL], psd_seed_pts, {s: vol_urls[s] for s in (*TRAIN_SCROLLS, *VAL_SCROLLS)}
        )
        _atomic_write_json(psd_path, psd_doc)
        log("PSD calibration written")

    train_w = sum(weights[r.scroll] for r in train_res)

    def entry(r: ScrollResult, labels_path: str) -> dict[str, Any]:
        v = volumes[r.scroll]
        e = {
            "name": f"{r.scroll}_L2",
            "scroll": r.scroll,
            "volume": v.url,
            "labels": labels_path,
            "resolution": L2_LEVEL,
            "weight": weights[r.scroll] / train_w if r.split == "train" else weights[r.scroll],
            "cache_dir": f"{args.cache_dir}/{r.scroll}_L2" if args.cache_dir else None,
            "cache_max_gb": 20,
            "split": r.split,
            "upstream_weight": weights[r.scroll],
            "voxel_um_l0": v.voxel_um_l0,
            "voxel_um_l2": v.voxel_um_l2,
            "shape_l0_zyx": list(v.shape_l0),
            "shape_l2_zyx": list(v.shape_l2),
            "placement_l2": v.placement_l2,
            "convention_check": v.convention,
            "tube_radius": 0.0,
            "stats": r.stats,
        }
        if psd_doc is not None:
            e["augmentation"] = {
                "blur_sigma_l2_vox": psd_doc["augmentation"]["per_l2_pitch_um_sigma_um"][r.scroll]["sigma_l2_vox"],
                "noise_std_normalized": psd_doc["augmentation"]["noise_std_normalized"],
            }
        return e

    manifest = {
        "schema": SCHEMA,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "builder": "scripts/build_tier1_replay.py",
        "builder_sha256": sha256_file(Path(__file__)),
        "guard_sha": guard_sha(),
        "track": "A (public scrolls only)",
        "smoke": bool(args.smoke),
        "coordinate_frame": {
            "level": L2_LEVEL,
            "formula": "p_L2 = (p_L0 - 1.5) / 4",
            "basis": "Open Data pyramids are two-stage 2x2x2 round-half-even means; L2 voxel j = mean of L0 4j..4j+3",
            "verified_bit_exact": {s: (v.convention or {}).get("status", "skipped") for s, v in volumes.items()},
        },
        "upstream": {
            "bucket": UPSTREAM_BUCKET_URI,
            "resolve_url": UPSTREAM_RESOLVE,
            "tree_api": UPSTREAM_TREE_API,
            "auth_required": False,
            "tree": tree,
            "files": files,
            "rows_total": n_rows_total,
        },
        "excluded_scrolls": excluded,
        "labels_train": train_file,
        "labels_val": val_file,
        "output_verification": verified,
        "psd_calibration": str(psd_path) if psd_doc is not None else None,
        "scrolls": [entry(r, train_file["path"]) for r in train_res],
        "val_scrolls": [entry(r, val_file["path"]) for r in val_res] if val_file else [],
        "load_hint": "vesuvius.ink_detection.stos.data.load_manifest(manifest) reads 'scrolls' (train only); "
        "load_labels(path, scroll, tube_radius=0.0)",
        "timing_s": round(time.time() - t_start, 1),
    }
    man_path = out_dir / f"manifest{smoke_tag}.json"
    _atomic_write_json(man_path, manifest)
    manifest["_path"] = str(man_path)
    return manifest


def print_summary(man: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print(f"Tier-1 synthetic 9 um replay  ({'SMOKE' if man['smoke'] else 'FULL'})  guard_sha {man['guard_sha']}")
    print(f"manifest: {man['_path']}")
    print(f"upstream: {man['upstream']['resolve_url']}/stos_ink_labels.parquet "
          f"({man['upstream']['files']['stos_ink_labels.parquet']['size']:,} B, sha256 ok, no auth)")
    print(f"excluded: {', '.join(f'{k} ({v['rows']} rows)' for k, v in man['excluded_scrolls'].items())}")
    print(f"{'scroll':<12}{'split':<6}{'L2 um':>7}{'rows':>8}{'pts L0':>14}{'pts L2':>12}{'contested':>11}  conv")
    for e in man["scrolls"] + man["val_scrolls"]:
        st = e["stats"]
        print(
            f"{e['scroll']:<12}{e['split']:<6}{e['voxel_um_l2']:>7.3f}{st['rows_out']:>8}{st['points_l0']:>14,}"
            f"{st['points_l2_out']:>12,}{st['contested_voxels']:>11,}  {(e['convention_check'] or {}).get('status', 'skip')}"
        )
    for k in ("labels_train", "labels_val"):
        if man[k]:
            print(f"{k}: {man[k]['path']}  {man[k]['size'] / 1e6:.1f} MB")
    if man["psd_calibration"]:
        psd = json.loads(Path(man["psd_calibration"]).read_text())
        f, b, cl = psd["fit"], psd["bootstrap"], psd["closed_loop"]
        print(f"psd_calibration: {man['psd_calibration']}  ({psd['n_native_crops']} native / {psd['n_l2_crops']} L2 crops)")
        ci = b["sigma_um_ci95_median"]
        print(
            f"  blur sigma = {f['sigma_um']:.2f} um = {f['sigma_l2_vox']:.3f} L2 vox = {f['sigma_native_vox']:.3f} native vox"
            + (f"   95% CI [{ci[0]:.2f}, {ci[2]:.2f}] um" if ci else "")
        )
        lf = f["linear_fit"]
        print(f"  audit linear fit (k 0.05-0.25): sigma = {lf['sigma_um']:.2f} um = {lf['sigma_l2_vox']:.3f} L2 vox (rms {lf['rms_ln']:.3f})")
        hb = f["hf_band_linear_fit"]
        print(f"  high-band linear fit (k {hb['band_k_native'][0]:.2f}-{hb['band_k_native'][1]:.2f}): sigma = {hb['sigma_um']:.2f} um = {hb['sigma_l2_vox']:.3f} L2 vox (rms {hb['rms_ln']:.3f})")
        nci = b["noise_std_l2_uint8_ci95_median"]
        print(
            f"  noise to add = {f['noise_std_l2_uint8']:.2f} uint8 = {f['noise_std_l2_normalized']:.4f} normalized"
            + (f"   95% CI [{nci[0]:.2f}, {nci[2]:.2f}] uint8" if nci else "")
        )
        hf = f["hf_floor"]
        print(
            f"  HF floor (k {hf['band_k_native'][0]:.2f}-{hf['band_k_native'][1]:.2f}): native {hf['native_per_voxel_uint8sq']:.3f}, "
            f"L2 blurred {hf['l2_blurred_scaled_per_voxel_uint8sq']:.3f}, delta {hf['delta_per_voxel_uint8sq']:.3f} uint8^2/vox "
            f"({hf['delta_db_native_over_blurred_l2']:+.1f} dB)"
        )
        print(f"  amplitude gain native/L2 = {f['amplitude_gain']:.3f}; joint fit rms {f['joint_fit_rms_ln']:.3f} ln")
        print(
            f"  closed loop rms ln residual: {cl['residual_before']['rms_ln']:.3f} -> {cl['residual_after_blur_noise']['rms_ln']:.3f}"
            f"  (HF offset {cl['residual_before']['hf_mean_ln_offset']:+.3f} -> {cl['residual_after_blur_noise']['hf_mean_ln_offset']:+.3f})"
        )
    print(f"total {man['timing_s']}s")
    print("=" * 78)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--upstream-dir", default=None, help="default: <out-dir>/upstream_stos")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE, help="vc_reader disk cache for Zarr chunks")
    ap.add_argument("--offline", action="store_true", help="use already-downloaded upstream files only")
    ap.add_argument("--allow-upstream-update", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="few rows per scroll, few PSD crops, *_smoke outputs")
    ap.add_argument("--max-rows-per-scroll", type=int, default=None)
    ap.add_argument("--batch-points", type=int, default=4_000_000, help="max level-0 points per dedup call (bounds RAM)")
    ap.add_argument("--batch-rows", type=int, default=128, help="upstream parquet rows per streamed record batch")
    ap.add_argument("--no-verify-convention", action="store_true")
    ap.add_argument("--skip-psd", action="store_true")
    ap.add_argument("--native-centers", default=DEFAULT_NATIVE_CENTERS)
    ap.add_argument("--psd-crops", type=int, default=16)
    ap.add_argument("--psd-candidates", type=int, default=64)
    ap.add_argument("--psd-crop-size", type=int, default=64)
    ap.add_argument("--psd-bootstrap", type=int, default=200)
    ap.add_argument("--min-papyrus", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.smoke:
        args.max_rows_per_scroll = args.max_rows_per_scroll or 150
        args.psd_crops = min(args.psd_crops, 6)
        args.psd_candidates = min(args.psd_candidates, 24)
        args.psd_bootstrap = min(args.psd_bootstrap, 50)
    if not (16 <= args.psd_crop_size <= CHUNK):
        ap.error("--psd-crop-size must be in [16, 128]")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import pyarrow as pa

    # Arrow's default mimalloc pool retains freed batch buffers (3.4 GB peak vs 2.7 GB with the system
    # allocator on the full 189M-point stream); keep the footprint low next to a parallel MPS training run.
    pa.set_memory_pool(pa.system_memory_pool())
    man = build(args)
    print_summary(man)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
