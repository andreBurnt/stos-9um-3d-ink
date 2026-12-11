"""Lift9 v1: 2D ink canvas labels -> 3D normal-ray multiple-instance bags + stos Parquet.

Matches the exact ScrollPrize/villa PR #2877 / inkbench canvasmap.py pixel-center geometry:
  - Canvas <-> tifxyz grid mapping (centered on grid, avoiding the ~7.5 px naive-scaling error).
  - Bilinear xyz interpolation with strict -1 hole rejection (zero rows within 1 cell of any hole).
  - Central-difference unit normals oriented outward against the scroll umbilicus (n . r_hat >= 0),
    recording raw recto_sign in {-1, +1}.
  - Hard fail-closed reserved-z guard (guard.py) checked on full training crop + bag extent.
  - Deterministic row ordering & Parquet output with stamped guard_sha and lineage.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from linc_vesuvius.guard import (
    DEFAULT_MARGIN_VOXELS,
    canonical_scroll_id,
    check_z_range,
    guard_sha,
)
from linc_vesuvius.umbilicus import UmbilicusCurve

# Allowed source kinds in priority order (highest overrides lowest on voxel deduplication)
SOURCE_PRIORITY = {
    "human_ink9": 4,
    "rv2_dense_9um": 3,
    "rv4_hard": 2,
    "m7_neighbor_neg": 1,
    "rv4_soft": 0,
    "gap_neg": 0,
}


def canvas_to_grid_centered(
    cy: np.ndarray,
    cx: np.ndarray,
    canvas_hw: tuple[int, int],
    grid_hw: tuple[int, int],
    scale_yx: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Invert inkbench canvasmap.py centered-canvas render formula exactly.

    Forward formula (from PR #2877 surface_benchmark.py:195-196):
        c9y = (g9y - H9 / 2) / scale_y + round(H9 / scale_y) / 2 - 0.5
        c9x = (g9x - W9 / 2) / scale_x + round(W9 / scale_x) / 2 - 0.5
    Exact inverse:
        g9y = (c9y + 0.5 - Hc / 2) * scale_y + H9 / 2
        g9x = (c9x + 0.5 - Wc / 2) * scale_x + W9 / 2
    """
    Hc, Wc = canvas_hw
    Hg, Wg = grid_hw
    sy, sx = float(scale_yx[0]), float(scale_yx[1])
    gy = (np.asarray(cy, dtype=np.float64) + 0.5 - Hc / 2.0) * sy + Hg / 2.0
    gx = (np.asarray(cx, dtype=np.float64) + 0.5 - Wc / 2.0) * sx + Wg / 2.0
    return gy, gx


def cross_mesh_grid_map(
    iy: np.ndarray,
    ix: np.ndarray,
    src_grid_hw: tuple[int, int],
    tgt_grid_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Half-cell grid resample between two meshes sharing a source (PR #2877 surface_benchmark.py:194)."""
    Hs, Ws = src_grid_hw
    Ht, Wt = tgt_grid_hw
    gy = (np.asarray(iy, dtype=np.float64) + 0.5) * (Ht / float(Hs)) - 0.5
    gx = (np.asarray(ix, dtype=np.float64) + 0.5) * (Wt / float(Ws)) - 0.5
    return gy, gx


def reproject_volume_coords(
    p_src_zyx: np.ndarray,
    src_voxel_um: float,
    tgt_voxel_um: float,
    affine_4x4: np.ndarray | None = None,
) -> np.ndarray:
    """Map voxel-center coordinates from source volume spacing to target volume spacing."""
    pts = np.asarray(p_src_zyx, dtype=np.float64)
    if affine_4x4 is not None:
        A = np.asarray(affine_4x4, dtype=np.float64)
        hom = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
        return (hom @ A.T)[:, :3]
    ratio = float(src_voxel_um) / float(tgt_voxel_um)
    return (pts + 0.5) * ratio - 0.5


def compute_grid_normals_xyz(xyz_hw3: np.ndarray) -> np.ndarray:
    """Compute unit normals on a (H, W, 3) xyz mesh grid using central differences.

    Any cell adjacent to a NaN or non-finite value, or with |n| < 1e-6, gets NaN.
    """
    xyz = np.asarray(xyz_hw3, dtype=np.float64)
    H, W, _ = xyz.shape
    du = np.full_like(xyz, np.nan)
    dv = np.full_like(xyz, np.nan)
    # Central differences strictly inside [1, H-2] x [1, W-2] so holes propagate cleanly to neighbors
    if H >= 3:
        dv[1:-1, :, :] = 0.5 * (xyz[2:, :, :] - xyz[:-2, :, :])
    if W >= 3:
        du[:, 1:-1, :] = 0.5 * (xyz[:, 2:, :] - xyz[:, :-2, :])

    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    valid = np.isfinite(xyz).all(axis=-1) & np.isfinite(n).all(axis=-1) & (norm[..., 0] >= 1e-6)
    out = np.full_like(xyz, np.nan)
    out[valid] = n[valid] / norm[valid]
    return out


def bilinear_sample_grid(grid_hwc: np.ndarray, gy: np.ndarray, gx: np.ndarray) -> np.ndarray:
    """Bilinearly sample (H, W, C) grid at fractional (gy, gx); NaN if OOB or any corner is NaN."""
    H, W = grid_hwc.shape[:2]
    y0 = np.floor(gy).astype(np.int64)
    x0 = np.floor(gx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0c = np.clip(y0, 0, max(H - 2, 0))
    x0c = np.clip(x0, 0, max(W - 2, 0))
    wy = (gy - y0c)[..., None]
    wx = (gx - x0c)[..., None]

    c00 = grid_hwc[y0c, x0c]
    c10 = grid_hwc[y0c + 1, x0c]
    c01 = grid_hwc[y0c, x0c + 1]
    c11 = grid_hwc[y0c + 1, x0c + 1]
    corners_ok = (
        inside
        & np.isfinite(c00).all(axis=-1)
        & np.isfinite(c10).all(axis=-1)
        & np.isfinite(c01).all(axis=-1)
        & np.isfinite(c11).all(axis=-1)
    )
    out = (
        c00 * (1.0 - wy) * (1.0 - wx)
        + c10 * wy * (1.0 - wx)
        + c01 * (1.0 - wy) * wx
        + c11 * wy * wx
    )
    out[~corners_ok] = np.nan
    return out


@dataclass(frozen=True)
class LiftConfig:
    scroll: str
    segment: str
    voxel_um: float
    volume_shape_zyx: tuple[int, int, int]
    split: Literal["train", "val", "eval0841"] = "train"
    source_kind: str = "rv2_dense_9um"
    pos_stride: int = 1
    neg_stride: int = 3
    band_lo: int = -4
    band_hi: int = 4
    volume_margin: int = 2
    crop_half_extent: int = DEFAULT_MARGIN_VOXELS
    label_sha: str = ""
    villa_sha: str = "7b71d13"


@dataclass
class LiftStats:
    candidates_total: int = 0
    kept_total: int = 0
    kept_pos: int = 0
    kept_neg: int = 0
    dropped_hole_or_nan: int = 0
    dropped_oob_bag: int = 0
    dropped_reserved: int = 0
    dropped_dedup: int = 0


def lift_segment_arrays(
    xyz_hw3: np.ndarray,
    valid_hw: np.ndarray,
    scale_yx: tuple[float, float],
    ink_mask_hw: np.ndarray,
    sup_mask_hw: np.ndarray,
    umbilicus: UmbilicusCurve,
    cfg: LiftConfig,
    *,
    soft_label_hw: np.ndarray | None = None,
) -> tuple[pa.Table, LiftStats]:
    """Lift a 2D ink/supervision canvas into a verified Lift9 v1 Arrow Table.

    `xyz_hw3` is in target-volume (x, y, z) coordinates matching `vc_reader.tifxyz` (which stores xyz),
    and is converted internally to `zyx` for all 3D volume/PyTorch operations.
    """
    stats = LiftStats()
    cid = canonical_scroll_id(cfg.scroll)

    # Mark -1 or invalid mesh cells strictly as NaN before normals & bilinear interpolation
    xyz_clean = np.asarray(xyz_hw3, dtype=np.float64).copy()
    valid_bool = np.asarray(valid_hw, dtype=bool) & np.isfinite(xyz_clean).all(axis=-1)
    # Reject tifxyz sentinel holes (-1, -1, -1) or negative coords
    valid_bool &= (xyz_clean[..., 0] >= 0.0) & (xyz_clean[..., 1] >= 0.0) & (xyz_clean[..., 2] >= 0.0)
    xyz_clean[~valid_bool] = np.nan

    # Compute normals on the xyz grid (central differences; holes poison immediate neighbors)
    normals_xyz_hw3 = compute_grid_normals_xyz(xyz_clean)

    Hc, Wc = ink_mask_hw.shape
    Hg, Wg = xyz_clean.shape[:2]

    sup = np.asarray(sup_mask_hw, dtype=bool)
    ink = np.asarray(ink_mask_hw, dtype=bool) & sup
    neg = sup & (~ink)

    # Strided subsampling of positives and negatives on the canvas
    pos_y, pos_x = np.nonzero(ink[:: cfg.pos_stride, :: cfg.pos_stride])
    pos_y = pos_y * cfg.pos_stride
    pos_x = pos_x * cfg.pos_stride

    neg_y, neg_x = np.nonzero(neg[:: cfg.neg_stride, :: cfg.neg_stride])
    neg_y = neg_y * cfg.neg_stride
    neg_x = neg_x * cfg.neg_stride

    cy = np.concatenate([pos_y, neg_y]).astype(np.int64)
    cx = np.concatenate([pos_x, neg_x]).astype(np.int64)
    is_pos = np.concatenate(
        [np.ones(len(pos_y), dtype=bool), np.zeros(len(neg_y), dtype=bool)]
    )
    stats.candidates_total = len(cy)

    if len(cy) == 0:
        return _empty_lift9_table(), stats

    # Fail closed if mesh grid / scale cannot reproduce the label canvas (prevents silent label shift)
    exp_hc = round(Hg / scale_yx[0])
    exp_wc = round(Wg / scale_yx[1])
    if abs(Hc - exp_hc) > 2 or abs(Wc - exp_wc) > 2:
        raise ValueError(
            f"Mesh/canvas mismatch for {cfg.scroll}/{cfg.segment}: "
            f"canvas=({Hc}, {Wc}) vs expected round(grid/scale)=({exp_hc}, {exp_wc}) "
            f"from grid=({Hg}, {Wg}) scale={scale_yx}"
        )

    gy, gx = canvas_to_grid_centered(cy, cx, (Hc, Wc), (Hg, Wg), scale_yx)
    p0_xyz = bilinear_sample_grid(xyz_clean, gy, gx)
    n_xyz = bilinear_sample_grid(normals_xyz_hw3, gy, gx)

    # Renormalize interpolated normals & drop degenerate or NaN rows
    n_norm = np.linalg.norm(n_xyz, axis=-1, keepdims=True)
    geom_ok = (
        np.isfinite(p0_xyz).all(axis=-1)
        & np.isfinite(n_xyz).all(axis=-1)
        & (n_norm[..., 0] >= 1e-6)
    )
    stats.dropped_hole_or_nan = int((~geom_ok).sum())

    cy = cy[geom_ok]
    cx = cx[geom_ok]
    is_pos = is_pos[geom_ok]
    p0_xyz = p0_xyz[geom_ok]
    n_xyz = n_xyz[geom_ok] / n_norm[geom_ok]

    if len(cy) == 0:
        return _empty_lift9_table(), stats

    # Convert xyz -> zyx
    p0_zyx = p0_xyz[:, [2, 1, 0]]
    n_zyx = n_xyz[:, [2, 1, 0]]

    # Orient normals outward relative to umbilicus radial vector r_hat (n . r_hat >= 0)
    r_hat_zyx, r_vox = umbilicus.radial_unit_zyx(p0_zyx)
    dot = np.sum(n_zyx * r_hat_zyx, axis=-1)
    recto_sign = np.where(dot >= 0.0, 1, -1).astype(np.int8)
    n_zyx = n_zyx * recto_sign[:, None]

    # OOB bag check: BOTH ends of the normal-ray bag [band_lo, band_hi] must stay strictly inside volume
    Z, Y, X = cfg.volume_shape_zyx
    m = float(cfg.volume_margin)
    p_lo = p0_zyx + float(cfg.band_lo) * n_zyx
    p_hi = p0_zyx + float(cfg.band_hi) * n_zyx
    in_bounds = (
        (np.minimum(p_lo[:, 0], p_hi[:, 0]) >= m)
        & (np.maximum(p_lo[:, 0], p_hi[:, 0]) <= Z - 1 - m)
        & (np.minimum(p_lo[:, 1], p_hi[:, 1]) >= m)
        & (np.maximum(p_lo[:, 1], p_hi[:, 1]) <= Y - 1 - m)
        & (np.minimum(p_lo[:, 2], p_hi[:, 2]) >= m)
        & (np.maximum(p_lo[:, 2], p_hi[:, 2]) <= X - 1 - m)
    )
    stats.dropped_oob_bag = int((~in_bounds).sum())
    if not np.any(in_bounds):
        return _empty_lift9_table(), stats

    cy = cy[in_bounds]
    cx = cx[in_bounds]
    is_pos = is_pos[in_bounds]
    p0_zyx = p0_zyx[in_bounds]
    n_zyx = n_zyx[in_bounds]
    r_hat_zyx = r_hat_zyx[in_bounds]
    r_vox = r_vox[in_bounds]
    recto_sign = recto_sign[in_bounds]

    # Fail-closed reserved-z guard on the full segment z-extent (+ bag + crop margin)
    z_min = float(np.minimum(p0_zyx[:, 0] + cfg.band_lo * n_zyx[:, 0], p0_zyx[:, 0] + cfg.band_hi * n_zyx[:, 0]).min())
    z_max = float(np.maximum(p0_zyx[:, 0] + cfg.band_lo * n_zyx[:, 0], p0_zyx[:, 0] + cfg.band_hi * n_zyx[:, 0]).max())
    check_z_range(
        cid,
        z_min,
        z_max,
        cfg.voxel_um,
        purpose=cfg.split,
        margin_voxels=cfg.crop_half_extent,
    )

    # Deduplicate to 1-voxel grid keeping positives over negatives (and deterministic tie-break)
    vox_key = np.rint(p0_zyx).astype(np.int64)
    # Sort so positives come first, then deterministic (z, y, x, cy, cx)
    order = np.lexsort((cx, cy, vox_key[:, 2], vox_key[:, 1], vox_key[:, 0], ~is_pos))
    cy = cy[order]
    cx = cx[order]
    is_pos = is_pos[order]
    p0_zyx = p0_zyx[order]
    n_zyx = n_zyx[order]
    r_hat_zyx = r_hat_zyx[order]
    r_vox = r_vox[order]
    recto_sign = recto_sign[order]
    vox_key = vox_key[order]

    # Keep first occurrence per unique (vz, vy, vx)
    _, first_idx = np.unique(
        vox_key.view([("z", np.int64), ("y", np.int64), ("x", np.int64)]).ravel(),
        return_index=True,
    )
    first_idx.sort()
    stats.dropped_dedup = len(cy) - len(first_idx)

    cy = cy[first_idx]
    cx = cx[first_idx]
    is_pos = is_pos[first_idx]
    p0_zyx = p0_zyx[first_idx]
    n_zyx = n_zyx[first_idx]
    r_hat_zyx = r_hat_zyx[first_idx]
    r_vox = r_vox[first_idx]
    recto_sign = recto_sign[first_idx]

    # Final deterministic sort by (z, y, x, cy, cx) for byte-identical Parquet hashing
    final_order = np.lexsort((cx, cy, p0_zyx[:, 2], p0_zyx[:, 1], p0_zyx[:, 0]))
    cy = cy[final_order]
    cx = cx[final_order]
    is_pos = is_pos[final_order]
    p0_zyx = p0_zyx[final_order]
    n_zyx = n_zyx[final_order]
    r_hat_zyx = r_hat_zyx[final_order]
    r_vox = r_vox[final_order]
    recto_sign = recto_sign[final_order]

    N = len(cy)
    stats.kept_total = N
    stats.kept_pos = int(is_pos.sum())
    stats.kept_neg = int((~is_pos).sum())

    if soft_label_hw is not None:
        labels_f32 = soft_label_hw[cy, cx].astype(np.float32)
    else:
        labels_f32 = is_pos.astype(np.float32)
    mask_f32 = np.ones(N, dtype=np.float32)

    uv_arr = np.stack([cx.astype(np.float32), cy.astype(np.float32)], axis=-1)
    band_arr = np.tile(np.array([[cfg.band_lo, cfg.band_hi]], dtype=np.int8), (N, 1))
    r_um_arr = (r_vox * float(cfg.voxel_um)).astype(np.float32)

    table = pa.table(
        {
            "scroll": pa.array([cid] * N, type=pa.string()),
            "segment": pa.array([cfg.segment] * N, type=pa.string()),
            "u": pa.array(uv_arr[:, 0], type=pa.float32()),
            "v": pa.array(uv_arr[:, 1], type=pa.float32()),
            "p0_z": pa.array(p0_zyx[:, 0].astype(np.float32), type=pa.float32()),
            "p0_y": pa.array(p0_zyx[:, 1].astype(np.float32), type=pa.float32()),
            "p0_x": pa.array(p0_zyx[:, 2].astype(np.float32), type=pa.float32()),
            "n_z": pa.array(n_zyx[:, 0].astype(np.float32), type=pa.float32()),
            "n_y": pa.array(n_zyx[:, 1].astype(np.float32), type=pa.float32()),
            "n_x": pa.array(n_zyx[:, 2].astype(np.float32), type=pa.float32()),
            "r_hat_y": pa.array(r_hat_zyx[:, 1].astype(np.float32), type=pa.float32()),
            "r_hat_x": pa.array(r_hat_zyx[:, 2].astype(np.float32), type=pa.float32()),
            "r_um": pa.array(r_um_arr, type=pa.float32()),
            "label": pa.array(labels_f32, type=pa.float32()),
            "mask": pa.array(mask_f32, type=pa.float32()),
            "band_lo": pa.array(band_arr[:, 0], type=pa.int8()),
            "band_hi": pa.array(band_arr[:, 1], type=pa.int8()),
            "recto_sign": pa.array(recto_sign, type=pa.int8()),
            "source_kind": pa.array([cfg.source_kind] * N, type=pa.string()),
            "split": pa.array([cfg.split] * N, type=pa.string()),
            "voxel_um": pa.array(np.full(N, cfg.voxel_um, dtype=np.float64), type=pa.float64()),
            "canvas_scale": pa.array(np.full(N, float(scale_yx[0]), dtype=np.float32), type=pa.float32()),
        }
    )
    meta = {
        b"lift9_schema": b"v1",
        b"guard_sha": guard_sha().encode("utf-8"),
        b"label_sha": cfg.label_sha.encode("utf-8"),
        b"villa_sha": cfg.villa_sha.encode("utf-8"),
        b"scroll": cid.encode("utf-8"),
        b"segment": cfg.segment.encode("utf-8"),
        b"split": cfg.split.encode("utf-8"),
    }
    return table.replace_schema_metadata(meta), stats


def _empty_lift9_table() -> pa.Table:
    schema = pa.schema(
        [
            ("scroll", pa.string()),
            ("segment", pa.string()),
            ("u", pa.float32()),
            ("v", pa.float32()),
            ("p0_z", pa.float32()),
            ("p0_y", pa.float32()),
            ("p0_x", pa.float32()),
            ("n_z", pa.float32()),
            ("n_y", pa.float32()),
            ("n_x", pa.float32()),
            ("r_hat_y", pa.float32()),
            ("r_hat_x", pa.float32()),
            ("r_um", pa.float32()),
            ("label", pa.float32()),
            ("mask", pa.float32()),
            ("band_lo", pa.int8()),
            ("band_hi", pa.int8()),
            ("recto_sign", pa.int8()),
            ("source_kind", pa.string()),
            ("split", pa.string()),
            ("voxel_um", pa.float64()),
            ("canvas_scale", pa.float32()),
        ],
        metadata={b"lift9_schema": b"v1", b"guard_sha": guard_sha().encode("utf-8")},
    )
    return schema.empty_table()


def write_lift9_parquet(table: pa.Table, out_path: str | Path) -> str:
    """Atomically write Lift9 Parquet with zstd compression and return SHA-256 hex digest."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd", row_group_size=131072)
    tmp.replace(dest)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def export_stos_scribbles_parquet(
    lift9_table: pa.Table,
    out_path: str | Path,
    *,
    group_size: int = 32,
) -> int:
    """Convert Lift9 points into native ScrollPrize/villa `stos` Parquet scribble schema.

    Schema expected by `vesuvius.ink_detection.stos.train`:
      scroll (string), scribble_id (string), label ('ink' | 'no_ink'), grown (bool),
      parent_id (string nullable), points_zyx (list<list<float32>>).
    """
    n = lift9_table.num_rows
    if n == 0:
        return 0
    scrolls = lift9_table["scroll"].to_pylist()
    segments = lift9_table["segment"].to_pylist()
    pz = lift9_table["p0_z"].to_numpy()
    py_ = lift9_table["p0_y"].to_numpy()
    px = lift9_table["p0_x"].to_numpy()
    lbl = lift9_table["label"].to_numpy()

    out_scroll: list[str] = []
    out_sid: list[str] = []
    out_label: list[str] = []
    out_grown: list[bool] = []
    out_parent: list[str | None] = []
    out_pts: list[list[list[float]]] = []

    pts_all = np.stack([pz, py_, px], axis=-1)
    for is_ink, tag in ((True, "ink"), (False, "no_ink")):
        idx = np.flatnonzero(lbl >= 0.5) if is_ink else np.flatnonzero(lbl < 0.5)
        for chunk_i in range(0, len(idx), group_size):
            sl = idx[chunk_i : chunk_i + group_size]
            s0 = scrolls[int(sl[0])]
            seg0 = segments[int(sl[0])]
            out_scroll.append(s0)
            out_sid.append(f"{s0}_{seg0}_{tag}_{chunk_i // group_size:06d}")
            out_label.append(tag)
            out_grown.append(False)
            out_parent.append(None)
            out_pts.append(pts_all[sl].astype(np.float32).tolist())

    stos_tbl = pa.table(
        {
            "scroll": pa.array(out_scroll, type=pa.string()),
            "scribble_id": pa.array(out_sid, type=pa.string()),
            "label": pa.array(out_label, type=pa.string()),
            "grown": pa.array(out_grown, type=pa.bool_()),
            "parent_id": pa.array(out_parent, type=pa.string()),
            "points_zyx": pa.array(out_pts, type=pa.list_(pa.list_(pa.float32()))),
        }
    ).replace_schema_metadata(
        {b"lift9_source": b"v1", b"guard_sha": guard_sha().encode("utf-8")}
    )
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")
    pq.write_table(stos_tbl, tmp, compression="zstd")
    tmp.replace(dest)
    return len(out_sid)
