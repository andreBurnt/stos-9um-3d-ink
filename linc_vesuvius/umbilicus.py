"""Umbilicus center-axis geometry channel encoder (3D Ink Prize Exception 1, PR #2912).

Computes 4 mesh-free canonical scroll geometry channels for any 3D crop given ONLY:
  - crop origin (z0, y0, x0) in target volume voxels
  - crop shape (D, H, W)
  - official scroll umbilicus center_yx(z) curve
  - target voxel spacing voxel_um

Channels:
  0: r_hat_y   = (y - cy(z)) / r        (radial unit vector y component; outward from umbilicus)
  1: r_hat_x   = (x - cx(z)) / r        (radial unit vector x component; outward from umbilicus)
  2: log_r     = log(r * voxel_um / r_ref_um)  (scale-invariant normalized radial distance)
  3: kappa_s   = chi * clamp(r_ref_um / (r * voxel_um), 0, 8) / 8  (signed curvature / winding handedness)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class UmbilicusCurve:
    """Piecewise-linear umbilicus centerline center_yx(z) in target-volume voxel coordinates."""

    z_knots: np.ndarray  # (K,) float64 strictly increasing
    y_knots: np.ndarray  # (K,) float64
    x_knots: np.ndarray  # (K,) float64
    voxel_um: float
    handedness: int = 1  # chi in {-1, 0, +1}; 0 disables curvature channel

    def __post_init__(self) -> None:
        if self.z_knots.ndim != 1 or len(self.z_knots) < 2:
            raise ValueError("UmbilicusCurve requires at least 2 z knots")
        if not (len(self.z_knots) == len(self.y_knots) == len(self.x_knots)):
            raise ValueError("UmbilicusCurve knot lengths must match")
        if not np.all(np.diff(self.z_knots) > 0):
            raise ValueError("UmbilicusCurve z_knots must be strictly increasing")
        if self.handedness not in (-1, 0, 1):
            raise ValueError(f"handedness must be -1, 0, or +1, got {self.handedness}")

    def center_yx(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Linearly interpolate (cy, cx) for arbitrary z coordinates (clamped at endpoints)."""
        z_arr = np.asarray(z, dtype=np.float64)
        cy = np.interp(z_arr, self.z_knots, self.y_knots)
        cx = np.interp(z_arr, self.z_knots, self.x_knots)
        return cy, cx

    def radial_unit_zyx(self, points_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (r_hat_zyx (N,3) with z=0, radius_vox (N,)) at arbitrary 3D points."""
        pts = np.asarray(points_zyx, dtype=np.float64)
        cy, cx = self.center_yx(pts[:, 0])
        dy = pts[:, 1] - cy
        dx = pts[:, 2] - cx
        r = np.maximum(np.hypot(dy, dx), 2.0)
        r_hat = np.zeros_like(pts, dtype=np.float64)
        r_hat[:, 1] = dy / r
        r_hat[:, 2] = dx / r
        return r_hat, r

    def rescale(self, target_voxel_um: float) -> UmbilicusCurve:
        """Rescale umbilicus coordinates from self.voxel_um to target_voxel_um (pixel-center convention)."""
        ratio = self.voxel_um / float(target_voxel_um)
        return UmbilicusCurve(
            z_knots=(self.z_knots + 0.5) * ratio - 0.5,
            y_knots=(self.y_knots + 0.5) * ratio - 0.5,
            x_knots=(self.x_knots + 0.5) * ratio - 0.5,
            voxel_um=float(target_voxel_um),
            handedness=self.handedness,
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        voxel_um: float | None = None,
        handedness: int = 1,
    ) -> UmbilicusCurve:
        """Load standard Vesuvius umbilicus JSON.

        Supports both:
          - Official Vesuvius schema: {"control_points": [{"x":..,"y":..,"z":..,"score":..}, ...],
            "metadata": {"voxelsize_um": ...}}
          - Simple list/dict schemas: [[x,y,z], ...] or {"points"/"umbilicus"/"knots": [[x,y,z], ...]}
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        src_um = voxel_um
        if isinstance(raw, dict):
            meta = raw.get("metadata") or {}
            if src_um is None and "voxelsize_um" in meta:
                src_um = float(meta["voxelsize_um"])
            pts = (
                raw.get("control_points")
                or raw.get("points")
                or raw.get("umbilicus")
                or raw.get("knots")
            )
            if pts is None:
                raise ValueError(f"Unrecognized umbilicus JSON keys in {path}: {list(raw.keys())}")
        else:
            pts = raw
        if not pts:
            raise ValueError(f"Empty umbilicus points in {path}")
        if isinstance(pts[0], dict):
            arr = np.array([[float(p["x"]), float(p["y"]), float(p["z"])] for p in pts], dtype=np.float64)
        else:
            arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected (K, 3) umbilicus array, got {arr.shape}")
        if src_um is None:
            raise ValueError(f"voxel_um must be provided when metadata.voxelsize_um is absent in {path}")
        # Vesuvius umbilicus files store [x, y, z]
        order = np.argsort(arr[:, 2])
        arr = arr[order]
        # Deduplicate identical z rows by averaging
        uz, inv = np.unique(arr[:, 2], return_inverse=True)
        ux = np.bincount(inv, weights=arr[:, 0]) / np.bincount(inv)
        uy = np.bincount(inv, weights=arr[:, 1]) / np.bincount(inv)
        return cls(z_knots=uz, y_knots=uy, x_knots=ux, voxel_um=float(src_um), handedness=handedness)

    @classmethod
    def straight_axis(
        cls,
        z_max: float,
        cy: float,
        cx: float,
        voxel_um: float,
        handedness: int = 1,
    ) -> UmbilicusCurve:
        """Fallback constant-axis umbilicus when only a scroll bounding center is known."""
        return cls(
            z_knots=np.array([0.0, float(z_max)], dtype=np.float64),
            y_knots=np.array([float(cy), float(cy)], dtype=np.float64),
            x_knots=np.array([float(cx), float(cx)], dtype=np.float64),
            voxel_um=float(voxel_um),
            handedness=handedness,
        )

    @classmethod
    def from_coarse_volume(
        cls,
        coarse_zyx: np.ndarray,
        scale_factor: int,
        voxel_um: float,
        *,
        full_z: int | None = None,
        handedness: int = 1,
    ) -> UmbilicusCurve:
        """Estimate a smooth mesh-free scroll center-axis (cy(z), cx(z)) from a coarse OME-Zarr level.

        Uses robust per-slice papyrus mask centroids smoothed along z (100% legal, zero meshes/labels).
        """
        vol = np.asarray(coarse_zyx, dtype=np.float32)
        Z, Y, X = vol.shape
        nz = vol[vol > 0]
        if len(nz) < 1000:
            z_end = float(full_z if full_z is not None else Z * scale_factor)
            return cls.straight_axis(z_end, (Y * scale_factor) / 2.0, (X * scale_factor) / 2.0, voxel_um, handedness)
        p25, p75 = np.percentile(nz, [25, 75])
        thr = 0.5 * (p25 + p75) if p75 > p25 else 0.5 * p75
        yy = np.arange(Y, dtype=np.float64)[:, None]
        xx = np.arange(X, dtype=np.float64)[None, :]
        zk, yk, xk = [], [], []
        for zi in range(Z):
            m = vol[zi] >= thr
            cnt = int(m.sum())
            if cnt < max(50, int(0.005 * Y * X)):
                continue
            cy = float((m * yy).sum() / cnt)
            cx = float((m * xx).sum() / cnt)
            zk.append((zi + 0.5) * scale_factor - 0.5)
            yk.append((cy + 0.5) * scale_factor - 0.5)
            xk.append((cx + 0.5) * scale_factor - 0.5)
        if len(zk) < 4:
            z_end = float(full_z if full_z is not None else Z * scale_factor)
            return cls.straight_axis(z_end, (Y * scale_factor) / 2.0, (X * scale_factor) / 2.0, voxel_um, handedness)
        z_arr = np.asarray(zk, dtype=np.float64)
        y_arr = np.asarray(yk, dtype=np.float64)
        x_arr = np.asarray(xk, dtype=np.float64)
        # Smooth with a cubic polynomial along z to reject localized scroll cracks/voids
        deg = min(3, len(z_arr) - 1)
        zn = (z_arr - z_arr.mean()) / max(z_arr.std(), 1.0)
        py = np.polyval(np.polyfit(zn, y_arr, deg), zn)
        px = np.polyval(np.polyfit(zn, x_arr, deg), zn)
        # Subsample to <= 64 evenly spaced knots for compact JSON serialization
        idx = np.unique(np.linspace(0, len(z_arr) - 1, min(64, len(z_arr))).astype(int))
        return cls(
            z_knots=z_arr[idx],
            y_knots=py[idx],
            x_knots=px[idx],
            voxel_um=float(voxel_um),
            handedness=handedness,
        )

    def to_json(self, path: str | Path, *, source: str = "coarse_centroid") -> Path:
        """Save umbilicus in official Vesuvius control_points + metadata JSON format."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "control_points": [
                {"x": round(float(x), 2), "y": round(float(y), 2), "z": round(float(z), 2), "score": 100}
                for z, y, x in zip(self.z_knots, self.y_knots, self.x_knots)
            ],
            "metadata": {
                "voxelsize_um": float(self.voxel_um),
                "handedness": int(self.handedness),
                "source": source,
                "total_points": len(self.z_knots),
            },
        }
        out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return out


def compute_geometry_channels(
    origin_zyx: tuple[float, float, float],
    shape_dhw: tuple[int, int, int],
    umbilicus: UmbilicusCurve,
    voxel_um: float,
    *,
    r_ref_um: float = 4000.0,
    rot90_k: int = 0,
    flip_y: bool = False,
    flip_x: bool = False,
) -> np.ndarray:
    """Compute (4, D, H, W) float32 canonical umbilicus geometry channels.

    Supports exact augmentation equivariance: if the CT crop is rotated by `rot90_k` (in the yx plane,
    matching `np.rot90(crop, k=rot90_k, axes=(1, 2))`) and optionally flipped along y or x, the vector
    channels (r_hat_y, r_hat_x) rotate/flip identically and handedness `chi` flips sign on reflections.
    """
    D, H, W = (int(shape_dhw[0]), int(shape_dhw[1]), int(shape_dhw[2]))
    z0, y0, x0 = (float(origin_zyx[0]), float(origin_zyx[1]), float(origin_zyx[2]))

    z = z0 + np.arange(D, dtype=np.float64)
    y = y0 + np.arange(H, dtype=np.float64)
    x = x0 + np.arange(W, dtype=np.float64)
    cy, cx = umbilicus.center_yx(z)

    dy = y[None, :, None] - cy[:, None, None]  # (D, H, 1)
    dx = x[None, None, :] - cx[:, None, None]  # (D, 1, W)
    dy_3d = np.broadcast_to(dy, (D, H, W))
    dx_3d = np.broadcast_to(dx, (D, H, W))

    r_vox = np.maximum(np.hypot(dy_3d, dx_3d), 2.0)
    r_um = r_vox * float(voxel_um)

    r_hat_y = (dy_3d / r_vox).astype(np.float32)
    r_hat_x = (dx_3d / r_vox).astype(np.float32)
    log_r = np.log(r_um / float(r_ref_um)).astype(np.float32)

    chi = float(umbilicus.handedness)
    kappa_mag = np.clip(float(r_ref_um) / r_um, 0.0, 8.0) / 8.0
    kappa = (chi * kappa_mag).astype(np.float32)

    # Apply exact spatial + vector transforms if requested
    k = rot90_k % 4
    if k != 0:
        r_hat_y = np.rot90(r_hat_y, k=k, axes=(1, 2))
        r_hat_x = np.rot90(r_hat_x, k=k, axes=(1, 2))
        log_r = np.rot90(log_r, k=k, axes=(1, 2))
        kappa = np.rot90(kappa, k=k, axes=(1, 2))
        # In (y, x) image coords, np.rot90(k=1, axes=(1,2)) maps old (y, x) -> new (y', x') = (-x, y):
        # so vector components transform as (vy', vx') = (-vx, vy) per 90-deg step.
        for _ in range(k):
            r_hat_y, r_hat_x = -r_hat_x, r_hat_y

    if flip_y:
        r_hat_y = -np.flip(r_hat_y, axis=1)
        r_hat_x = np.flip(r_hat_x, axis=1)
        log_r = np.flip(log_r, axis=1)
        kappa = -np.flip(kappa, axis=1)

    if flip_x:
        r_hat_y = np.flip(r_hat_y, axis=2)
        r_hat_x = -np.flip(r_hat_x, axis=2)
        log_r = np.flip(log_r, axis=2)
        kappa = -np.flip(kappa, axis=2)

    return np.stack([r_hat_y, r_hat_x, log_r, kappa], axis=0).copy()
