"""Contract tests for Lift9 legal guard, coordinate math, umbilicus equivariance, and MIL loss."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from linc_vesuvius.guard import (
    DEFAULT_MARGIN_VOXELS,
    RESERVED_REGIONS,
    GuardError,
    canonical_scroll_id,
    check_infer_crop_edge,
    check_z_range,
    guard_sha,
    verify_guard_sha,
)
from linc_vesuvius.lift import (
    LiftConfig,
    canvas_to_grid_centered,
    cross_mesh_grid_map,
    export_stos_scribbles_parquet,
    lift_segment_arrays,
    reproject_volume_coords,
    write_lift9_parquet,
)
from linc_vesuvius.umbilicus import UmbilicusCurve, compute_geometry_channels


def test_guard_13_pinned_and_fail_closed() -> None:
    assert len(RESERVED_REGIONS) == 13
    sha = guard_sha()
    verify_guard_sha(sha)
    with pytest.raises(GuardError):
        verify_guard_sha("deadbeef")
    with pytest.raises(GuardError):
        verify_guard_sha(None)

    # Canonicalization
    assert canonical_scroll_id("0139") == "PHerc0139"
    assert canonical_scroll_id("pherc. 0125") == "PHerc0125"
    assert canonical_scroll_id("0009B") == "PHerc0009B"
    assert canonical_scroll_id("paris4") == "PHercParis4"

    # Unknown scroll fails closed
    with pytest.raises(GuardError):
        check_z_range("PHerc9999", 0, 100, 9.362, purpose="train")

    # Eval-only PHerc0841 forbidden in train/val
    with pytest.raises(GuardError):
        check_z_range("PHerc0841", 0, 100, 9.366, purpose="train")
    check_z_range("PHerc0841", 0, 100, 9.366, purpose="eval0841")

    # Reserved top third with margin rejected
    spec = RESERVED_REGIONS["PHerc0125"]
    with pytest.raises(GuardError):
        check_z_range("PHerc0125", 1000, spec.z_reserved_start - DEFAULT_MARGIN_VOXELS, spec.voxel_um, purpose="train")
    # Safely below margin passes
    check_z_range("PHerc0125", 1000, spec.z_reserved_start - DEFAULT_MARGIN_VOXELS - 1, spec.voxel_um, purpose="train")


def test_reproject_and_canvasmap_exact_inverse() -> None:
    # Exact round-trip with PR #2877 surface_benchmark.py:195-196 formula
    H9, W9 = 364, 340
    scale9 = 0.05
    Hc, Wc = round(H9 / scale9), round(W9 / scale9)
    g9y = np.array([10.25, 100.5, 250.75, 350.0])
    g9x = np.array([12.5, 120.0, 210.125, 320.5])
    c9y = (g9y - H9 / 2) / scale9 + Hc / 2 - 0.5
    c9x = (g9x - W9 / 2) / scale9 + Wc / 2 - 0.5
    rec_y, rec_x = canvas_to_grid_centered(c9y, c9x, (Hc, Wc), (H9, W9), (scale9, scale9))
    np.testing.assert_allclose(rec_y, g9y, atol=1e-10)
    np.testing.assert_allclose(rec_x, g9x, atol=1e-10)

    # Regression lock: truncating voxel_um (9.0 vs 9.366) creates > 5 vox drift at 200+ vox from origin
    pts = np.array([[1000.0, 1000.0, 1000.0]])
    p_exact = reproject_volume_coords(pts, 2.403, 9.366)
    p_trunc = reproject_volume_coords(pts, 2.403, 9.0)
    assert np.linalg.norm(p_exact - p_trunc) > 10.0

    # Cross-mesh half-cell resample check
    gy, gx = cross_mesh_grid_map(np.array([0, 9]), np.array([0, 9]), (10, 10), (20, 20))
    np.testing.assert_allclose(gy, [0.5, 18.5], atol=1e-10)
    np.testing.assert_allclose(gx, [0.5, 18.5], atol=1e-10)


def _synthetic_cylindrical_mesh(Hg: int = 30, Wg: int = 30, r: float = 120.0) -> tuple[np.ndarray, np.ndarray, UmbilicusCurve]:
    """Build a smooth cylindrical papyrus sheet centered around (cy=500, cx=500) in xyz coords."""
    cy, cx = 500.0, 500.0
    theta = np.linspace(0.2, 1.2, Wg)
    z = np.linspace(200.0, 350.0, Hg)
    Z, TH = np.meshgrid(z, theta, indexing="ij")
    X = cx + r * np.cos(TH)
    Y = cy + r * np.sin(TH)
    xyz = np.stack([X, Y, Z], axis=-1).astype(np.float64)
    valid = np.ones((Hg, Wg), dtype=bool)
    umb = UmbilicusCurve.straight_axis(z_max=1000.0, cy=cy, cx=cx, voxel_um=9.362, handedness=1)
    return xyz, valid, umb


def test_holes_normals_oob_and_determinism(tmp_path: Path) -> None:
    xyz, valid, umb = _synthetic_cylindrical_mesh(32, 32, r=120.0)
    # Punch a -1 hole block in the center
    xyz[14:17, 14:17, :] = -1.0
    valid[14:17, 14:17] = False

    scale = (0.5, 0.5)
    Hc, Wc = round(32 / 0.5), round(32 / 0.5)
    sup = np.ones((Hc, Wc), dtype=bool)
    ink = np.zeros((Hc, Wc), dtype=bool)
    ink[10:50, 10:50] = True

    cfg = LiftConfig(
        scroll="PHerc0139",
        segment="seg_synth",
        voxel_um=9.362,
        volume_shape_zyx=(1000, 1000, 1000),
        split="train",
        pos_stride=1,
        neg_stride=2,
        label_sha="testsha",
    )
    tbl1, stats1 = lift_segment_arrays(xyz, valid, scale, ink, sup, umb, cfg)
    tbl2, _ = lift_segment_arrays(xyz, valid, scale, ink, sup, umb, cfg)

    assert stats1.kept_total > 0
    assert stats1.dropped_hole_or_nan > 0

    # Normals unit length, finite, and oriented outward (n . r_hat >= 0)
    nz = tbl1["n_z"].to_numpy()
    ny = tbl1["n_y"].to_numpy()
    nx = tbl1["n_x"].to_numpy()
    norms = np.sqrt(nz**2 + ny**2 + nx**2)
    assert np.all(np.isfinite(norms))
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    rhy = tbl1["r_hat_y"].to_numpy()
    rhx = tbl1["r_hat_x"].to_numpy()
    dots = ny * rhy + nx * rhx
    assert np.all(dots >= -1e-5)

    # All bag endpoints stay inside volume margins
    pz = tbl1["p0_z"].to_numpy()
    py_ = tbl1["p0_y"].to_numpy()
    px = tbl1["p0_x"].to_numpy()
    for t in (-4.0, 4.0):
        assert np.all((pz + t * nz >= 2.0) & (pz + t * nz <= 997.0))
        assert np.all((py_ + t * ny >= 2.0) & (py_ + t * ny <= 997.0))
        assert np.all((px + t * nx >= 2.0) & (px + t * nx <= 997.0))

    # Byte-identical deterministic Parquet hash
    h1 = write_lift9_parquet(tbl1, tmp_path / "a.parquet")
    h2 = write_lift9_parquet(tbl2, tmp_path / "b.parquet")
    assert h1 == h2

    # Metadata stamps guard_sha
    md = pq.read_schema(tmp_path / "a.parquet").metadata
    verify_guard_sha(md[b"guard_sha"].decode("utf-8"))

    # Export to stos scribble Parquet succeeds
    n_scribbles = export_stos_scribbles_parquet(tbl1, tmp_path / "stos.parquet")
    assert n_scribbles > 0
    st = pq.read_table(tmp_path / "stos.parquet")
    assert set(["scroll", "scribble_id", "label", "grown", "parent_id", "points_zyx"]).issubset(st.column_names)


def test_geom_equivariance_rot90_and_flips() -> None:
    umb = UmbilicusCurve.straight_axis(z_max=500.0, cy=250.0, cx=300.0, voxel_um=9.362, handedness=1)
    g0 = compute_geometry_channels((100, 200, 240), (8, 16, 16), umb, 9.362)
    assert g0.shape == (4, 8, 16, 16)
    assert np.all(np.isfinite(g0))

    # Radial unit norm is 1 everywhere
    rn = np.hypot(g0[0], g0[1])
    np.testing.assert_allclose(rn, 1.0, atol=1e-5)

    # 4 x 90-degree rotations return identically to g0
    g4 = compute_geometry_channels((100, 200, 240), (8, 16, 16), umb, 9.362, rot90_k=4)
    np.testing.assert_allclose(g4, g0, atol=1e-6)

    # Verify rot90_k=1 vector direction: a point at (+x from center) has (vy=0, vx=+1);
    # after rot90(k=1, axes=(1,2)) (+x moves to -y), rotated vector must be (vy'=-1, vx'=0).
    g_right = compute_geometry_channels((100, 250, 350), (2, 1, 1), umb, 9.362)
    np.testing.assert_allclose(g_right[0, 0, 0, 0], 0.0, atol=1e-5)
    np.testing.assert_allclose(g_right[1, 0, 0, 0], 1.0, atol=1e-5)
    g_right_rot = compute_geometry_channels((100, 250, 350), (2, 1, 1), umb, 9.362, rot90_k=1)
    np.testing.assert_allclose(g_right_rot[0, 0, 0, 0], -1.0, atol=1e-5)
    np.testing.assert_allclose(g_right_rot[1, 0, 0, 0], 0.0, atol=1e-5)

    # Flipping y or x flips curvature handedness chi
    g_fy = compute_geometry_channels((100, 200, 240), (8, 16, 16), umb, 9.362, flip_y=True)
    np.testing.assert_allclose(g_fy[3], -np.flip(g0[3], axis=1), atol=1e-6)
    g_fx = compute_geometry_channels((100, 200, 240), (8, 16, 16), umb, 9.362, flip_x=True)
    np.testing.assert_allclose(g_fx[3], -np.flip(g0[3], axis=2), atol=1e-6)


def test_infer_contract_2500um_and_no_mesh_imports() -> None:
    check_infer_crop_edge((256, 256, 256), 9.366)  # 2397.7 um <= 2500 um
    with pytest.raises(GuardError):
        check_infer_crop_edge((268, 256, 256), 9.366)  # 2510.1 um > 2500 um

    # Static AST check: mil_model.py and umbilicus.py NEVER import tifxyz / vc / mesh code
    pkg_dir = Path(__file__).resolve().parent.parent / "linc_vesuvius"
    for fname in ("mil_model.py", "umbilicus.py"):
        tree = ast.parse((pkg_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "tifxyz" not in alias.name and alias.name != "vc"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "tifxyz" not in node.module and not node.module.startswith("vc")


def test_umbilicus_official_schema_and_coarse_volume(tmp_path: Path) -> None:
    # Verify official Vesuvius control_points + metadata JSON round-trip
    u_orig = UmbilicusCurve.straight_axis(z_max=2000.0, cy=400.0, cx=500.0, voxel_um=9.362, handedness=1)
    p = u_orig.to_json(tmp_path / "umb.json", source="unit_test")
    u_loaded = UmbilicusCurve.from_json(p)
    assert u_loaded.voxel_um == pytest.approx(9.362)
    cy, cx = u_loaded.center_yx(np.array([1000.0]))
    assert cy[0] == pytest.approx(400.0) and cx[0] == pytest.approx(500.0)

    # Verify coarse-volume centroid estimator tracks a tilted scroll centerline
    vol = np.zeros((40, 64, 64), dtype=np.uint8)
    yy, xx = np.mgrid[0:64, 0:64]
    for z in range(40):
        cy_z = 26.0 + 0.25 * z
        cx_z = 34.0 - 0.15 * z
        vol[z] = np.where(np.hypot(yy - cy_z, xx - cx_z) <= 14.0, 180, 0).astype(np.uint8)
    u_est = UmbilicusCurve.from_coarse_volume(vol, scale_factor=16, voxel_um=9.362)
    cy_mid, cx_mid = u_est.center_yx(np.array([20.5 * 16 - 0.5]))
    assert abs(cy_mid[0] - ((26.0 + 0.25 * 20 + 0.5) * 16 - 0.5)) < 8.0
    assert abs(cx_mid[0] - ((34.0 - 0.15 * 20 + 0.5) * 16 - 0.5)) < 8.0
