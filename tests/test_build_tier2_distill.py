"""Offline tests for scripts/build_tier2_distill_targets.py (Tier-2 cross-scan teacher distillation)."""

from __future__ import annotations

import os
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from linc_vesuvius.guard import GuardError, guard_sha

_SPEC = importlib.util.spec_from_file_location(
    "build_tier2_distill_targets", Path(__file__).resolve().parents[1] / "scripts" / "build_tier2_distill_targets.py"
)
t2 = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = t2  # dataclasses resolve annotations through sys.modules
_SPEC.loader.exec_module(t2)

SPEC = t2.PAIRS["PHerc0500P2"]  # moving = hi
RATIO = SPEC.hi_um / SPEC.lo_um


# ------------------------------------------------------------------ synthetic fixtures


def _rotation(deg: float = 20.0) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def similarity_transform(scale: float = RATIO, *, reflect: bool = False, fixed_volume: str = SPEC.lo_volume) -> dict:
    lin = scale * _rotation()
    if reflect:
        lin = lin @ np.diag([1.0, 1.0, -1.0])
    return {
        "fixed_volume": fixed_volume,
        "transformation_matrix": np.hstack([lin, [[300.0], [200.0], [100.0]]]).tolist(),
        "fit": {"model": "similarity7", "geometry": {"scale": scale, "reflected": reflect}},
        "moving_landmarks": [],
    }


def make_scan_map(**kw) -> "t2.ScanMap":
    return t2.ScanMap(t2.Warp(similarity_transform(**kw)), "hi")


def make_segment(scan_map, *, h: int = 24, w: int = 24, step_hi: float = 39.0, centre=(6464.0, 6464.0, 6464.0), holes: bool = False):
    """A gently curved sheet on the hi scan (xyz voxels) and its exact image on the lo scan."""
    i, j = np.meshgrid(np.arange(h) - h / 2, np.arange(w) - w / 2, indexing="ij")
    x = centre[0] + step_hi * j
    y = centre[1] + step_hi * i
    z = centre[2] + 0.0004 * ((step_hi * i) ** 2 - (step_hi * j) ** 2)
    x_hi = np.stack([x, y, z], axis=-1)
    if holes:
        x_hi[0, :3] = np.nan
    x_lo = scan_map.hi_to_lo(x_hi.reshape(-1, 3)).reshape(x_hi.shape)
    return t2.SegmentPair(SPEC.scroll, "seg-test", x_lo, x_hi).finish(SPEC.lo_um)


class ArrayVolume:
    """In-memory hi-res volume: intensity depends only on the global z voxel index."""

    shape = (20000, 20000, 20000)

    def __init__(self) -> None:
        self.bytes_fetched = 0

    def read(self, origin, shape):
        z = (np.arange(origin[0], origin[0] + shape[0]) % 200 + 20).astype(np.uint8)
        self.bytes_fetched += int(np.prod(shape))
        return np.broadcast_to(z[:, None, None], tuple(shape)).copy()


class AllOccupied:
    def occupied(self, zyx):
        return np.ones(np.asarray(zyx).shape[:-1], dtype=bool)


class ZTeacher:
    """Fake teacher: logit = window-local z of the query point."""

    update = 7
    view_side = 128

    def predict(self, raw_bdhw, local_zyx):
        assert raw_bdhw.dtype == np.uint8 and raw_bdhw.shape[1:] == (128, 128, 128)
        return [np.asarray(p, dtype=np.float32)[:, 0] for p in local_zyx]


# ------------------------------------------------------------------ guard


def test_allowlist_is_three_public_training_scrolls() -> None:
    assert sorted(t2.PAIRS) == ["PHerc0009B", "PHerc0139", "PHerc0500P2"]
    for s in t2.PAIRS:
        assert t2.pair_for(s).scroll == s
    assert t2.pair_for("0139").scroll == "PHerc0139"


@pytest.mark.parametrize("scroll", ["PHerc0841", "pherc 0841", "PHerc0814", "PHerc1667", "PHerc0125", "PHerc9999", "Scroll1"])
def test_other_scrolls_fail_closed(scroll: str) -> None:
    with pytest.raises(GuardError):
        t2.pair_for(scroll)
    with pytest.raises((GuardError, SystemExit)):
        t2.parse_args(["--scrolls", scroll, "--dry-run-metadata"])


def test_urls_outside_the_allowlist_are_refused_before_any_request(monkeypatch) -> None:
    def boom(*a, **k):
        raise AssertionError("network must not be touched")

    monkeypatch.setattr(t2.urllib.request, "urlopen", boom)
    for url in (
        f"{t2.BUCKET}/PHerc0841/volumes/x.zarr/0/.zarray",
        f"{t2.BUCKET}/PHerc0814/segments/",
        f"{t2.BUCKET}/?list-type=2&prefix=PHerc0841%2Fsegments%2F&delimiter=%2F",
        f"{t2.BUCKET}/?list-type=2&prefix=&delimiter=%2F",
        "https://example.org/PHerc0139/volumes/x",
        f"{t2.BUCKET}/PHerc0139",
    ):
        with pytest.raises(GuardError):
            t2.http_get(url)
        with pytest.raises(GuardError):
            t2.cached_get(url, None)
    assert t2.assert_allowed_url(f"{t2.BUCKET}/PHerc0139/transforms/a/holdout.json")
    assert t2.assert_allowed_url(f"{t2.BUCKET}/?list-type=2&prefix=PHerc0009B%2Fsegments%2F&delimiter=%2F")


def test_guard_patch_calls_check_z_range_as_train_on_both_scans(monkeypatch) -> None:
    calls = []

    def spy(scroll, z_lo, z_hi, voxel_um, *, purpose="train", **kw):
        calls.append((scroll, voxel_um, purpose))
        return (z_lo, z_hi)

    monkeypatch.setattr(t2, "check_z_range", spy)
    t2.guard_patch(SPEC, np.array([[10.0, 1.0, 1.0], [12.0, 1.0, 1.0]]), (128, 0, 0), 128)
    assert calls == [(SPEC.scroll, SPEC.lo_um, "train"), (SPEC.scroll, SPEC.hi_um, "train")]
    with pytest.raises(GuardError):
        t2.guard_patch(SPEC, np.array([[np.nan, 1.0, 1.0]]), (0, 0, 0), 128)
    with pytest.raises(GuardError):
        t2.guard_patch(SPEC, np.zeros((0, 3)), (0, 0, 0), 128)


def test_guard_patch_propagates_guard_errors(monkeypatch) -> None:
    def deny(*a, **k):
        raise GuardError("reserved")

    monkeypatch.setattr(t2, "check_z_range", deny)
    with pytest.raises(GuardError):
        t2.guard_patch(SPEC, np.array([[10.0, 1.0, 1.0]]), (0, 0, 0), 128)


# ------------------------------------------------------------------ warp + registration gate


def _tps_transform(rng) -> dict:
    t = similarity_transform()
    ctrl = rng.uniform(5000, 8000, size=(12, 3))
    t["deformation"] = {
        "model": "thin-plate-spline",
        "kernel": "-r",
        "regularisation": 1e-6,
        "effective_parameters": 36.0,
        "centre": ctrl.mean(0).tolist(),
        "scale": 2500.0,
        "control_points": ctrl.tolist(),
        "weights": rng.normal(scale=0.5, size=(12, 3)).tolist(),
        "affine": rng.normal(scale=0.3, size=(4, 3)).tolist(),
    }
    t["deformation"]["inverse"] = {
        "centre": [1500.0, 1500.0, 1500.0],
        "scale": 600.0,
        "control_points": rng.uniform(1000, 2000, size=(12, 3)).tolist(),
        "weights": rng.normal(scale=0.5, size=(12, 3)).tolist(),
        "affine": rng.normal(scale=0.3, size=(4, 3)).tolist(),
    }
    return t


def test_warp_matches_the_spline_definition() -> None:
    rng = np.random.default_rng(0)
    t = _tps_transform(rng)
    warp = t2.Warp(t)
    p = rng.uniform(5000, 8000, size=(50, 3))
    m, d = np.asarray(t["transformation_matrix"]), t["deformation"]
    q = (p - np.asarray(d["centre"])) / d["scale"]
    c = (np.asarray(d["control_points"]) - np.asarray(d["centre"])) / d["scale"]
    expected = p @ m[:, :3].T + m[:, 3]
    for k in range(len(p)):
        r = np.linalg.norm(q[k] - c, axis=1)
        expected[k] += -r @ np.asarray(d["weights"]) + np.asarray(d["affine"])[0] + q[k] @ np.asarray(d["affine"])[1:]
    np.testing.assert_allclose(warp.moving_to_fixed(p), expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(warp.moving_to_fixed(p, affine_only=True), p @ m[:, :3].T + m[:, 3], atol=1e-9)
    # the backward map is the inverse affine plus the *fitted* inverse spline, never the affine alone
    assert np.abs(warp.fixed_to_moving(p[:5] * RATIO) - warp.fixed_to_moving(p[:5] * RATIO, affine_only=True)).max() > 1e-3


def test_warp_matches_upstream_volreg_when_available() -> None:
    root = Path(os.path.join(os.environ.get("VILLA", "villa"), "foundation/volume-registration/pipeline"))
    if not (root / "volreg" / "cores" / "deformable.py").is_file():
        pytest.skip("villa volreg not checked out")
    pytest.importorskip("scipy")
    sys.path.insert(0, str(root))
    try:
        from volreg.cores.deformable import correction_from_json
    except Exception as exc:  # noqa: BLE001 - optional cross-check
        pytest.skip(f"volreg import failed: {exc}")
    finally:
        sys.path.remove(str(root))
    rng = np.random.default_rng(1)
    t = _tps_transform(rng)
    upstream = correction_from_json(np.asarray(t["transformation_matrix"]), t["deformation"])
    p = rng.uniform(5000, 8000, size=(40, 3))
    warp = t2.Warp(t)
    np.testing.assert_allclose(warp.moving_to_fixed(p), upstream.apply(p), atol=1e-8)
    np.testing.assert_allclose(warp.fixed_to_moving(p * RATIO), upstream.inverted().apply(p * RATIO), atol=1e-8)


def test_warp_refuses_a_bend_without_inverse_or_unknown_kernel() -> None:
    t = _tps_transform(np.random.default_rng(0))
    del t["deformation"]["inverse"]
    with pytest.raises(ValueError):
        t2.Warp(t)
    t = _tps_transform(np.random.default_rng(0))
    t["deformation"]["kernel"] = "r2logr"
    with pytest.raises(ValueError):
        t2.Warp(t)


def _registration(offset_fine_vox: float, *, reflect: bool = False, publish: str = "bend", n: int = 24) -> dict:
    transform = similarity_transform(reflect=reflect)
    sm = t2.ScanMap(t2.Warp(transform), SPEC.moving)
    rng = np.random.default_rng(3)
    centres_zyx = rng.uniform(1000, 2000, size=(n, 3))
    fine_xyz = sm.lo_to_hi(centres_zyx[:, ::-1]) + np.array([offset_fine_vox, 0.0, 0.0])
    patches = [
        {"id": f"p{k:04d}", "centre_zyx": centres_zyx[k].tolist(), "fine_zyx": fine_xyz[k, ::-1].tolist(), "answer": {"answer": "lines-up"}}
        for k in range(n)
    ]
    patches.append({"id": "p9999", "centre_zyx": [0, 0, 0], "fine_zyx": [9e5, 9e5, 9e5], "answer": {"answer": "no"}})
    score = {"median_fine_voxels": offset_fine_vox, "p90_fine_voxels": offset_fine_vox, "worst_fine_voxels": offset_fine_vox, "bar": {"passes": True}}
    return {
        "transform": transform,
        "fit": {"fine_um": SPEC.hi_um, "coarse_um": SPEC.lo_um, "scores": {"bend": score}},
        "holdout": {"patches": patches},
        "review": {"status": "decided", "decision": {"publish": publish, "at": "2026-11-09"}},
        "pair": {"fixed": {"url": f"x/{SPEC.lo_volume}/"}, "moving": {"url": f"x/{SPEC.hi_volume}/"}},
    }


def test_registration_gate_reports_holdout_residual_in_um() -> None:
    _, rep = t2.check_registration(SPEC, _registration(2.0), 15.0)
    b = rep["holdout_bend"]
    assert b["lines_up"] == 24  # the "no" patch is not scored
    assert b["median_um"] == pytest.approx(2.0 * SPEC.hi_um, abs=1e-6)
    assert b["worst_um"] == pytest.approx(2.0 * SPEC.hi_um, abs=1e-6)
    assert rep["holdout_answers"] == {"lines-up": 24, "no": 1}
    assert rep["det_sign"] == 1 and rep["voxels9_at_worst"] == pytest.approx(2.0 * RATIO, abs=1e-6)


def test_registration_gate_fails_closed() -> None:
    with pytest.raises(GuardError, match="worst hold-out residual"):
        t2.check_registration(SPEC, _registration(7.0), 15.0)  # 7 * 2.215 = 15.5 um
    with pytest.raises(GuardError, match="reflected"):
        t2.check_registration(SPEC, _registration(1.0, reflect=True), 15.0)
    with pytest.raises(GuardError, match="human-decided"):
        t2.check_registration(SPEC, _registration(1.0, publish="affine"), 15.0)
    with pytest.raises(GuardError, match="lines-up"):
        t2.check_registration(SPEC, _registration(1.0, n=5), 15.0)
    tampered = _registration(1.0)
    tampered["fit"]["scores"]["bend"]["worst_fine_voxels"] = 0.2  # published score no longer reproducible
    with pytest.raises(GuardError, match="recomputed"):
        t2.check_registration(SPEC, tampered, 15.0)
    wrong_volume = _registration(1.0)
    wrong_volume["transform"]["fixed_volume"] = "20250820105138-2.403um-0.2m-77keV-masked.zarr"
    with pytest.raises(GuardError, match="fixed_volume"):
        t2.check_registration(SPEC, wrong_volume, 15.0)


# ------------------------------------------------------------------ mesh pairing + normal parity


def test_ray_offsets_are_17_from_minus6_to_plus6() -> None:
    t = t2.ray_offsets()
    assert len(t) == 17 and t[0] == -6.0 and t[-1] == 6.0 and t[8] == 0.0
    np.testing.assert_allclose(np.diff(t), 0.75)


def test_segment_pair_check_passes_on_an_exact_pair() -> None:
    sm = make_scan_map()
    rep = t2.check_segment_pair(SPEC, make_segment(sm), sm)
    assert rep["masks_identical"] and rep["mesh_warp_residual_um"]["max"] < 1e-6
    assert rep["normal_cos"]["min"] > 0.9999 and rep["normal_cos"]["frac_positive"] == 1.0
    assert rep["normal_scale_lo_per_hi"]["median"] == pytest.approx(RATIO, rel=1e-6)
    # for a similarity with the nominal voxel ratio the audit's t' = t * v9 / v2.4 formula is exact
    assert rep["formula_vs_warp_at_t6_um"]["max"] < 1e-6
    assert rep["grid_step_um"] == pytest.approx(39.0 * SPEC.hi_um, rel=0.02)


def test_formula_deviation_reflects_a_scale_that_differs_from_the_voxel_ratio() -> None:
    sm = make_scan_map(scale=RATIO * 1.01)
    rep = t2.check_segment_pair(SPEC, make_segment(sm), sm)
    # 1 % of a 6-voxel (56 um) ray
    assert rep["formula_vs_warp_at_t6_um"]["max"] == pytest.approx(0.01 / 1.01 * 6 * SPEC.lo_um, rel=0.02)


def test_segment_pair_check_rejects_flipped_normals_shifted_meshes_and_mask_mismatch() -> None:
    sm = make_scan_map()
    seg = make_segment(sm)
    flipped = t2.SegmentPair(SPEC.scroll, "flip", seg.x_lo[:, ::-1].copy(), seg.x_hi[:, ::-1].copy()).finish(SPEC.lo_um)
    flipped.n_lo = -flipped.n_lo  # one side's normal convention reversed
    with pytest.raises(GuardError, match="normal parity"):
        t2.check_segment_pair(SPEC, flipped, sm)

    shifted = t2.SegmentPair(SPEC.scroll, "shift", seg.x_lo + np.array([0.0, 0.0, 1.0]), seg.x_hi).finish(SPEC.lo_um)
    with pytest.raises(GuardError, match="not the r2 warp"):
        t2.check_segment_pair(SPEC, shifted, sm)

    x_lo = seg.x_lo.copy()
    x_lo[3, 3] = np.nan
    with pytest.raises(GuardError, match="valid masks differ"):
        t2.check_segment_pair(SPEC, t2.SegmentPair(SPEC.scroll, "mask", x_lo, seg.x_hi).finish(SPEC.lo_um), sm)

    with pytest.raises(GuardError, match="grid shapes differ"):
        t2.check_segment_pair(SPEC, t2.SegmentPair(SPEC.scroll, "shape", seg.x_lo[:-1], seg.x_hi).finish(SPEC.lo_um), sm)


def test_reflected_registration_breaks_normal_parity() -> None:
    sm = make_scan_map(reflect=True)
    with pytest.raises(GuardError, match="normal parity"):
        t2.check_segment_pair(SPEC, make_segment(sm), sm)


def test_grid_normals_follow_the_upstream_convention() -> None:
    i, j = np.meshgrid(np.arange(5.0), np.arange(6.0), indexing="ij")
    xyz = np.stack([j, i, np.zeros_like(i)], axis=-1)  # x along columns, y along rows
    n = t2.grid_normals(xyz)
    np.testing.assert_allclose(n, np.broadcast_to([0.0, 0.0, 1.0], n.shape))  # cross(d/dcol, d/drow)


def test_bilinear_and_subdivision() -> None:
    g = np.arange(12.0).reshape(3, 4, 1)
    out = t2.bilinear(g, np.array([0.5, 2.0, 2.5, 1.0]), np.array([0.5, 3.0, 0.0, -0.1]))
    np.testing.assert_allclose(out[:2, 0], [2.5, 11.0])
    assert np.isnan(out[2:]).all()
    g[1, 1] = np.nan
    assert np.isnan(t2.bilinear(g, np.array([0.5]), np.array([0.5]))).all()
    assert t2.subdivision(191.9, 9.362, 1.0) == 20 and t2.subdivision(86.3, 9.362, 1.0) == 9
    assert t2.subdivision(191.9, 9.362, 0.0) == 1 and t2.subdivision(5.0, 9.362, 1.0) == 1


# ------------------------------------------------------------------ patch planning


def _plan(sm, seg, **kw):
    args = dict(side=128, margin=16.0, offsets=t2.ray_offsets(), pitch_vox9=1.0)
    args.update(kw)
    return t2.plan_patch(SPEC, seg, sm, (12, 12), **args)


def test_plan_patch_is_chunk_aligned_and_keeps_whole_rays_in_the_core() -> None:
    sm = make_scan_map()
    seg = make_segment(sm)
    plan = _plan(sm, seg)
    assert plan is not None and plan.n_points > 100
    assert all(o % 128 == 0 for o in plan.origin_hi_zyx)
    assert plan.rays_hi_local_zyx.shape == (plan.n_points, 17, 3)
    assert plan.rays_hi_local_zyx.min() >= 16.0 and plan.rays_hi_local_zyx.max() <= 111.0
    # exact correspondence: the hi sample of offset t is the warp of p9 + t * n9
    rays_lo = plan.p_lo_zyx[:, None, :] + t2.ray_offsets()[None, :, None] * plan.n_lo_zyx[:, None, :]
    np.testing.assert_allclose(plan.rays_lo_zyx, rays_lo, atol=1e-9)
    hi = sm.lo_to_hi(rays_lo[..., ::-1].reshape(-1, 3))[:, ::-1].reshape(rays_lo.shape)
    np.testing.assert_allclose(plan.rays_hi_local_zyx + np.array(plan.origin_hi_zyx), hi, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(plan.n_lo_zyx, axis=1), 1.0, atol=1e-9)
    # t = 0 is the surface point on both scans
    np.testing.assert_allclose(plan.rays_hi_local_zyx[:, 8] + np.array(plan.origin_hi_zyx), plan.p_hi_zyx, atol=1e-6)
    # neighbouring samples are about one lo voxel apart
    s = t2.subdivision(seg.step_um, SPEC.lo_um, 1.0)
    assert np.allclose(plan.uv * s, np.rint(plan.uv * s))


def test_ray_modes_agree_for_a_nominal_similarity_and_step_by_the_voxel_ratio() -> None:
    sm = make_scan_map()
    seg = make_segment(sm)
    a, b = _plan(sm, seg, ray_mode="warp"), _plan(sm, seg, ray_mode="formula")
    assert a.n_points == b.n_points
    np.testing.assert_allclose(a.rays_hi_local_zyx, b.rays_hi_local_zyx, atol=1e-6)
    step = np.linalg.norm(np.diff(a.rays_hi_local_zyx, axis=1), axis=-1)
    np.testing.assert_allclose(step, 0.75 * SPEC.lo_um / SPEC.hi_um, rtol=1e-6)  # t' = t * voxel_9 / voxel_2.4
    with pytest.raises(ValueError):
        _plan(sm, seg, ray_mode="nearest")


def test_vertices_only_mode_and_window_validation() -> None:
    sm = make_scan_map()
    seg = make_segment(sm)
    plan = _plan(sm, seg, pitch_vox9=0.0)
    assert plan is not None and np.allclose(plan.uv, np.rint(plan.uv)) and plan.n_points < 20
    with pytest.raises(ValueError):
        _plan(sm, seg, side=96)


def test_plan_scroll_is_seeded_distinct_and_respects_min_points() -> None:
    sm = make_scan_map()
    seg = make_segment(sm, holes=True)
    kw = dict(n_patches=4, side=128, margin=16.0, pitch_vox9=1.0, min_points=32, seed=5)
    plans, stats = t2.plan_scroll(SPEC, [seg], sm, **kw)
    again, _ = t2.plan_scroll(SPEC, [seg], sm, **kw)
    assert len(plans) == 4 and len({p.origin_hi_zyx for p in plans}) == 4
    assert [p.origin_hi_zyx for p in plans] == [p.origin_hi_zyx for p in again]
    assert all(p.n_points >= 32 for p in plans) and stats["attempts"] >= 4
    assert all(p.guard["z_hi"] == [p.origin_hi_zyx[0], p.origin_hi_zyx[0] + 127] for p in plans)
    capped, _ = t2.plan_scroll(SPEC, [seg], sm, max_points=10, **kw)
    assert all(p.n_points == 10 and p.rays_hi_local_zyx.shape == (10, 17, 3) for p in capped)
    none, stats = t2.plan_scroll(SPEC, [seg], sm, **{**kw, "min_points": 10**6})
    assert none == [] and stats["too_few_points"] == stats["attempts"]
    outside, stats = t2.plan_scroll(SPEC, [seg], sm, hi_shape=(100, 100, 100), **kw)
    assert outside == [] and stats["out_of_volume"] > 0


# ------------------------------------------------------------------ volume reader


def _fake_store(shape=(300, 256, 256), missing=((1, 1, 1),)):
    rng = np.random.default_rng(0)
    full = rng.integers(1, 255, size=tuple(-(-s // 128) * 128 for s in shape), dtype=np.uint8)
    for c in missing:
        full[tuple(slice(k * 128, (k + 1) * 128) for k in c)] = 0
    meta = {"zarr_format": 2, "shape": list(shape), "chunks": [128] * 3, "dtype": "|u1", "compressor": None, "filters": None, "order": "C", "dimension_separator": "/", "fill_value": 0}

    def fetch(url: str):
        key = url.split("/0/", 1)[1]
        if key == ".zarray":
            return json.dumps(meta).encode()
        c = tuple(int(v) for v in key.split("/"))
        if c in missing:
            return None
        return full[tuple(slice(k * 128, (k + 1) * 128) for k in c)].tobytes()

    return full, meta, fetch


def test_raw_chunk_volume_assembles_cross_chunk_reads() -> None:
    full, _, fetch = _fake_store()
    vol = t2.RawChunkVolume(SPEC.hi_url, fetch=fetch)
    assert vol.shape == (300, 256, 256)
    np.testing.assert_array_equal(vol.read((100, 60, 90), (120, 150, 100)), full[100:220, 60:210, 90:190])
    np.testing.assert_array_equal(vol.read((128, 128, 128), (128, 128, 128)), 0)  # missing chunk -> fill
    aligned = vol.read((0, 128, 0), (128, 128, 128))
    np.testing.assert_array_equal(aligned, full[0:128, 128:256, 0:128])
    before = vol.chunks_fetched
    vol.read((0, 0, 0), (128, 128, 128))
    assert vol.chunks_fetched == before + 1  # a chunk-aligned window is exactly one object
    edge = vol.read((250, 200, 200), (100, 100, 100))  # past the array end pads with fill
    np.testing.assert_array_equal(edge[:50, :56, :56], full[250:300, 200:256, 200:256])
    assert (edge[50:] == 0).all() and (edge[:, 56:] == 0).all()
    assert (vol.read((-200, 0, 0), (100, 10, 10)) == 0).all()


def test_raw_chunk_volume_refuses_compressed_arrays_and_short_chunks() -> None:
    _, meta, fetch = _fake_store()
    bad = dict(meta, compressor={"id": "blosc"})
    with pytest.raises(ValueError):
        t2.RawChunkVolume(SPEC.hi_url, fetch=lambda u: json.dumps(bad).encode())
    vol = t2.RawChunkVolume(SPEC.hi_url, fetch=lambda u: fetch(u) if u.endswith(".zarray") else b"\x01" * 10)
    with pytest.raises(ValueError):
        vol.read((0, 0, 0), (8, 8, 8))


def test_tile_valid_np_matches_upstream_semantics() -> None:
    raw = np.zeros((2, 16, 16), np.uint8)
    raw[0, 3, 9] = 5
    v = t2.tile_valid_np(raw)
    assert v[0, :8, 8:].all() and v.sum() == 64


# ------------------------------------------------------------------ teacher wrapper


def test_stos_teacher_samples_the_field_at_window_local_voxels() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("vesuvius.ink_detection.stos.model")
    from vesuvius.ink_detection.stos.model import LinearInk

    class Cfg:
        field_stride = 4
        view_side = 32

    class Field(torch.nn.Module):
        """Field value at stride-4 node k is the window-local z coordinate 4k (0 where CT is invalid)."""

        config = Cfg()

        def __init__(self) -> None:
            super().__init__()
            self.ink = LinearInk(1)
            with torch.no_grad():
                self.ink.linear.weight.fill_(1.0)
                self.ink.linear.bias.zero_()

        def forward(self, ct, valid):
            assert ct.dtype == torch.float32 and valid.dtype == torch.bool and float(ct.max()) <= 1.0
            b, d, h, w = ct.shape
            z = torch.arange(0, d, 4, dtype=torch.float32)
            return z[None, None, :, None, None].expand(b, 1, d // 4, h // 4, w // 4) * valid[:, None, ::4, ::4, ::4]

    teacher = t2.StosTeacher("unused.pt", "cpu", model=Field())
    raw = np.full((2, 32, 32, 32), 200, np.uint8)
    pts = np.array([[4.0, 10.0, 10.0], [9.5, 3.0, 20.0], [27.25, 16.0, 16.0]], dtype=np.float32)
    out = teacher.predict(raw, [pts, pts[:1]])
    np.testing.assert_allclose(out[0], pts[:, 0], atol=1e-4)
    np.testing.assert_allclose(out[1], [4.0], atol=1e-4)
    with pytest.raises(ValueError):
        t2.StosTeacher("unused.pt", "mps", model=Field())


# ------------------------------------------------------------------ CT depth check


def test_profile_shift_recovers_a_known_depth_offset_and_sign() -> None:
    dt, pad = 0.25, 12
    t_hi = np.arange(-6, 6 + 1e-9, dt)
    t_lo = np.arange(-9, 9 + 1e-9, dt)

    def sheet(t):  # asymmetric profile: sharp recto edge, soft verso edge
        return np.exp(-np.clip(t, 0, None) ** 2 / 8.0) * (t > -1.5) + 0.3 * np.exp(-(t + 4) ** 2)

    res = t2.profile_shift(sheet(t_hi), sheet(t_lo - 1.3), pad, dt)
    assert res["shift_vox9"] == pytest.approx(1.3, abs=0.1)
    assert res["ncc_best"] > 0.99 and res["ncc_best"] > res["ncc_flipped_best"] and not res["at_search_edge"]
    flipped = t2.profile_shift(sheet(-t_hi), sheet(t_lo), pad, dt)
    assert flipped["ncc_flipped_best"] > flipped["ncc_best"]  # a reversed normal is detected
    flat = t2.profile_shift(np.zeros_like(t_hi), np.zeros_like(t_lo), pad, dt)
    assert np.isnan(flat["shift_vox9"]) and flat["at_search_edge"]


# ------------------------------------------------------------------ end to end


def _args(tmp_path, **over):
    argv = ["--out-dir", str(tmp_path / "out"), "--cache-dir", "", "--scrolls", SPEC.scroll, "--patches-per-scroll", "3",
            "--min-points", "32", "--device", "cpu", "--checkpoint", str(tmp_path / "missing.pt"), "--batch-size", "2"]
    args = t2.parse_args(argv)
    for k, v in over.items():
        setattr(args, k, v)
    return args


@pytest.fixture()
def offline_scroll(monkeypatch):
    sm = make_scan_map()
    seg = make_segment(sm, h=40, w=40)

    def fake_prepare(scroll, args, cache_dir, n_segments):
        spec = t2.pair_for(scroll)
        _, reg = t2.check_registration(spec, _registration(1.0), args.max_residual_um)
        report = {"scroll": spec.scroll, "registration": reg, "segments": [t2.check_segment_pair(spec, seg, sm)]}
        return spec, sm, report, [seg]

    monkeypatch.setattr(t2, "prepare_scroll", fake_prepare)
    monkeypatch.setattr(t2.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("offline")))
    return sm, seg


def test_build_writes_guard_stamped_parquet_and_manifest(tmp_path, offline_scroll) -> None:
    sm, _ = offline_scroll
    args = _args(tmp_path)
    man = t2.build(args, teacher=ZTeacher(), volume_opener=lambda url: ArrayVolume(), lo_mask_opener=lambda url: AllOccupied())

    path = Path(man["targets"]["path"])
    assert path.name == "targets_train.parquet" and (path.parent / "manifest.json").is_file()
    md = pq.read_schema(path).metadata
    assert md[b"guard_sha"].decode() == guard_sha() and md[b"schema"] == b"tier2_distill/v1" and md[b"split"] == b"train"
    np.testing.assert_allclose(json.loads(md[b"t_offsets_vox9"]), t2.ray_offsets())

    t = pq.read_table(path)
    assert t.schema.names == ["scroll", "segment", "patch_id", "u", "v", "p9_zyx", "n9_zyx", "p24_zyx", "z_teacher_17", "n_ct_valid", "voxel9_um", "voxel_hi_um"]
    assert t.schema.field("z_teacher_17").type.list_size == 17 and t.schema.field("p9_zyx").type.list_size == 3
    n = t.num_rows
    assert n > 300 and set(t["scroll"].to_pylist()) == {SPEC.scroll}
    assert sorted(set(t["patch_id"].to_pylist())) == [0, 1, 2]
    p9 = np.asarray(t["p9_zyx"].combine_chunks().flatten()).reshape(n, 3).astype(np.float64)
    n9 = np.asarray(t["n9_zyx"].combine_chunks().flatten()).reshape(n, 3).astype(np.float64)
    p24 = np.asarray(t["p24_zyx"].combine_chunks().flatten()).reshape(n, 3).astype(np.float64)
    z = np.asarray(t["z_teacher_17"].combine_chunks().flatten()).reshape(n, 17)
    np.testing.assert_allclose(np.linalg.norm(n9, axis=1), 1.0, atol=1e-5)
    assert (np.asarray(t["n_ct_valid"]) == 17).all()
    np.testing.assert_allclose(np.asarray(t["voxel9_um"]), SPEC.lo_um, rtol=1e-6)

    # The fake teacher returns window-local z on the hi scan, so every logit must equal the hi-scan z of
    # W_lo->hi(p9 + t * n9) minus its window origin: the stored 9 um coordinates reproduce the targets.
    rays_lo = p9[:, None, :] + t2.ray_offsets()[None, :, None] * n9[:, None, :]
    hi_z = sm.lo_to_hi(rays_lo[..., ::-1].reshape(-1, 3))[:, 2].reshape(n, 17)
    origin_z = np.floor(p24[:, 0] / 128) * 128
    np.testing.assert_allclose(z, hi_z - origin_z[:, None], atol=0.02)  # float32 storage of ~6000-voxel coordinates
    assert (z >= 16).all() and (z <= 111).all()
    assert (np.diff(z, axis=1) != 0).all()  # depth-resolved, not a per-ray constant

    doc = json.loads((path.parent / "manifest.json").read_text())
    assert doc["guard_sha"] == guard_sha() and doc["split"] == "train" and doc["teacher"]["weights"] == "teacher"
    assert doc["rays"]["t_offsets_vox9"][0] == -6.0 and len(doc["rays"]["t_offsets_vox9"]) == 17
    s = doc["scrolls"][0]
    assert s["output"]["rows"] == n and s["output"]["patches_with_rows"] == 3
    assert s["output"]["hi_bytes_fetched"] == 3 * 128**3  # one chunk-sized window per patch
    assert s["registration"]["holdout_bend"]["worst_um"] < 15.0
    assert doc["output_verification"] == {"scrolls": [SPEC.scroll], "rows": n}


def test_build_skips_masked_windows_and_uses_spare_candidates(tmp_path, offline_scroll) -> None:
    class HalfEmpty(ArrayVolume):
        calls = 0

        def read(self, origin, shape):
            HalfEmpty.calls += 1
            out = super().read(origin, shape)
            return np.zeros_like(out) if HalfEmpty.calls == 1 else out

    man = t2.build(_args(tmp_path, patches_per_scroll=2, io_workers=1), teacher=ZTeacher(), volume_opener=lambda url: HalfEmpty(), lo_mask_opener=lambda url: AllOccupied())
    out = man["scrolls"][0]["output"]
    assert out["patches_with_rows"] == 2 and out["windows_read"] == 3


def test_build_drops_rays_where_the_lift9_scan_is_masked(tmp_path, offline_scroll) -> None:
    class HalfMasked:
        def occupied(self, zyx):
            return np.asarray(zyx)[..., 2] > 1214.0  # lo-scan x threshold cutting through the sheet

    man = t2.build(_args(tmp_path), teacher=ZTeacher(), volume_opener=lambda url: ArrayVolume(), lo_mask_opener=lambda url: HalfMasked())
    out = man["scrolls"][0]["output"]
    t = pq.read_table(man["targets"]["path"])
    p9 = np.asarray(t["p9_zyx"].combine_chunks().flatten()).reshape(-1, 3)
    assert out["rays_dropped"]["lo_ct_masked"] > 0 and out["rays_dropped"]["hi_ct_masked"] == 0
    assert t.num_rows > 0 and (p9[:, 2] > 1214.0 - 6.0).all()


def test_coarse_occupancy_reads_level3_blocks() -> None:
    l3 = np.zeros((128, 128, 128), np.uint8)
    l3[10:20, :, :] = 9
    meta = {"zarr_format": 2, "shape": [100, 100, 100], "chunks": [128] * 3, "dtype": "|u1", "compressor": None, "filters": None, "order": "C", "dimension_separator": "/", "fill_value": 0}
    seen = []

    def fetch(url: str):
        seen.append(url)
        assert "/3/" in url
        return json.dumps(meta).encode() if url.endswith(".zarray") else l3.tobytes()

    occ = t2.CoarseOccupancy(SPEC.lo_url, fetch=fetch)
    pts = np.array([[80.0, 5.0, 5.0], [159.4, 400.0, 3.0], [159.6, 5.0, 5.0], [79.4, 5.0, 5.0], [-3.0, 5.0, 5.0], [100.0, 5.0, 900.0]])
    np.testing.assert_array_equal(occ.occupied(pts), [True, True, False, False, False, False])
    assert occ.occupied(pts.reshape(2, 3, 3)).shape == (2, 3)
    occ.occupied(pts)
    assert len(seen) == 2  # .zarray + one chunk, memoised


def test_build_refuses_guard_violations_and_bad_logits(tmp_path, offline_scroll, monkeypatch) -> None:
    class NanTeacher(ZTeacher):
        def predict(self, raw, pts):
            return [np.full(len(p), np.nan, np.float32) for p in pts]

    with pytest.raises(RuntimeError, match="non-finite"):
        t2.build(_args(tmp_path), teacher=NanTeacher(), volume_opener=lambda url: ArrayVolume(), lo_mask_opener=lambda url: AllOccupied())

    def deny(*a, **k):
        raise GuardError("reserved z third")

    monkeypatch.setattr(t2, "check_z_range", deny)
    with pytest.raises(GuardError):
        t2.build(_args(tmp_path), teacher=ZTeacher(), volume_opener=lambda url: ArrayVolume(), lo_mask_opener=lambda url: AllOccupied())
    assert not (tmp_path / "out" / "targets_train.parquet").exists()


def test_verify_targets_rejects_stale_guard_sha_and_foreign_scrolls(tmp_path, offline_scroll) -> None:
    man = t2.build(_args(tmp_path), teacher=ZTeacher(), volume_opener=lambda url: ArrayVolume(), lo_mask_opener=lambda url: AllOccupied())
    path = Path(man["targets"]["path"])
    t = pq.read_table(path)

    stale = tmp_path / "stale.parquet"
    pq.write_table(t.replace_schema_metadata({**t.schema.metadata, b"guard_sha": b"deadbeef"}), stale)
    with pytest.raises(GuardError):
        t2.verify_targets(stale)

    import pyarrow as pa

    foreign = tmp_path / "foreign.parquet"
    col = pa.array(["PHerc0841"] * t.num_rows, pa.string())
    pq.write_table(t.set_column(0, "scroll", col), foreign)
    with pytest.raises(GuardError):
        t2.verify_targets(foreign)


def test_cli_validation() -> None:
    for bad in (["--window", "96"], ["--device", "mps"], ["--edge-margin", "2"], ["--edge-margin", "64"]):
        with pytest.raises(SystemExit):
            t2.parse_args(bad)
    args = t2.parse_args([])
    assert args.scrolls == ["PHerc0139", "PHerc0009B", "PHerc0500P2"] and args.patches_per_scroll == 200
    assert args.window == 128 and args.ray_mode == "warp" and args.max_residual_um == 15.0
