"""Offline tests for scripts/build_tier1_replay.py (Tier-1 synthetic 9 um replay)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.ndimage import gaussian_filter

from linc_vesuvius.guard import GuardError, guard_sha

_SPEC = importlib.util.spec_from_file_location(
    "build_tier1_replay", Path(__file__).resolve().parents[1] / "scripts" / "build_tier1_replay.py"
)
t1 = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = t1  # dataclasses resolve annotations through sys.modules
_SPEC.loader.exec_module(t1)


# ------------------------------------------------------------------ coordinates


def test_l2_formula_matches_block_mean_centroid() -> None:
    # A sub-voxel Gaussian blob at level 0; its level-2 (4^3 box mean) intensity centroid is (c - 1.5) / 4.
    n0 = 96
    c = np.array([41.3, 37.8, 50.1])
    g = np.indices((n0, n0, n0)).astype(np.float64)
    blob = np.exp(-sum((g[i] - c[i]) ** 2 for i in range(3)) / (2 * 3.0**2))
    l2 = blob.reshape(n0 // 4, 4, n0 // 4, 4, n0 // 4, 4).mean(axis=(1, 3, 5))
    j = np.indices(l2.shape).astype(np.float64)
    centroid = np.array([(j[i] * l2).sum() / l2.sum() for i in range(3)])
    np.testing.assert_allclose(centroid, t1.l0_to_l2(c), atol=1e-4)  # sampled-Gaussian discretisation ~1e-6
    assert np.abs(centroid - c / 4.0).min() > 0.3  # the naive p/4 (OME scale-only) reading is 0.375 off
    np.testing.assert_allclose(t1.l2_to_l0(t1.l0_to_l2(c)), c)
    # integer level-0 voxels 4j..4j+3 all round to level-2 voxel j
    p = np.arange(4 * 7, 4 * 7 + 4, dtype=np.float64)
    assert set(np.rint(t1.l0_to_l2(p)).astype(int).tolist()) == {7}


def test_pyramid_shapes_match_open_data_volumes() -> None:
    assert t1.pyramid_shape((76953, 26511, 26511), 2) == (19239, 6628, 6628)  # PHerc0139 2.399 um
    assert t1.pyramid_shape((37076, 15229, 15229), 2) == (9269, 3808, 3808)  # PHerc1667
    assert t1.pyramid_shape((28096, 18209, 18209), 2) == (7024, 4553, 4553)  # PHerc0500P2
    assert t1.pyramid_shape((20974, 6621, 6621), 1) == (10487, 3311, 3311)


def test_l2_convention_stats_detects_true_and_shifted_pyramids() -> None:
    rng = np.random.default_rng(0)
    n, pad = 8, 4
    raw = gaussian_filter(rng.normal(size=(4 * n + 2 * pad + 4,) * 3), 1.5)
    a0 = np.clip(raw * 400 + 120, 1, 255).round().astype(np.uint8)
    core = a0[pad : pad + 4 * n, pad : pad + 4 * n, pad : pad + 4 * n]
    a1 = t1.round_half_even_box_mean(core, 2).astype(np.uint8)
    a2 = t1.round_half_even_box_mean(a1, 2).astype(np.uint8)
    st = t1.l2_convention_stats(a0[: 4 * n + 2 * pad, : 4 * n + 2 * pad, : 4 * n + 2 * pad], a1, a2, pad=pad)
    assert st["best_shift_l0"] == [0, 0, 0]
    assert st["l1_exact_frac"] == 1.0 and st["l2_exact_frac"] == 1.0
    # a pyramid built from level 0 shifted by one voxel along z is detected
    shifted = a0[pad + 1 : pad + 1 + 4 * n, pad : pad + 4 * n, pad : pad + 4 * n]
    a2s = t1.round_half_even_box_mean(t1.round_half_even_box_mean(shifted, 2), 2).astype(np.uint8)
    st2 = t1.l2_convention_stats(a0[: 4 * n + 2 * pad, : 4 * n + 2 * pad, : 4 * n + 2 * pad], a1, a2s, pad=pad)
    assert st2["best_shift_l0"] == [1, 0, 0]


def test_voxel_um_from_url() -> None:
    assert t1.voxel_um_from_url("s3://x/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr") == 2.399
    assert t1.voxel_um_from_url(t1.PSD_NATIVE_VOLUME) == 9.362
    with pytest.raises(ValueError):
        t1.voxel_um_from_url("https://example/volume.zarr")


# ------------------------------------------------------------------ guard


def test_split_allowlist_and_fail_closed() -> None:
    for s in ("PHerc1667", "PHerc0139", "PHercParis4", "PHerc0009B", "PHerc0500P2", "0139", "pherc0009b"):
        assert t1.split_for_scroll(s) == "train"
    assert t1.split_for_scroll("PHerc0814") == "val"
    assert t1.split_for_scroll("PHerc0841") is None
    assert t1.split_for_scroll("PHerc. 0841") is None
    for bad in ("PHerc0125", "PHerc0343P", "PHerc0172", "PHerc9999", ""):
        with pytest.raises(GuardError):
            t1.split_for_scroll(bad)


def test_guard_points_fail_closed() -> None:
    pts = np.array([[10.0, 10.0, 10.0], [11.0, 12.0, 13.0], [500.0, 20.0, 30.0]], np.float32)
    kw = dict(voxel_um_l0=2.399, shape_l0=(4000, 400, 400), shape_l2=t1.pyramid_shape((4000, 400, 400), 2))
    rec = t1.guard_points("PHerc0139", "train", pts, np.array([2, 1]), **kw)
    assert rec["status"] == "pass" and rec["points_checked"] == 3 and rec["rows_checked"] == 2
    with pytest.raises(GuardError):
        t1.guard_points("PHerc0139", "train", pts + np.array([1000.0, 0, 0], np.float32), np.array([2, 1]), **kw)
    with pytest.raises(GuardError):
        bad = pts.copy()
        bad[0, 1] = np.nan
        t1.guard_points("PHerc0139", "train", bad, np.array([2, 1]), **kw)
    with pytest.raises(GuardError):
        t1.guard_points("PHerc0841", "val", pts, np.array([2, 1]), **kw)
    with pytest.raises(GuardError):
        t1.guard_points("PHerc0139", "eval0841", pts, np.array([2, 1]), **kw)
    with pytest.raises(GuardError):
        t1.guard_points("PHerc0139", "train", pts, np.array([1, 1]), **kw)


# ------------------------------------------------------------------ label conversion


def test_dedup_rows_centroid_and_order() -> None:
    # row 0: voxel A (8 pts), voxel B (1 pt), back to A; row 1: 2 pts in voxel A (kept, different row)
    a = np.array([[40.0 + i % 2, 41.0 + (i // 2) % 2, 42.0 + (i // 4) % 2] for i in range(8)])
    b = np.array([[60.0, 41.0, 42.0]])
    row0 = np.concatenate([a[:4], b, a[4:]])
    row1 = a[:2]
    pts, counts = t1.dedup_rows_to_l2(np.concatenate([row0, row1]).astype(np.float32), np.array([9, 2]))
    assert counts.tolist() == [2, 1]
    np.testing.assert_allclose(pts[0], t1.l0_to_l2(a.mean(0)), atol=1e-6)  # centroid of voxel A members
    np.testing.assert_allclose(pts[1], t1.l0_to_l2(b[0]), atol=1e-6)  # first-occurrence order: A then B
    np.testing.assert_allclose(pts[2], t1.l0_to_l2(a[:2].mean(0)), atol=1e-6)
    assert np.array_equal(np.rint(pts[:2]).astype(int), np.rint(t1.l0_to_l2(np.stack([a[0], b[0]]))).astype(int))


def test_drop_contested_only_on_polarity_conflict() -> None:
    pts = np.array(
        [[10.0, 10, 10], [20.0, 20, 20], [10.2, 9.9, 10.1], [30.0, 30, 30], [20.1, 20, 20], [40.0, 40, 40]],
        np.float32,
    )
    counts = np.array([2, 2, 1, 1])  # rows: ink, no_ink, verso, verso_fibre
    ink = np.array([True, False, False, False])
    out, new_counts, info = t1.drop_contested_voxels(pts, counts, ink)
    # voxel (10,10,10) holds ink + no_ink -> dropped from both rows; (20,20,20) ink + verso -> dropped
    assert info == {"contested_voxels": 2, "dropped_points": 4}
    assert new_counts.tolist() == [0, 1, 0, 1]
    np.testing.assert_array_equal(out, np.array([[30.0, 30, 30], [40.0, 40, 40]], np.float32))
    # verso next to verso_fibre is not a polarity conflict
    _, c2, info2 = t1.drop_contested_voxels(pts[:2], np.array([1, 1]), np.array([False, False]))
    assert info2["contested_voxels"] == 0 and c2.tolist() == [1, 1]


def _fake_volume(scroll: str, shape_l0=(80000, 30000, 30000), voxel_um=2.399) -> object:
    return t1.VolumeInfo(
        scroll=scroll,
        url=f"https://example.invalid/{scroll}/volumes/x-{voxel_um}um-0.2m-78keV-masked.zarr",
        voxel_um_l0=voxel_um,
        shape_l0=shape_l0,
        shape_l2=t1.pyramid_shape(shape_l0, 2),
        placement_l2={"scale": [4.0] * 3, "offset": [1.5] * 3},
        convention=None,
    )


def _write_fake_upstream(path: Path, rows: list[tuple[str, str, bool, np.ndarray]]) -> None:
    pt = pa.list_(pa.field("element", pa.list_(pa.field("element", pa.float32()), 3)))
    pq.write_table(
        pa.table(
            {
                "scroll": [r[0] for r in rows],
                "scribble_id": [f"scribble:{i:05d}" for i in range(len(rows))],
                "label": [r[1] for r in rows],
                "grown": [r[2] for r in rows],
                "parent_id": [None] * len(rows),
                "points_zyx": pa.array([r[3].astype(np.float32).tolist() for r in rows], type=pt),
            }
        ),
        path,
        compression="zstd",
    )


def _polyline(start, n=40, step=(0.0, 1.0, 0.5)) -> np.ndarray:
    return np.asarray(start, np.float64) + np.arange(n)[:, None] * np.asarray(step)


def test_end_to_end_build_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        ("PHerc0139", "ink", False, _polyline((12000, 13000, 13000))),
        ("PHerc0139", "no_ink", False, _polyline((12000, 13100, 13000))),
        ("PHerc0139", "verso", True, _polyline((12040, 13000, 13000))),
        ("PHerc0139", "verso_fibre", False, _polyline((12080, 13000, 13000))),
        ("PHerc0139", "air", False, _polyline((12120, 13000, 13000))),
        ("PHerc1667", "ink", False, _polyline((15000, 7000, 7000))),
        ("PHerc1667", "no_ink", True, _polyline((15000, 7100, 7000))),
        ("PHerc0814", "ink", False, _polyline((10000, 12000, 12000))),
        ("PHerc0814", "no_ink", False, _polyline((10000, 12100, 12000))),
        ("PHerc0841", "ink", False, _polyline((9000, 9000, 9000))),
        ("PHerc0841", "no_ink", False, _polyline((9000, 9100, 9000))),
    ]
    up = tmp_path / "up"
    up.mkdir()
    _write_fake_upstream(up / "stos_ink_labels.parquet", rows)
    man = [
        {"name": s, "scroll": s, "volume": f"https://example.invalid/{s}/volumes/x-2.399um-0.2m-78keV-masked.zarr", "weight": w}
        for s, w in (("PHerc1667", 0.44), ("PHerc0139", 0.4), ("PHercParis4", 0.08), ("PHerc0814", 0.04), ("PHerc0009B", 0.02), ("PHerc0500P2", 0.02))
    ]
    (up / "manifest.json").write_text(json.dumps(man))
    files = {
        n: {"path": str(up / n), "size": (up / n).stat().st_size, "sha256": "x", "url": "u", "pinned": None}
        for n in ("stos_ink_labels.parquet", "manifest.json")
    }
    monkeypatch.setattr(t1, "fetch_upstream", lambda *a, **k: files)
    monkeypatch.setattr(t1, "probe_upstream_tree", lambda *a, **k: None)
    monkeypatch.setattr(t1, "inspect_volume", lambda scroll, url, cache_dir, verify_center_l0=None: _fake_volume(scroll))

    out = tmp_path / "out"
    args = t1.parse_args(["--out-dir", str(out), "--upstream-dir", str(up), "--skip-psd", "--cache-dir", "", "--no-verify-convention", "--batch-rows", "3"])
    m = t1.build(args)

    assert [e["scroll"] for e in m["scrolls"]] == ["PHerc0139", "PHerc1667"]
    assert [e["scroll"] for e in m["val_scrolls"]] == ["PHerc0814"]
    assert m["excluded_scrolls"]["PHerc0841"]["rows"] == 2
    assert all(e["resolution"] == 2 and e["split"] == "train" for e in m["scrolls"])
    assert abs(sum(e["weight"] for e in m["scrolls"]) - 1.0) < 1e-9
    assert m["guard_sha"] == guard_sha()

    train = pq.read_table(m["labels_train"]["path"])
    val = pq.read_table(m["labels_val"]["path"])
    assert set(train["scroll"].to_pylist()) == {"PHerc0139", "PHerc1667"}
    assert set(val["scroll"].to_pylist()) == {"PHerc0814"}
    assert "PHerc0841" not in set(train["scroll"].to_pylist()) | set(val["scroll"].to_pylist())
    assert set(train.filter(pa.compute.equal(train["scroll"], "PHerc0139"))["label"].to_pylist()) == set(t1.CATEGORIES)
    assert pq.ParquetFile(m["labels_train"]["path"]).metadata.row_group(0).column(0).compression == "ZSTD"
    # coordinates are level 2: the first ink polyline starts at (p_L0 - 1.5) / 4
    first = np.array(train["points_zyx"][0].as_py()[0])
    start_l2 = t1.l0_to_l2(np.array([12000, 13000.0, 13000.0]))
    assert np.array_equal(np.rint(first), np.rint(start_l2)) and np.abs(first - start_l2).max() <= 0.5
    # 40 level-0 points 1 voxel apart in y collapse to ~10 level-2 points
    assert 9 <= len(train["points_zyx"][0].as_py()) <= 12

    # upstream stos loaders accept the outputs unchanged
    stos = pytest.importorskip("vesuvius.ink_detection.stos.data")
    specs = stos.load_manifest(m["_path"])
    assert [s.scroll for s in specs] == ["PHerc0139", "PHerc1667"] and all(int(s.resolution) == 2 for s in specs)
    ls = stos.load_labels(m["labels_train"]["path"], "PHerc0139", tube_radius=0.0)
    assert set(ls.category_N.tolist()) == set(range(5))
    assert ls.points_zyx_N3.max() < 20000 / 4


def test_build_fails_closed_on_unlisted_scroll(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    up = tmp_path / "up"
    up.mkdir()
    _write_fake_upstream(
        up / "stos_ink_labels.parquet",
        [("PHerc0139", "ink", False, _polyline((12000, 13000, 13000))), ("PHerc0343P", "ink", False, _polyline((5, 5, 5)))],
    )
    man = [{"scroll": s, "volume": f"https://e/{s}/x-2.399um-a.zarr"} for s in (*t1.TRAIN_SCROLLS, *t1.VAL_SCROLLS)]
    (up / "manifest.json").write_text(json.dumps(man))
    files = {n: {"path": str(up / n)} for n in ("stos_ink_labels.parquet", "manifest.json")}
    monkeypatch.setattr(t1, "fetch_upstream", lambda *a, **k: files)
    monkeypatch.setattr(t1, "probe_upstream_tree", lambda *a, **k: None)
    monkeypatch.setattr(t1, "inspect_volume", lambda scroll, url, cache_dir, verify_center_l0=None: _fake_volume(scroll))
    with pytest.raises(GuardError, match="allowlist"):
        t1.build(t1.parse_args(["--out-dir", str(tmp_path / "o"), "--skip-psd", "--cache-dir", "", "--no-verify-convention"]))


def test_val_scroll_can_never_be_written_as_train(tmp_path: Path) -> None:
    pts = np.array([[1.0, 2.0, 3.0]], np.float32)
    meta = {"scribble_id": ["a"], "label": ["ink"], "grown": [False], "parent_id": [None]}
    with pytest.raises(GuardError, match="disagrees"):
        t1.convert_scroll("PHerc0814", "train", meta, [pts], _fake_volume("PHerc0814"), batch_points=100)
    # even a val table written to the train path is caught when the outputs are re-verified
    res = t1.convert_scroll("PHerc0814", "val", meta, [pts], _fake_volume("PHerc0814"), batch_points=100)
    p = tmp_path / "bad.parquet"
    t1.write_labels(p, [res], {"guard_sha": guard_sha()})
    with pytest.raises(GuardError):
        t1.verify_outputs(p, None)


def test_fetch_upstream_pins_hashes_offline(tmp_path: Path) -> None:
    for name in ("manifest.json", "README.md", "stos_ink_labels.parquet"):
        (tmp_path / name).write_bytes(name.encode())
    sums = "".join(f"{hashlib.sha256(n.encode()).hexdigest()}  {n}\n" for n in ("manifest.json", "README.md", "stos_ink_labels.parquet"))
    (tmp_path / "SHA256SUMS").write_text(sums)
    with pytest.raises(GuardError, match="changed"):
        t1.fetch_upstream(tmp_path, offline=True, allow_update=False)
    rec = t1.fetch_upstream(tmp_path, offline=True, allow_update=True)
    assert rec["manifest.json"]["sha256"] == hashlib.sha256(b"manifest.json").hexdigest()
    (tmp_path / "README.md").write_bytes(b"tampered")
    with pytest.raises(FileNotFoundError):
        t1.fetch_upstream(tmp_path, offline=True, allow_update=True)


# ------------------------------------------------------------------ PSD calibration


def _field(rng, sigma, n=128, amp=260.0, offset=110.0):
    return gaussian_filter(rng.normal(size=(n, n, n)), sigma, mode="wrap") * amp + offset


def test_psd_white_noise_is_flat_at_variance() -> None:
    rng = np.random.default_rng(1)
    k, p = t1.radial_psd(rng.normal(0, 3.0, size=(64, 64, 64)))
    sel = k > 0.05
    assert abs(np.median(p[sel]) / 9.0 - 1.0) < 0.1


def test_psd_calibration_recovers_synthetic_blur_and_noise() -> None:
    rng = np.random.default_rng(7)
    base, sig_true, gain, noise = 1.2, 1.0, 1.3, 3.0
    l2 = [_field(rng, base) + rng.normal(0, 0.5, (128,) * 3) for _ in range(6)]
    nat = [
        t1.central(gain * (_field(rng, math_hypot(base, sig_true)) - 110) + 110, 64) + rng.normal(0, noise, (64,) * 3)
        for _ in range(6)
    ]
    cal = t1.calibrate_psd(nat, l2, v_nat=9.5, v_l2=9.5, crop=64, n_boot=30, seed=0)
    fit = cal["fit"]
    assert abs(fit["sigma_l2_vox"] - sig_true) < 0.15, fit["sigma_l2_vox"]
    assert abs(fit["noise_std_l2_uint8"] - noise / gain) < 0.35 * noise / gain, fit["noise_std_l2_uint8"]
    assert abs(fit["amplitude_gain"] - gain) < 0.15
    lo, _, hi = cal["bootstrap"]["sigma_um_ci95_median"]
    assert lo <= fit["sigma_um"] <= hi
    cl = cal["closed_loop"]
    assert cl["residual_after_blur_noise"]["rms_ln"] < 0.5 * cl["residual_before"]["rms_ln"]


def math_hypot(a: float, b: float) -> float:
    return float(np.hypot(a, b))


def test_select_crops_rejects_masked_and_ranks_papyrus() -> None:
    rng = np.random.default_rng(3)
    dense = np.clip(rng.normal(150, 20, (128,) * 3), 1, 255).astype(np.uint8)
    sparse = np.clip(rng.normal(60, 10, (128,) * 3), 1, 255).astype(np.uint8)
    sparse[::3] = 160
    masked = dense.copy()
    masked[60:70] = 0
    chosen, info = t1.select_crops([sparse, masked, dense], 64, 2, 0.2)
    assert 1 not in chosen and chosen[0] == 2
    assert info["candidates"] == 3


def test_otsu_threshold_splits_bimodal() -> None:
    v = np.concatenate([np.full(1000, 40, np.uint8), np.full(1000, 200, np.uint8)])
    assert 40 < t1.otsu_threshold(v) < 200


def test_papyrus_match_target_picks_common_content() -> None:
    assert t1.papyrus_match_target([0.1, 0.2, 0.3, 0.5], [0.4, 0.6, 0.7, 0.9]) == pytest.approx(0.45)
    assert t1.papyrus_match_target([0.1, 0.15], [0.6, 0.7]) == pytest.approx(0.3875)  # disjoint: mean of medians
    assert t1.papyrus_match_target([0.2, 0.3], []) is None
    rng = np.random.default_rng(5)
    chunks = []
    for frac in (0.9, 0.5, 0.3, 0.1):
        a = np.full((128,) * 3, 40, np.uint8) + rng.integers(0, 3, (128,) * 3, dtype=np.uint8)
        a[: int(128 * frac)] = 180
        chunks.append(a)
    chosen, info = t1.select_crops(chunks, 64, 1, 0.05, target=0.5)
    assert chosen == [1] and info["target_papyrus_frac"] == 0.5


def test_streaming_matches_in_memory_conversion(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    rows = []
    for i in range(9):
        lab = t1.CATEGORIES[i % 5]
        n = int(rng.integers(5, 400))
        rows.append(("PHerc0139", lab, bool(i % 3 == 0), rng.uniform([4000, 4000, 4000], [4200, 4200, 4200], size=(n, 3))))
    rows.append(("PHerc0841", "ink", False, _polyline((9000, 9000, 9000))))
    path = tmp_path / "u.parquet"
    _write_fake_upstream(path, rows)
    vol = _fake_volume("PHerc0139")
    acc, dropped, n_rows = t1.stream_convert_upstream(path, lambda cid: vol, max_rows_per_scroll=None, batch_rows=2)
    assert dropped == {"PHerc0841": 1} and n_rows == 10 and set(acc) == {"PHerc0139"}
    a = acc["PHerc0139"]
    streamed = t1.finalize_scroll(
        "PHerc0139", "train", a.meta, np.concatenate(a.counts_l0), np.concatenate(a.pts), np.concatenate(a.cnts), vol
    )
    tab = pq.read_table(path)
    keep = [i for i, r in enumerate(rows) if r[0] == "PHerc0139"]
    meta = {c: [tab[c].to_pylist()[i] for i in keep] for c in t1.META_COLUMNS}
    direct = t1.convert_scroll(
        "PHerc0139", "train", meta, [rows[i][3].astype(np.float32) for i in keep], vol, batch_points=1000
    )
    assert streamed.table.equals(direct.table)
    assert streamed.stats == direct.stats
