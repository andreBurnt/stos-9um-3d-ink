"""Offline tests for scripts/bootstrap_compare.py (paired spatial-block bootstrap of two --save-preds files).

The fast path scores each bootstrap replicate from block-pair counts (m^T C m). These tests check it against
brute-force Mann-Whitney AUCs on the explicitly resampled data set, check the full-sample values against
eval_pherc0841's own formulas and writer, and check every fail-closed path. Synthetic data, CPU, a few seconds.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "bootstrap_compare", Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_compare.py"
)
bc = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = bc  # dataclasses resolve annotations through sys.modules
_SPEC.loader.exec_module(bc)

SEGS = ("seg-a", "seg-b", "seg-c")


# ------------------------------------------------------------------ synthetic --save-preds files


def _segment(rng: np.random.Generator, n_blocks: int = 30, per_block: int = 25, block_sd: float = 0.8,
             ties: bool = False) -> dict[str, np.ndarray]:
    """Points grouped in 3D blocks; ink and scores both carry a per-block random effect (spatial correlation)."""
    blk = np.repeat(np.arange(n_blocks), per_block)
    n = len(blk)
    ink = rng.random(n) < np.clip(0.3 + 0.2 * rng.normal(size=n_blocks)[blk], 0.05, 0.95)
    ink[:2], ink[-2:] = True, False
    pt = 0.6 * ink + block_sd * rng.normal(size=n_blocks)[blk] + rng.normal(size=n)
    bm = pt + np.abs(rng.normal(0.3, 0.3, size=n))
    if ties:
        pt, bm = np.round(pt, 1), np.round(bm, 1)
    zyx = np.stack([np.arange(n_blocks) // 9, (np.arange(n_blocks) // 3) % 3, np.arange(n_blocks) % 3], 1)
    return {
        "point_logits": pt.astype(np.float64),
        "band_max_logits": bm.astype(np.float64),
        "labels": ink,
        "block_ids": 2 * blk + 1,  # sparse ids, as after the evaluator drops points
        "mesh_yx": np.stack([np.arange(n) // 50, np.arange(n) % 50], 1).astype(np.int64),
        "block_zyx": np.repeat(zyx, 2, axis=0).astype(np.int64),
    }


def _write(path: Path, segs: dict[str, dict[str, np.ndarray]], meta: dict | None = None,
           drop: tuple[str, ...] = ()) -> Path:
    """Same layout as linc_vesuvius.eval_pherc0841.write_preds_npz (pinned by test_evaluator_writer_contract)."""
    arrays = {
        "segments": np.asarray(list(segs), dtype=np.str_),
        "meta": np.asarray(json.dumps({"format": bc.PREDS_FORMAT, "checkpoint": "x.pt", **(meta or {})})),
    }
    for name, arrs in segs.items():
        arrays.update({f"{name}/{k}": v for k, v in arrs.items() if f"{name}/{k}" not in drop and k not in drop})
    np.savez(path, **arrays)
    return path


def _pair(tmp_path: Path, effect: float = 0.0, seed: int = 0, **kw) -> tuple[Path, Path]:
    """Baseline and a candidate that adds `effect` to the ink points' logits (plus fresh noise)."""
    rng = np.random.default_rng(seed)
    base = {s: _segment(rng, **kw) for s in SEGS}
    cand = {}
    for s, a in base.items():
        noise = 0.3 * rng.normal(size=len(a["labels"]))
        lift = effect * a["labels"] + noise
        cand[s] = {**a, "point_logits": a["point_logits"] + lift, "band_max_logits": a["band_max_logits"] + lift}
    return _write(tmp_path / "base.npz", base), _write(tmp_path / "cand.npz", cand)


# ------------------------------------------------------------------ brute-force references


def _auc_ref(s: np.ndarray, y: np.ndarray) -> float:
    d = s[y][:, None] - s[~y][None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def _metrics_ref(pt, bm, y, g) -> dict[str, float]:
    """eval_pherc0841's four AUCs from their definitions (group ids g, one id per block instance)."""
    num = den = 0.0
    for k in np.unique(g):
        m = g == k
        if y[m].any() and (~y[m]).any():
            w = float(y[m].sum() * (~y[m]).sum())
            num, den = num + w * _auc_ref(bm[m], y[m]), den + w
    means = {k: bm[g == k].mean() for k in np.unique(g)}
    g_mean = np.array([means[k] for k in g])
    return {"point_auc": _auc_ref(pt, y), "band_max_auc": _auc_ref(bm, y),
            "within_core_band_auc": num / den, "between_core_band_auc": _auc_ref(g_mean, y)}


# ------------------------------------------------------------------ the math


@pytest.mark.parametrize("ties", [False, True])
def test_full_sample_matches_brute_force_auc_definitions(ties):
    seg_arrays = _segment(np.random.default_rng(1), n_blocks=12, per_block=20, ties=ties)
    seg = bc.Segment("s", seg_arrays["point_logits"], seg_arrays["band_max_logits"], seg_arrays["labels"],
                     seg_arrays["block_ids"], None, None)
    _, blk = np.unique(seg.block_ids, return_inverse=True)
    stats = bc.block_stats(seg, blk.ravel(), 12)
    want = _metrics_ref(seg.point_logits, seg.band_max_logits, seg.labels, seg.block_ids)
    for m in bc.METRICS:
        assert stats.aucs(m, np.ones((1, 12)))[0] == pytest.approx(want[m], abs=1e-12), m


@pytest.mark.parametrize("ties", [False, True])
def test_each_replicate_equals_the_explicitly_resampled_data_set(ties):
    """m^T C m on block multiplicities == the four AUCs of the concatenated drawn blocks (copies kept distinct)."""
    rng = np.random.default_rng(2)
    a = _segment(rng, n_blocks=10, per_block=15, ties=ties)
    seg = bc.Segment("s", a["point_logits"], a["band_max_logits"], a["labels"], a["block_ids"], None, None)
    _, blk = np.unique(seg.block_ids, return_inverse=True)
    blk = blk.ravel()
    stats = bc.block_stats(seg, blk, 10)
    mult = bc._multiplicities(rng, 6, 10)
    assert (mult.sum(axis=1) == 10).all() and (mult == 0).any()
    for r in range(len(mult)):
        idx, grp = [], []
        for b in range(10):
            for copy in range(int(mult[r, b])):
                members = np.flatnonzero(blk == b)
                idx.append(members)
                grp.append(np.full(len(members), 100 * b + copy))  # each drawn copy is its own block
        idx, grp = np.concatenate(idx), np.concatenate(grp)
        want = _metrics_ref(seg.point_logits[idx], seg.band_max_logits[idx], seg.labels[idx], grp)
        for m in bc.METRICS:
            assert stats.aucs(m, mult[r : r + 1])[0] == pytest.approx(want[m], abs=1e-12), (r, m)


def test_multiplicities_are_seeded_uniform_draws():
    m1 = bc._multiplicities(np.random.default_rng(7), 4000, 5)
    m2 = bc._multiplicities(np.random.default_rng(7), 4000, 5)
    np.testing.assert_array_equal(m1, m2)
    assert (m1.sum(axis=1) == 5).all()
    np.testing.assert_allclose(m1.mean(axis=0), 1.0, atol=0.05)


# ------------------------------------------------------------------ the comparison


def test_identical_files_give_zero_delta_and_p_one(tmp_path):
    base, _ = _pair(tmp_path)
    rep = bc.compare(bc.load_preds(base), bc.load_preds(base), n_boot=500, seed=0)
    for scope in [*rep["segments"].values(), rep["macro_mean"]]:
        for m in bc.METRICS:
            r = scope["metrics"][m]
            assert r["delta"] == 0.0 and r["ci_lo"] == 0.0 and r["ci_hi"] == 0.0
            assert r["p_delta_le_0"] == 1.0 and r["n_valid"] == 500 and r["base"] == r["cand"]


def test_better_candidate_has_positive_ci_and_small_p(tmp_path):
    base, cand = _pair(tmp_path, effect=0.8)
    rep = bc.compare(bc.load_preds(base), bc.load_preds(cand))
    assert rep["n_boot"] == 2000 and rep["seed"] == 0  # the defaults
    for m in ("point_auc", "band_max_auc", "within_core_band_auc"):
        r = rep["macro_mean"]["metrics"][m]
        assert r["delta"] > 0 and r["ci_lo"] > 0 and r["p_delta_le_0"] < 0.01, (m, r)
        assert r["ci_lo"] <= r["delta"] <= r["ci_hi"]
    worse = bc.compare(bc.load_preds(cand), bc.load_preds(base), n_boot=500)
    assert worse["macro_mean"]["metrics"]["point_auc"]["p_delta_le_0"] > 0.99


def test_macro_mean_is_the_mean_of_segments(tmp_path):
    base, cand = _pair(tmp_path, effect=0.3)
    rep = bc.compare(bc.load_preds(base), bc.load_preds(cand), n_boot=200)
    for m in bc.METRICS:
        for k in ("base", "cand", "delta"):
            want = np.mean([s["metrics"][m][k] for s in rep["segments"].values()])
            assert rep["macro_mean"]["metrics"][m][k] == pytest.approx(want, abs=1e-15)
    assert rep["macro_mean"]["segments"] == 3 and list(rep["segments"]) == list(SEGS)


def test_block_resampling_widens_the_ci_under_spatial_correlation(tmp_path):
    """Treating correlated points as independent (one block per point) understates the uncertainty."""
    rng = np.random.default_rng(3)
    base, cand = {}, {}
    for s in SEGS:
        a = _segment(rng, n_blocks=30, per_block=20, block_sd=0.2)
        block_effect = 0.5 * rng.normal(size=30)[np.repeat(np.arange(30), 20)]  # the candidate helps some blocks
        lift = block_effect * a["labels"]
        base[s] = a
        cand[s] = {**a, "point_logits": a["point_logits"] + lift, "band_max_logits": a["band_max_logits"] + lift}
    per_point = {s: {**a, "block_ids": np.arange(len(a["labels"])), "block_zyx": np.zeros((len(a["labels"]), 3),
                                                                                         dtype=np.int64)}
                 for s, a in base.items()}
    per_point_c = {s: {**cand[s], "block_ids": per_point[s]["block_ids"], "block_zyx": per_point[s]["block_zyx"]}
                   for s in SEGS}
    width = {}
    for tag, (b, c) in {"block": (base, cand), "point": (per_point, per_point_c)}.items():
        rep = bc.compare(bc.load_preds(_write(tmp_path / f"b_{tag}.npz", b)),
                         bc.load_preds(_write(tmp_path / f"c_{tag}.npz", c)), n_boot=500, seed=0)
        r = rep["macro_mean"]["metrics"]["point_auc"]
        width[tag] = r["ci_hi"] - r["ci_lo"]
    assert width["block"] > 1.5 * width["point"], width


def test_seed_reproducibility(tmp_path):
    base, cand = _pair(tmp_path, effect=0.2)
    b, c = bc.load_preds(base), bc.load_preds(cand)
    r0, r0b, r1 = (bc.compare(b, c, n_boot=300, seed=s) for s in (0, 0, 1))
    assert r0 == r0b
    assert r0["macro_mean"]["metrics"]["point_auc"]["ci_lo"] != r1["macro_mean"]["metrics"]["point_auc"]["ci_lo"]
    assert r0["macro_mean"]["metrics"]["point_auc"]["delta"] == r1["macro_mean"]["metrics"]["point_auc"]["delta"]


# ------------------------------------------------------------------ fail-closed


def _mutated(tmp_path: Path, mutate) -> tuple[Path, Path]:
    rng = np.random.default_rng(4)
    base = {s: _segment(rng, n_blocks=8, per_block=10) for s in SEGS}
    cand = {s: {k: v.copy() for k, v in a.items()} for s, a in base.items()}
    kw = mutate(cand) or {}
    return _write(tmp_path / "base.npz", base), _write(tmp_path / "cand.npz", cand, **kw)


def _flip_label(c):
    c["seg-b"]["labels"][5] ^= True


def _move_block(c):
    c["seg-c"]["block_ids"][3] = c["seg-c"]["block_ids"][-1]


def _move_point(c):
    c["seg-a"]["mesh_yx"][0] = [99, 99]


def _drop_point(c):
    for k in ("point_logits", "band_max_logits", "labels", "block_ids", "mesh_yx"):
        c["seg-a"][k] = c["seg-a"][k][:-1]


def _rename(c):
    c["seg-z"] = c.pop("seg-c")


def _reorder(c):
    c["seg-a"] = c.pop("seg-a")


def _other_blocks(c):
    c["seg-a"]["block_zyx"][1] += 1


@pytest.mark.parametrize(
    "mutate, match",
    [
        (_rename, "segments differ"),
        (_reorder, "segments differ"),
        (_drop_point, "point counts differ"),
        (_flip_label, "labels differ"),
        (_move_block, "block_ids differ"),
        (_move_point, "mesh_yx differ"),
        (_other_blocks, "block_zyx differ"),
        (lambda c: {"drop": ("seg-b/mesh_yx",)}, "mesh_yx is in only one"),
        (lambda c: {"meta": {"block_size": 128}}, None),  # only base lacks block_size: not a conflict
    ],
)
def test_mismatched_files_fail_closed(tmp_path, mutate, match):
    base, cand = _mutated(tmp_path, mutate)
    if match is None:
        bc.compare(bc.load_preds(base), bc.load_preds(cand), n_boot=20)
        return
    with pytest.raises(bc.CompareError, match=match):
        bc.compare(bc.load_preds(base), bc.load_preds(cand), n_boot=20)


def test_meta_conflicts_fail_closed(tmp_path):
    rng = np.random.default_rng(5)
    segs = {s: _segment(rng, n_blocks=6, per_block=10) for s in SEGS}
    base = _write(tmp_path / "b.npz", segs, meta={"block_size": 64, "scan": "9.366um"})
    for meta, match in (({"block_size": 128}, "block_size"), ({"scan": "2.403um"}, "scan")):
        cand = _write(tmp_path / "c.npz", segs, meta={"block_size": 64, "scan": "9.366um", **meta})
        with pytest.raises(bc.CompareError, match=match):
            bc.compare(bc.load_preds(base), bc.load_preds(cand), n_boot=20)


def _bad_files():
    def seg(**over):
        a = _segment(np.random.default_rng(6), n_blocks=4, per_block=8)
        return {**a, **over}

    n = 32
    return [
        ({"meta": {"format": "something-else"}}, "format"),
        ({"segs": {"s": seg(point_logits=np.full(n, np.nan))}}, "finite floats"),
        ({"segs": {"s": seg(band_max_logits=np.zeros(n - 1))}}, "finite floats"),
        ({"segs": {"s": seg(labels=np.zeros(n, dtype=bool))}}, "both classes"),
        ({"segs": {"s": seg(labels=np.full(n, 2))}}, "labels must be"),
        ({"segs": {"s": seg(block_ids=np.full(n, -1))}}, "non-negative"),
        ({"segs": {"s": seg(block_ids=np.zeros(n))}}, "integer array"),
        ({"segs": {"s": seg(block_ids=np.full(n, 50))}}, "exceed"),
        ({"segs": {"s": seg(mesh_yx=np.zeros((n, 2), dtype=np.int64))}}, "twice"),
        ({"drop": ("s/labels",)}, "missing"),
    ]


@pytest.mark.parametrize("spec, match", _bad_files())
def test_malformed_file_fails_closed(tmp_path, spec, match):
    segs = spec.get("segs") or {"s": _segment(np.random.default_rng(6), n_blocks=4, per_block=8)}
    path = _write(tmp_path / "bad.npz", segs, meta=spec.get("meta"), drop=spec.get("drop", ()))
    with pytest.raises(bc.CompareError, match=match):
        bc.load_preds(path)


def test_non_npz_and_pickled_inputs_fail_closed(tmp_path):
    (tmp_path / "x.npz").write_text("not a zip")
    with pytest.raises(bc.CompareError, match="readable"):
        bc.load_preds(tmp_path / "x.npz")
    np.save(tmp_path / "a.npy", np.zeros(3))
    with pytest.raises(bc.CompareError, match="not an .npz"):
        bc.load_preds(tmp_path / "a.npy")
    meta = np.asarray(json.dumps({"format": bc.PREDS_FORMAT}))
    np.savez(tmp_path / "p.npz", segments=np.array([{"s": 1}], dtype=object), meta=meta)
    with pytest.raises(bc.CompareError, match="unreadable array"):
        bc.load_preds(tmp_path / "p.npz")  # object arrays need pickle, which is never allowed


def test_single_block_segment_fails_closed(tmp_path):
    a = _segment(np.random.default_rng(8), n_blocks=3, per_block=10)
    a["block_ids"] = np.zeros_like(a["block_ids"])
    p = _write(tmp_path / "one.npz", {"s": a})
    with pytest.raises(bc.CompareError, match="one block"):
        bc.compare(bc.load_preds(p), bc.load_preds(p), n_boot=10)


def test_arrays_must_reproduce_the_reported_aucs(tmp_path):
    a = _segment(np.random.default_rng(9), n_blocks=6, per_block=12)
    seg = bc.Segment("s", a["point_logits"], a["band_max_logits"], a["labels"], a["block_ids"], None, None)
    _, blk = np.unique(seg.block_ids, return_inverse=True)
    stats = bc.block_stats(seg, blk.ravel(), 6)
    row = {m: round(float(stats.aucs(m, np.ones((1, 6)))[0]), 4) for m in bc.METRICS}
    good = _write(tmp_path / "good.npz", {"s": a}, meta={"segments": {"s": {"points": len(seg.labels), **row}}})
    bc.compare(bc.load_preds(good), bc.load_preds(good), n_boot=10)
    for bad_row, match in (({**row, "band_max_auc": row["band_max_auc"] + 0.01}, "band_max_auc"),
                           ({**row, "points": len(seg.labels) + 1}, "points")):
        bad = _write(tmp_path / "bad.npz", {"s": a}, meta={"segments": {"s": bad_row}})
        with pytest.raises(bc.CompareError, match=match):
            bc.compare(bc.load_preds(good), bc.load_preds(bad), n_boot=10)


# ------------------------------------------------------------------ CLI and the evaluator contract


def test_cli_prints_markdown_and_writes_json(tmp_path, capsys):
    base, cand = _pair(tmp_path, effect=0.5)
    out = tmp_path / "rep" / "cmp.json"
    assert bc.main(["--baseline", str(base), "--candidate", str(cand), "--n-boot", "300", "--json", str(out)]) == 0
    md = capsys.readouterr().out
    assert "| scope | metric | base | cand | Δ (cand − base) | 95% CI of Δ | p(Δ ≤ 0) |" in md
    assert md.count("| **macro (3 seg)** |") == 4 and md.count("| seg-b (") == 4
    rep = json.loads(out.read_text())
    assert rep["format"] == bc.REPORT_FORMAT and rep["n_boot"] == 300 and rep["seed"] == 0
    assert rep["baseline"]["file"] == "base.npz" and len(rep["candidate"]["file_sha256"]) == 64
    r = rep["macro_mean"]["metrics"]["band_max_auc"]
    assert set(r) >= {"base", "cand", "delta", "ci_lo", "ci_hi", "p_delta_le_0", "se", "base_ci", "cand_ci"}
    assert f"{r['delta']:+.4f}" in md and f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]" in md


def test_cli_fails_closed_with_nonzero_exit(tmp_path, capsys):
    base, cand = _mutated(tmp_path, _flip_label)
    assert bc.main(["--baseline", str(base), "--candidate", str(cand)]) == 2
    assert "bootstrap_compare: FAIL: seg-b: labels differ" in capsys.readouterr().err
    assert bc.main(["--baseline", str(base), "--candidate", str(base), "--n-boot", "0"]) == 2


def test_evaluator_writer_contract(tmp_path):
    """eval_pherc0841.write_preds_npz output loads here, and the full-sample values equal the evaluator's."""
    ev = pytest.importorskip("linc_vesuvius.eval_pherc0841")
    rng = np.random.default_rng(10)
    per_seg, rows = {}, {}
    for s in SEGS:
        a = _segment(rng, n_blocks=9, per_block=14, ties=True)
        pt, bm, y, g = a["point_logits"], a["band_max_logits"], a["labels"], a["block_ids"]
        n_grp = int(g.max()) + 1  # eval_pherc0841's between-core block means, verbatim
        g_sum = np.zeros(n_grp)
        np.add.at(g_sum, g, bm)
        g_mean = (g_sum / np.maximum(np.bincount(g, minlength=n_grp), 1))[g]
        rows[s] = {
            "points": len(y),
            "point_auc": ev.roc_auc(pt[y], pt[~y]),
            "band_max_auc": ev.roc_auc(bm[y], bm[~y]),
            "within_core_band_auc": ev._within_group_auc(bm, y, g),
            "between_core_band_auc": ev.roc_auc(g_mean[y], g_mean[~y]),
        }
        per_seg[s] = a
    path = ev.write_preds_npz(tmp_path / "ev" / "x.npz", per_seg, {"segments": rows, "checkpoint": "x.pt"})
    p = bc.load_preds(path)
    assert p.meta["format"] == bc.PREDS_FORMAT == ev.PREDS_FORMAT and list(p.segments) == list(SEGS)
    rep = bc.compare(p, p, n_boot=10)
    for s in SEGS:
        for m in bc.METRICS:
            got = rep["segments"][s]["metrics"][m]["base"]
            tol = 0.0 if m in ("point_auc", "band_max_auc", "between_core_band_auc") else 1e-12
            assert got == pytest.approx(rows[s][m], abs=tol), (s, m)
