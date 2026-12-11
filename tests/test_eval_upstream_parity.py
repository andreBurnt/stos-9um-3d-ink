"""Evaluator parity with upstream ScrollPrize/villa `surface_benchmark` (synthetic data, CPU only, ~10 s).

`linc_vesuvius.eval_pherc0841 --mode blend` reimplements the scoring path of upstream
`surface_benchmark.predict_band` -> `stos.infer.infer_surface`: step side/2 windows, a Gaussian window with
sigma = side/8, a logit mean, normal-ray offsets -4..4, and the scan-mask gate (a window scores a query only if the
voxel nearest it is inside the scan mask). It reuses upstream's evaluation points, tile mask, normals and AUC
verbatim. These tests run BOTH paths on the same synthetic volume, mesh and deterministic stand-in network, with
and without masked (all-zero) voxels, then require the same point set, bit-identical AUCs and per-point scores
equal to float32 round-off. They also pin the `--save-preds` arrays behind every reported AUC.

No checkpoint, CT data or network access is needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import linc_vesuvius.eval_pherc0841 as ev
from vesuvius.ink_detection.stos import surface_benchmark as sb
from vesuvius.ink_detection.stos.model import LinearInk

SIDE, STRIDE = 32, 4  # 32^3 window at 9.366 um = 0.30 mm; field index k <-> crop voxel STRIDE*k
SCAN = "9.366um"
SEGMENT = "synthetic-segment"


class _Config:
    view_side = SIDE
    field_stride = STRIDE


class TinyStos(torch.nn.Module):
    """Deterministic stand-in for stos with the same I/O contract: (B,D,H,W) CT -> (B,C,D/s,H/s,W/s) field.

    The per-window standardisation mimics stos' instance normalisation, so a point's score depends on WHICH
    window read it. That makes the window set and the Gaussian blend weights observable in the output.
    """

    def __init__(self) -> None:
        super().__init__()
        self.config = _Config()
        self.ink = LinearInk(3)
        with torch.no_grad():
            self.ink.linear.weight.copy_(torch.tensor([[0.9, -0.4, 0.6]]))
            self.ink.linear.bias.fill_(0.1)

    def forward(self, ct: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = ct.float()
        z = (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (x.std(dim=(1, 2, 3), keepdim=True) + 1e-3)
        sub = lambda t: t[:, ::STRIDE, ::STRIDE, ::STRIDE]  # noqa: E731
        return torch.stack([sub(z), sub(z * z), sub(torch.sin(3.0 * x) * valid.float())], dim=1)


class ArrayVolume:
    """The subset of the volume interface used by `volume_io.read_bboxes_with_padding`."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr, self.shape, self.dtype = arr, arr.shape, arr.dtype

    def read_regions(self, regions, out) -> None:
        for (starts, size), dst in zip(regions, out, strict=True):
            dst[...] = self.arr[tuple(slice(a, a + n) for a, n in zip(starts, size, strict=True))]


def _volume(zero_x_from: int | None = None) -> np.ndarray:
    z, y, x = np.meshgrid(np.arange(80), np.arange(96), np.arange(96), indexing="ij")
    smooth = 0.5 + 0.5 * np.sin(0.21 * z + 0.5) * np.cos(0.17 * y) * np.sin(0.13 * x + 0.3)
    noise = np.random.default_rng(0).normal(0.0, 0.08, size=smooth.shape)
    arr = np.clip(20.0 + 220.0 * (smooth + noise), 1.0, 255.0).astype(np.uint8)  # never 0: every tile valid
    if zero_x_from is not None:
        arr[:, :, zero_x_from:] = 0  # an air/masked region, as in the official "-masked.zarr" scans
    return arr


def _segment() -> sb.SegmentPoints:
    i, j = np.meshgrid(np.arange(20, dtype=np.float64), np.arange(22, dtype=np.float64), indexing="ij")
    xyz = np.stack([26.0 + 2.2 * j + 0.15 * i, 24.0 + 2.3 * i, 40.0 + 5.0 * np.sin(0.3 * j) + 0.2 * i], axis=-1)
    ink = ((i // 4 + j // 5) % 2 == 0) ^ (np.sin(0.7 * i + 0.4 * j) > 0.6)
    strict = np.ones(i.shape, dtype=bool)
    strict[0, :3] = False  # a few non-strict points must be ignored by both paths
    return sb.SegmentPoints(
        segment=SEGMENT, xyz={SCAN: xyz}, ink=ink, strict=strict, render_yx=np.zeros(i.shape + (2,))
    )


def _upstream(model, vol, pts, tmp: Path) -> dict:
    """Upstream `surface_benchmark.main` scoring for one scan, without the downloads."""
    points = pts.strict & sb.tile_mask(pts.strict.shape, [(0, 0)])
    normal = sb.normals(pts.xyz[SCAN])
    scan_points = points & np.isfinite(normal).all(-1)
    band = sb.predict_band(
        model, vol, pts.xyz[SCAN], normal, scan_points, sb.OFFSETS[SCAN],
        batch_size=4, step=SIDE // 2, device=torch.device("cpu"), use_autocast=False, workdir=tmp,
    )
    preds = {"point": band[sb.OFFSETS[SCAN].index(0)], "band_max": band.max(axis=0)}
    row = sb.score_segment(pts.ink, points, preds)
    ok = points.copy()
    for p in preds.values():
        ok &= np.isfinite(p)
    return {"row": row, "ok": ok, "preds": preds}


def _ours(
    model, vol, pts, tmp: Path, monkeypatch, tta: str = "none", save_preds: Path | None = None
) -> tuple[dict, list]:
    """`evaluate_checkpoint_pherc0841_9um` on the synthetic data; returns its result and roc_auc inputs."""
    calls: list[tuple[np.ndarray, np.ndarray]] = []

    def recording_auc(pos, neg):
        calls.append((np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)))
        return sb.roc_auc(pos, neg)

    monkeypatch.setattr(ev, "_load_eval_model", lambda *a, **k: (model, model.ink, SIDE, STRIDE, 1, 0, model))
    monkeypatch.setattr(ev, "_open", lambda *a, **k: vol)
    monkeypatch.setattr(ev, "segment_points", lambda segment, cache_dir: pts)
    monkeypatch.setattr(ev, "SEGMENTS", (SEGMENT,))
    monkeypatch.setattr(ev, "DEFAULT_TILES", {SEGMENT: [[0, 0]]})
    monkeypatch.setattr(ev, "roc_auc", recording_auc)
    res = ev.evaluate_checkpoint_pherc0841_9um(
        Path("synthetic.pt"), cache_dir=tmp, volume_cache_dir=str(tmp), device_str="cpu", batch_size=4,
        mode="blend", tta_group=tta, use_autocast=False, save_preds=save_preds,
    )
    return res, calls


def _scored_mask(preds_npz: Path, shape: tuple[int, int]) -> np.ndarray:
    """The mesh points `eval_pherc0841` scored, from its `--save-preds` file."""
    with np.load(preds_npz, allow_pickle=False) as z:
        yx = z[f"{SEGMENT}/mesh_yx"]
    mask = np.zeros(shape, dtype=bool)
    mask[yx[:, 0], yx[:, 1]] = True
    assert mask.sum() == len(yx), "a mesh point was scored twice"
    return mask


def _assert_parity(up: dict, res: dict, calls: list, ink: np.ndarray, preds_npz: Path) -> None:
    """Exact parity: the same point set and bit-identical AUCs. Per-point probabilities agree to the float32
    round-off of upstream's tifxyz surfaces and float32 output (< 1e-6)."""
    seg = res["segments"][SEGMENT]
    ok = up["ok"]
    np.testing.assert_array_equal(_scored_mask(preds_npz, ok.shape), ok, err_msg="evaluation point sets differ")
    assert seg["points"] == up["row"]["points"] == int(ok.sum())
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))  # noqa: E731  ours scores logits, upstream float32 probabilities
    (pt_pos, pt_neg), (bm_pos, bm_neg) = calls[0], calls[1]
    for got, want in (
        (pt_pos, up["preds"]["point"][ok & ink]), (pt_neg, up["preds"]["point"][ok & ~ink]),
        (bm_pos, up["preds"]["band_max"][ok & ink]), (bm_neg, up["preds"]["band_max"][ok & ~ink]),
    ):
        np.testing.assert_allclose(sig(got), want, rtol=0.0, atol=1e-6)
    assert sb.roc_auc(pt_pos, pt_neg) == up["row"]["point"]  # unrounded, bit for bit
    assert sb.roc_auc(bm_pos, bm_neg) == up["row"]["band_max"]
    assert seg["point_auc"] == round(up["row"]["point"], 4)
    assert seg["band_max_auc"] == round(up["row"]["band_max"], 4)


def test_blend_matches_upstream_predict_band_on_valid_volume(tmp_path, monkeypatch):
    model, pts, vol = TinyStos().eval(), _segment(), ArrayVolume(_volume())
    up = _upstream(model, vol, pts, tmp_path)
    assert 300 < up["row"]["points"] < pts.strict.sum() + 1 and 0.2 < up["row"]["ink_fraction"] < 0.8
    res, calls = _ours(model, vol, pts, tmp_path, monkeypatch, save_preds=tmp_path / "preds.npz")
    _assert_parity(up, res, calls, pts.ink, tmp_path / "preds.npz")


def test_blend_matches_upstream_next_to_masked_voxels(tmp_path, monkeypatch):
    """Upstream's scan-mask gate: a window scores a query only if the voxel nearest it is inside the scan mask,
    so a point whose normal ray reaches masked (all-zero 8x8 tile) voxels at any offset is dropped. Both
    evaluators must drop exactly the same points and agree exactly on the rest."""
    model, pts, vol = TinyStos().eval(), _segment(), ArrayVolume(_volume(zero_x_from=62))
    up = _upstream(model, vol, pts, tmp_path)
    n_strict = int(pts.strict.sum())
    assert 0.5 * n_strict < up["row"]["points"] < 0.9 * n_strict  # the mask removes points: the gate is exercised
    res, calls = _ours(model, vol, pts, tmp_path, monkeypatch, save_preds=tmp_path / "preds.npz")
    _assert_parity(up, res, calls, pts.ink, tmp_path / "preds.npz")


def test_mask_gate_drops_the_same_points_under_tta(tmp_path, monkeypatch):
    """The gate reads the un-transformed crop, so every zero-shift TTA branch sees upstream's point set."""
    model, pts, vol = TinyStos().eval(), _segment(), ArrayVolume(_volume(zero_x_from=62))
    up = _upstream(model, vol, pts, tmp_path)
    res, _ = _ours(model, vol, pts, tmp_path, monkeypatch, tta="oct48", save_preds=tmp_path / "preds.npz")
    np.testing.assert_array_equal(_scored_mask(tmp_path / "preds.npz", up["ok"].shape), up["ok"])
    assert res["segments"][SEGMENT]["points"] == up["row"]["points"]


def test_save_preds_is_opt_in_and_reproduces_every_reported_auc(tmp_path, monkeypatch):
    model, pts, vol = TinyStos().eval(), _segment(), ArrayVolume(_volume(zero_x_from=62))
    quiet = tmp_path / "quiet"
    quiet.mkdir()
    base, _ = _ours(model, vol, pts, quiet, monkeypatch)
    assert "save_preds" not in base and not any(quiet.iterdir()), "omitting --save-preds must write nothing"
    out = tmp_path / "nested" / "synthetic.npz"
    res, _ = _ours(model, vol, pts, quiet, monkeypatch, save_preds=out)
    strip = lambda r: {k: v for k, v in r.items() if k not in ("elapsed_s", "save_preds")}  # noqa: E731
    assert strip(res) == strip(base), "--save-preds must not change any reported number"
    assert res["save_preds"] == str(out) and out.is_file() and not out.with_name(out.name + ".part").exists()

    row = res["segments"][SEGMENT]
    with np.load(out, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        assert z["segments"].tolist() == [SEGMENT]
        a = {k: z[f"{SEGMENT}/{k}"] for k in (*ev.PREDS_ARRAYS, "block_zyx")}
    assert meta["format"] == ev.PREDS_FORMAT and meta["segments"] == res["segments"]
    assert meta["mode"] == "blend" and meta["offsets"] == list(sb.OFFSETS[SCAN]) and meta["block_size"] == 64
    assert meta["checkpoint_sha256"] == [None]  # synthetic.pt is not a file
    n = row["points"]
    assert a["point_logits"].shape == a["band_max_logits"].shape == a["labels"].shape == a["block_ids"].shape == (n,)
    assert a["mesh_yx"].shape == (n, 2) and a["labels"].dtype == bool and a["block_ids"].dtype == np.int64
    yx, lab, bm, grp = a["mesh_yx"], a["labels"], a["band_max_logits"], a["block_ids"]
    np.testing.assert_array_equal(lab, pts.ink[yx[:, 0], yx[:, 1]])
    zyx = pts.xyz[SCAN][yx[:, 0], yx[:, 1]][:, [2, 1, 0]]
    np.testing.assert_array_equal(a["block_zyx"][grp], np.floor(zyx / 64.0).astype(np.int64))  # exact core blocks

    pt = a["point_logits"]
    g_mean = (np.bincount(grp, weights=bm) / np.maximum(np.bincount(grp), 1))[grp]
    assert row["point_auc"] == round(sb.roc_auc(pt[lab], pt[~lab]), 4)
    assert row["band_max_auc"] == round(sb.roc_auc(bm[lab], bm[~lab]), 4)
    assert row["within_core_band_auc"] == round(ev._within_group_auc(bm, lab, grp), 4)
    assert row["between_core_band_auc"] == round(sb.roc_auc(g_mean[lab], g_mean[~lab]), 4)
    assert len(np.unique(grp)) >= 2


def test_preds_paths_file_for_one_run_directory_for_several(tmp_path):
    a, b = Path("runs/a/best.pt"), Path("runs/b/best.pt")
    assert ev.preds_paths(None, [a, b]) == [None, None]
    assert ev.preds_paths(tmp_path / "x.npz", [a]) == [tmp_path / "x.npz"]
    d = tmp_path / "d"
    assert ev.preds_paths(d, [Path("base.pt"), a]) == [d / "base.npz", d / "best.npz"]
    assert ev.preds_paths(d, [a, b]) == [d / "a_best.npz", d / "b_best.npz"]  # stems collide: add the parent
    assert ev.preds_paths(d, [[Path("m1.pt"), Path("m2.pt")]]) == [d / "m1+m2.npz"]  # one --ensemble run
    with pytest.raises(ValueError, match="pass a directory"):
        ev.preds_paths(tmp_path / "x.npz", [a, Path("base.pt")])
    with pytest.raises(ValueError, match="collide"):
        ev.preds_paths(d, [a, Path("other/a/best.pt")])
    (tmp_path / "f").write_text("")
    with pytest.raises(ValueError, match="not a directory"):
        ev.preds_paths(tmp_path / "f", [a, b])


@pytest.mark.parametrize("tta", ["d4yx", "oct48"])
def test_blend_with_tta_runs_and_scores_every_point(tmp_path, monkeypatch, tta):
    """Smoke test: every TTA branch runs end to end. A swapped forward_points call raises here."""
    model, pts, vol = TinyStos().eval(), _segment(), ArrayVolume(_volume())
    res, _ = _ours(model, vol, pts, tmp_path, monkeypatch, tta=tta)
    seg = res["segments"][SEGMENT]
    assert res["tta"] == tta and seg["windows"] > 0 and seg["points"] > 300
    assert all(np.isfinite(seg[k]) for k in ("point_auc", "band_max_auc", "within_core_band_auc"))
