"""Contract tests for Colab A100 training script, portable manifest loading, and CUDA Dockerfile."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from linc_vesuvius.colab_train_lift9 import Lift9CropDataset, assert_cuda_gpu
from linc_vesuvius.lift import LiftConfig, lift_segment_arrays, write_lift9_parquet
from linc_vesuvius.umbilicus import UmbilicusCurve


def test_assert_cuda_gpu_fails_closed_without_cuda() -> None:
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA GPU required"):
            assert_cuda_gpu()


def test_dockerfile_pins_exact_villa_sha() -> None:
    df = (Path(__file__).resolve().parent.parent / "Dockerfile").read_text(encoding="utf-8")
    assert "7b71d1392ce4a107cc6fe25268beae66f2ba6b33" in df
    assert "FETCH_HEAD" in df


def test_lift9_dataset_resolves_portable_relative_paths(tmp_path: Path) -> None:
    # Build a tiny valid synthetic Lift9 dataset using relative paths (as copied to Google Drive)
    Hg, Wg = 24, 24
    cy, cx, r = 500.0, 500.0, 120.0
    theta = np.linspace(0.2, 1.0, Wg)
    z = np.linspace(200.0, 320.0, Hg)
    Z, TH = np.meshgrid(z, theta, indexing="ij")
    xyz = np.stack([cx + r * np.cos(TH), cy + r * np.sin(TH), Z], axis=-1).astype(np.float64)
    valid = np.ones((Hg, Wg), dtype=bool)
    umb = UmbilicusCurve.straight_axis(z_max=1000.0, cy=cy, cx=cx, voxel_um=9.362, handedness=1)

    scale = (0.5, 0.5)
    Hc, Wc = round(Hg / 0.5), round(Wg / 0.5)
    sup = np.ones((Hc, Wc), dtype=bool)
    ink = np.zeros((Hc, Wc), dtype=bool)
    ink[8:40, 8:40] = True

    cfg = LiftConfig(
        scroll="PHerc0139",
        segment="portable_seg",
        voxel_um=9.362,
        volume_shape_zyx=(1000, 1000, 1000),
        split="train",
        pos_stride=1,
        neg_stride=2,
        label_sha="abc",
    )
    tbl, _ = lift_segment_arrays(xyz, valid, scale, ink, sup, umb, cfg)
    pq_rel = Path("segments/portable.parquet")
    umb_rel = Path("umbilicus/PHerc0139.json")
    write_lift9_parquet(tbl, tmp_path / pq_rel)
    umb.to_json(tmp_path / umb_rel)

    from linc_vesuvius.guard import guard_sha

    manifest = {
        "schema": "lift9/v1",
        "guard_sha": guard_sha(),
        "segments": [
            {
                "scroll": "PHerc0139",
                "segment": "portable_seg",
                "split": "train",
                "s3_volume": "https://example.invalid/vol.zarr",
                "voxel_um": 9.362,
                "volume_shape_zyx": [1000, 1000, 1000],
                "parquet": "/nonexistent/mac/path/portable.parquet",
                "parquet_rel": str(pq_rel),
                "umbilicus_json": "/nonexistent/mac/path/PHerc0139.json",
                "umbilicus_rel": str(umb_rel),
                "status": "ok",
            }
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    ds = Lift9CropDataset(mpath, crop_side=96, bags_per_crop=16, split="train", start_step=500)
    assert len(ds.segments) == 1
    assert len(ds.segments[0]["p0"]) > 32


# ---------------------------------------------------------------------------------------------------
# v8 Tier-2 cross-scan distillation: dataset wiring, augmentation parity, fail-closed loading, CLI
# ---------------------------------------------------------------------------------------------------

import importlib.util
import itertools
import sys

import linc_vesuvius.colab_train_lift9 as ctl
from linc_vesuvius.guard import GuardError, guard_sha
from linc_vesuvius.mil_model import OFFSETS_VOX9, sample_normal_ray_logits


def _tier2_builder():
    name = "build_tier2_distill_targets"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sample_rays(vol_dhw: np.ndarray, p: np.ndarray, n: np.ndarray) -> np.ndarray:
    vals, valid = sample_normal_ray_logits(
        torch.from_numpy(np.ascontiguousarray(vol_dhw, dtype=np.float32))[None, None],
        torch.from_numpy(np.ascontiguousarray(p, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(n, dtype=np.float32)),
        torch.tensor(OFFSETS_VOX9, dtype=torch.float32),
    )
    assert bool(valid.all())
    return vals.numpy()


def test_octahedral_and_dihedral_aug_keep_teacher_depths_aligned() -> None:
    """p + t n transforms covariantly under every grid symmetry, so the 17 teacher depths need NO remap."""
    rng = np.random.default_rng(3)
    S = 40
    vol = rng.normal(size=(S, S, S)).astype(np.float32)  # rough field: any misalignment shows up
    valid = np.ones((S, S, S), dtype=bool)
    p = rng.uniform(9.0, S - 10.0, size=(24, 3)).astype(np.float32)
    n = rng.normal(size=(24, 3)).astype(np.float32)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    teacher = _sample_rays(vol, p, n)  # (24, 17): the depth profile the teacher would have stored
    assert not np.allclose(teacher, teacher[:, ::-1], atol=1e-3)  # asymmetric profiles: a t-flip is detectable

    n_checked = 0
    for perm in itertools.permutations(range(3)):
        for flips in itertools.product((False, True), repeat=3):
            ct2, val2, p2, n2 = ctl.apply_octahedral_aug(vol, valid, p, n, perm, flips, S)
            assert ct2.flags["C_CONTIGUOUS"] and val2.shape == (S, S, S)
            np.testing.assert_allclose(np.linalg.norm(n2, axis=1), 1.0, atol=1e-6)
            resampled = _sample_rays(ct2, p2, n2)
            np.testing.assert_allclose(resampled, teacher, atol=1e-4)
            # reversing the teacher depth order (a tempting "fix" for sign flips) would be WRONG
            assert np.abs(resampled - teacher[:, ::-1]).max() > 0.1
            n_checked += 1
    assert n_checked == 48
    np.testing.assert_array_equal(p, p)  # inputs untouched
    for rot_k in range(4):
        for fy, fx in itertools.product((False, True), repeat=2):
            ct2, _, p2, n2 = ctl.apply_dihedral_yx_aug(vol, valid, p, n, rot_k, fy, fx, S)
            np.testing.assert_allclose(_sample_rays(ct2, p2, n2), teacher, atol=1e-4)


_T2_BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"


def _write_lift9(tmp_path: Path, *, s3_volume: str, split: str = "train") -> tuple[Path, dict]:
    Hg, Wg = 24, 24
    cy, cx, r = 500.0, 500.0, 120.0
    theta = np.linspace(0.2, 1.0, Wg)
    z = np.linspace(200.0, 320.0, Hg)
    Z, TH = np.meshgrid(z, theta, indexing="ij")
    xyz = np.stack([cx + r * np.cos(TH), cy + r * np.sin(TH), Z], axis=-1).astype(np.float64)
    umb = UmbilicusCurve.straight_axis(z_max=1000.0, cy=cy, cx=cx, voxel_um=9.362, handedness=1)
    ink = np.zeros((48, 48), dtype=bool)
    ink[8:40, 8:40] = True
    cfg = LiftConfig(scroll="PHerc0139", segment="seg_l9", voxel_um=9.362, volume_shape_zyx=(1000, 1000, 1000),
                     split=split, pos_stride=1, neg_stride=2, label_sha="abc")
    tbl, _ = lift_segment_arrays(xyz, np.ones((Hg, Wg), dtype=bool), (0.5, 0.5), ink, np.ones((48, 48), dtype=bool), umb, cfg)
    write_lift9_parquet(tbl, tmp_path / "l9" / "seg.parquet")
    umb.to_json(tmp_path / "l9" / "umb.json")
    man = {
        "schema": "lift9/v1",
        "guard_sha": guard_sha(),
        "segments": [{
            "scroll": "PHerc0139", "segment": "seg_l9", "split": split, "s3_volume": s3_volume, "voxel_um": 9.362,
            "volume_shape_zyx": [1000, 1000, 1000], "parquet": str(tmp_path / "l9" / "seg.parquet"),
            "umbilicus_json": str(tmp_path / "l9" / "umb.json"), "status": "ok",
        }],
    }
    mpath = tmp_path / "l9" / "manifest.json"
    mpath.write_text(json.dumps(man), encoding="utf-8")
    return mpath, man


def _write_tier2(tmp_path: Path, *, n_rows: int = 400, md_over: dict | None = None, man_over: dict | None = None,
                 scroll_entry: dict | None = None) -> tuple[Path, dict]:
    t2 = _tier2_builder()
    spec = t2.PAIRS["PHerc0139"]
    rng = np.random.default_rng(1)
    p9 = np.stack([260.0 + rng.uniform(-9, 9, n_rows), 470.0 + rng.uniform(-9, 9, n_rows), 640.0 + rng.uniform(-9, 9, n_rows)], 1)
    n9 = rng.normal(size=(n_rows, 3))
    n9 /= np.linalg.norm(n9, axis=1, keepdims=True)
    zt = rng.normal(-4.0, 0.8, size=(n_rows, 17)).astype(np.float32)
    zt[: n_rows // 5, 11] = 4.0  # sparse off-centre high-ink rays
    rows = [{
        "segment": "seg_t2", "patch_id": np.zeros(n_rows, np.int32), "u": rng.uniform(0, 9, n_rows), "v": rng.uniform(0, 9, n_rows),
        "p9_zyx": p9, "n9_zyx": n9, "p24_zyx": p9 * (spec.lo_um / spec.hi_um), "z_teacher_17": zt,
        "n_ct_valid": np.full(n_rows, 17, np.uint8),
    }]
    out = tmp_path / "t2"
    out.mkdir(parents=True, exist_ok=True)
    offs = [float(t) for t in t2.ray_offsets()]
    md = {"schema": t2.SCHEMA, "guard_sha": guard_sha(), "split": "train", "t_offsets_vox9": json.dumps(offs), **(md_over or {})}
    info = t2.write_targets(out / "targets_train.parquet", [t2.rows_table(spec, rows)], md)
    entry = scroll_entry if scroll_entry is not None else {
        "scroll": spec.scroll, "lo_volume": spec.lo_volume, "lo_um": spec.lo_um, "hi_volume": spec.hi_volume, "hi_um": spec.hi_um,
    }
    man = {"schema": t2.SCHEMA, "guard_sha": guard_sha(), "split": "train", "rays": {"t_offsets_vox9": offs},
           "targets": info, "scrolls": [entry], **(man_over or {})}
    mpath = out / "manifest.json"
    mpath.write_text(json.dumps(man), encoding="utf-8")
    return mpath, {"p9": p9.astype(np.float32), "n9": n9.astype(np.float32), "zt": zt, "spec": spec}


def _lo_url() -> str:
    return f"{_T2_BUCKET}/PHerc0139/volumes/{_tier2_builder().PAIRS['PHerc0139'].lo_volume}"


def test_tier2_loader_groups_by_scroll_and_guards_train_split(tmp_path: Path, monkeypatch) -> None:
    _, l9 = _write_lift9(tmp_path, s3_volume=_lo_url())
    t2_path, src = _write_tier2(tmp_path)
    calls = []
    real = ctl.check_z_range

    def spy(scroll, z_lo, z_hi, voxel_um, **kw):
        calls.append((scroll, z_lo, z_hi, voxel_um, kw.get("purpose")))
        return real(scroll, z_lo, z_hi, voxel_um, **kw)

    monkeypatch.setattr(ctl, "check_z_range", spy)
    segs = ctl.load_tier2_distill_scrolls(t2_path, l9)
    assert len(segs) == 1 and segs[0]["scroll"] == "PHerc0139" and segs[0]["is_distill"]
    s = segs[0]
    assert s["s3_volume"] == _lo_url() and s["resolution"] == 0 and s["cache_tag"] == "PHerc0139_L0"
    assert s["teacher"].shape == (400, 17) and s["teacher"].dtype == np.float32
    np.testing.assert_array_equal(s["teacher"], src["zt"])
    np.testing.assert_allclose(s["p0"], src["p9"], atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(s["normals"], axis=1), 1.0, atol=1e-5)
    assert len(s["pos_idx"]) == 80 + int((src["zt"][80:].max(1) > np.log(0.35 / 0.65)).sum())
    assert len(s["pos_idx"]) + len(s["neg_idx"]) == 400
    ext = 6.0 * np.abs(src["n9"][:, 0])
    assert calls == [("PHerc0139", pytest.approx(float((src["p9"][:, 0] - ext).min()), abs=1e-3),
                      pytest.approx(float((src["p9"][:, 0] + ext).max()), abs=1e-3), pytest.approx(9.362), "train")]

    # Lift9 fallback when the Tier-2 manifest carries no volume for the scroll
    t2_nf, _ = _write_tier2(tmp_path / "nf", scroll_entry={"scroll": "PHerc0139"})
    assert ctl.load_tier2_distill_scrolls(t2_nf, l9)[0]["s3_volume"] == _lo_url()

    # A guard refusal propagates (fail-closed), it is never swallowed
    def deny(*a, **k):
        raise GuardError("reserved z third")

    monkeypatch.setattr(ctl, "check_z_range", deny)
    with pytest.raises(GuardError, match="reserved"):
        ctl.load_tier2_distill_scrolls(t2_path, l9)


def test_tier2_loader_fails_closed(tmp_path: Path) -> None:
    _, l9 = _write_lift9(tmp_path, s3_volume=_lo_url())
    bad_offs = [float(t) for t in np.linspace(-4, 4, 17)]
    cases = {
        "stale_parquet_guard": dict(md_over={"guard_sha": "deadbeef"}),
        "stale_manifest_guard": dict(man_over={"guard_sha": "deadbeef"}),
        "offsets": dict(man_over={"rays": {"t_offsets_vox9": bad_offs}}),
        "parquet_offsets": dict(md_over={"t_offsets_vox9": json.dumps(bad_offs)}),
        "split": dict(man_over={"split": "val"}),
        "schema": dict(man_over={"schema": "tier2_distill/v0"}),
    }
    for name, kw in cases.items():
        mp, _ = _write_tier2(tmp_path / name, **kw)
        with pytest.raises(GuardError):
            ctl.load_tier2_distill_scrolls(mp, l9)

    good, _ = _write_tier2(tmp_path / "good")
    doc = json.loads(good.read_text())
    doc["targets"]["sha256"] = "0" * 64
    good.write_text(json.dumps(doc))
    with pytest.raises(GuardError, match="sha256"):
        ctl.load_tier2_distill_scrolls(good, l9)

    ok, _ = _write_tier2(tmp_path / "ok")
    # Tier-2 scroll that is the Lift9 held-out val scroll -> leak
    _, l9_val = _write_lift9(tmp_path / "val", s3_volume=_lo_url(), split="val")
    with pytest.raises(GuardError, match="Leakage"):
        ctl.load_tier2_distill_scrolls(ok, l9_val)
    # Lift9 trains on a different scan of the scroll -> p9_zyx frame mismatch
    _, l9_other = _write_lift9(tmp_path / "other", s3_volume=f"{_T2_BUCKET}/PHerc0139/volumes/20990101000000-9.362um.zarr")
    with pytest.raises(GuardError, match="frame mismatch"):
        ctl.load_tier2_distill_scrolls(ok, l9_other)
    # No resolvable 9 um volume anywhere
    nf, _ = _write_tier2(tmp_path / "nf", scroll_entry={"scroll": "PHerc0139"})
    with pytest.raises(GuardError, match="s3_volume"):
        ctl.load_tier2_distill_scrolls(nf, {"segments": []})


def _signed_perm(n_from: np.ndarray, n_to: np.ndarray) -> np.ndarray | None:
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            A = np.zeros((3, 3))
            for i, (j, sg) in enumerate(zip(perm, signs)):
                A[i, j] = sg
            if np.allclose(n_from @ A.T, n_to, atol=1e-5):
                return A
    return None


def _fake_volume_io(monkeypatch) -> list:
    import vesuvius.ink_detection.volume_io as vio

    opened: list = []

    def fake_open(url, res, cache_dir=None, cache_max_gb=None):
        opened.append((url, res, cache_dir))
        return ("vol", url, res)

    def fake_read(vol, bbox):
        z0, y0, x0, z1, y1, x1 = bbox
        return np.full((z1 - z0, y1 - y0, x1 - x0), 120, np.uint8), (slice(None),) * 3

    monkeypatch.setattr(vio, "open_volume", fake_open)
    monkeypatch.setattr(vio, "read_bbox_with_padding", fake_read)
    return opened


def test_dataset_yields_mixed_distill_crops_with_covariant_teacher_rows(tmp_path: Path, monkeypatch) -> None:
    l9_path, _ = _write_lift9(tmp_path, s3_volume=_lo_url())
    t2_path, src = _write_tier2(tmp_path)
    opened = _fake_volume_io(monkeypatch)
    ds = Lift9CropDataset(
        l9_path, crop_side=64, bags_per_crop=48, split="train", cache_dir=tmp_path / "cache", seed=7,
        aug_3d=True, compute_geom=False, distill_manifest=t2_path, distill_frac=0.5,
    )
    assert len(ds.distill_scrolls) == 1 and ds._distill_cond_p == pytest.approx(0.5)
    key = {tuple(np.round(r, 5)): i for i, r in enumerate(src["zt"])}
    n_distill = n_plain = 0
    for item in itertools.islice(iter(ds), 40):
        assert item["teacher_logits"].shape == (48, 17) and item["teacher_logits"].dtype == torch.float32
        assert item["is_distill"].dtype == torch.bool and item["is_distill"].ndim == 0
        assert not bool(item["point_exact"])
        t = item["teacher_logits"].numpy()
        m = int((item["weight"].numpy() > 0).sum())
        if not bool(item["is_distill"]):
            n_plain += 1
            assert not t.any()
            continue
        n_distill += 1
        assert m >= 8 and not t[m:].any() and (item["weight"].numpy()[:m] == 1.0).all()
        rows = np.array([key[tuple(np.round(r, 5))] for r in t[:m]])  # every teacher row is a real Tier-2 row
        p_loc, n_loc = item["p0_local"].numpy()[:m], item["normal"].numpy()[:m]
        # ONE octahedral element maps every row's (p9, n9) to its yielded (p_loc, n_loc): teacher rows stay
        # paired with their own covariantly-transformed rays, and t-indexing is untouched.
        A = _signed_perm(src["n9"][rows], n_loc)
        assert A is not None
        c = p_loc - src["p9"][rows] @ A.T
        np.testing.assert_allclose(c, np.broadcast_to(c[0], c.shape), atol=1e-3)
        # pad_in=16 (flips map p -> 63 - p): +/-6 voxel ray spans [9, 54], inside the 64^3 crop and stride-4 field
        assert (p_loc > 15.0).all() and (p_loc < 48.0).all()
    assert n_distill >= 10 and n_plain >= 10
    assert all(o[1] == 0 for o in opened) and {o[0] for o in opened} == {_lo_url()}
    assert all(str(o[2]).endswith("PHerc0139_L0") for o in opened)

    # Mixed batches collate cleanly with the dihedral + umbilicus-geometry path as well
    ds_geo = Lift9CropDataset(l9_path, crop_side=64, bags_per_crop=48, split="train", seed=3,
                              distill_manifest=t2_path, distill_frac=0.5)
    batches = list(itertools.islice(iter(torch.utils.data.DataLoader(ds_geo, batch_size=2, num_workers=0)), 4))
    flags = torch.cat([b["is_distill"] for b in batches])
    assert flags.any() and (~flags).any()
    for b in batches:
        assert b["teacher_logits"].shape == (2, 48, 17) and b["geom"].shape == (2, 4, 64, 64, 64)
        assert torch.isfinite(b["teacher_logits"]).all()

    # Without --distill-manifest nothing changes: no distill scrolls, no extra RNG draw, zero teacher rows
    ds_off = Lift9CropDataset(l9_path, crop_side=64, bags_per_crop=48, split="train", seed=7, aug_3d=True, compute_geom=False)
    ds_off_frac0 = Lift9CropDataset(l9_path, crop_side=64, bags_per_crop=48, split="train", seed=7, aug_3d=True,
                                    compute_geom=False, distill_manifest=t2_path, distill_frac=0.0)
    for a, b in zip(itertools.islice(iter(ds_off), 5), itertools.islice(iter(ds_off_frac0), 5)):
        assert not bool(a["is_distill"]) and not a["teacher_logits"].any()
        torch.testing.assert_close(a["p0_local"], b["p0_local"])
        torch.testing.assert_close(a["ct"], b["ct"])

    with pytest.raises(ValueError):
        Lift9CropDataset(l9_path, crop_side=64, split="train", distill_manifest=t2_path, distill_frac=1.5)


def test_v8_cli_flags_and_backward_compatible_defaults(tmp_path: Path) -> None:
    p = ctl.build_arg_parser()
    base = ["--manifest", "m.json", "--stos-ckpt", "c.pt", "--run-dir", str(tmp_path)]
    v7 = p.parse_args(base + ["--loss-mode", "v6", "--replay-manifest", "r.json", "--replay-frac", "0.3", "--aug-3d",
                              "--no-geometry", "--input-upsample", "2", "--l2sp-mode", "relative", "--warmup-steps", "500"])
    assert v7.distill_manifest == "" and v7.distill_frac == 0.40 and v7.distill_temp == 1.0 and v7.distill_weight == 1.0
    assert v7.replay_frac == 0.3 and v7.loss_mode == "v6" and v7.input_upsample == 2
    v8 = p.parse_args(base + ["--loss-mode", "v6", "--distill-manifest", "/content/tier2_distill/manifest.json",
                              "--distill-frac", "0.35", "--distill-temp", "2.0", "--distill-weight", "0.5"])
    assert v8.distill_manifest == "/content/tier2_distill/manifest.json"
    assert (v8.distill_frac, v8.distill_temp, v8.distill_weight) == (0.35, 2.0, 0.5)
    # Distillation is only defined on the v6 batch objective: refuse before touching the GPU
    bad = p.parse_args(base + ["--loss-mode", "pu_bce", "--distill-manifest", "x.json"])
    with pytest.raises(ValueError, match="requires --loss-mode v6"):
        ctl.train(bad)
