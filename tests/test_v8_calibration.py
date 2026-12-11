"""Tests for the v8 calibration patch (docs/FABLE_V8_CALIBRATION_AND_DESIGN.md)."""
import itertools, json
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, pytest, torch
import torch.nn.functional as F
import linc_vesuvius.colab_train_lift9 as ctl
from linc_vesuvius.colab_train_lift9 import Lift9CropDataset
from linc_vesuvius.guard import guard_sha
from linc_vesuvius.mil_model import (OFFSETS_VOX9, PriorEMA, ScoreMemoryBank, lift9_v6_batch_loss, lift9_v8_distill_loss,
                                     sample_normal_ray_logits)
try:
    from tests.test_colab_script import _fake_volume_io, _lo_url, _tier2_builder, _write_lift9, _write_tier2
except ModuleNotFoundError:
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("_test_colab_script", Path(__file__).with_name("test_colab_script.py"))
    _mod = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_mod)
    _fake_volume_io, _lo_url, _tier2_builder, _write_lift9, _write_tier2 = (
        _mod._fake_volume_io, _mod._lo_url, _mod._tier2_builder, _mod._write_lift9, _mod._write_tier2,
    )


def _crop(frac, seed, n=300):
    g = torch.Generator().manual_seed(seed)
    lg = (torch.randn(1, 1, 16, 16, 16, generator=g) * 2 - 5).requires_grad_(True)
    p0 = torch.rand(1, n, 3, generator=g) * 8 + 4
    nr = torch.zeros(1, n, 3); nr[..., 1] = 1
    lab = (torch.rand(1, n, generator=g) < frac).float()
    return lg, p0, nr, lab, torch.ones(1, n)


def _v6(lg, p0, nr, lab, wt, exact, **kw):
    ones = torch.ones(lg.shape[0], 16, 16, 16)
    return lift9_v6_batch_loss(lg, ones, ones, p0, nr, lab, wt, point_exact_mask=torch.tensor(exact), class_prior_trim=0.0,
                               lambda_air=0.0, band_half=1.0, band_steps=9, **kw)


def test_bce_modes():
    for frac in (0.05, 0.9):
        lg, p0, nr, lab, wt = _crop(frac, 3)
        s = sample_normal_ray_logits(lg, p0[0], nr[0], torch.zeros(1))[0][:, 0]
        P, N = lab[0] > 0.5, lab[0] < 0.5
        legacy = _v6(lg, p0, nr, lab, wt, [True], lambda_pair=0.0)["l_mil"]
        assert float(legacy) == pytest.approx(float(0.3 * F.softplus(-s[P]).mean() + 0.7 * F.softplus(s[N]).mean()), rel=1e-5)
        plain = _v6(lg, p0, nr, lab, wt, [True], lambda_pair=0.0, bce_prior_mode="none")["l_mil"]
        ref = (F.softplus(-s[P]).sum() + F.softplus(s[N]).sum()) / len(s)
        assert float(plain) == pytest.approx(float(ref), rel=1e-5)
    # ema: class weights are fixed by the stream, so the positive share of the loss follows the crop
    ema = PriorEMA(0.99)
    for _ in range(50):
        ema.update(100.0, 300.0)
    lg, p0, nr, lab, wt = _crop(0.9, 5)
    s = sample_normal_ray_logits(lg, p0[0], nr[0], torch.zeros(1))[0][:, 0]
    P, N = lab[0] > 0.5, lab[0] < 0.5
    got = _v6(lg, p0, nr, lab, wt, [True], lambda_pair=0.0, bce_prior_mode="ema", prior_ema=ema, target_prior=0.30)["l_mil"]
    ph = (0.99 * 100.0 + 0.01 * float(P.sum())) / (0.99 * 400.0 + 0.01 * len(s))  # EMA includes this call at 1%
    a, c = 0.30 / ph, 0.70 / (1.0 - ph)
    ref = (a * F.softplus(-s[P]).sum() + c * F.softplus(s[N]).sum()) / (a * P.sum() + c * N.sum())
    assert float(got) == pytest.approx(float(ref), rel=1e-5)
    with pytest.raises(ValueError):
        _v6(lg, p0, nr, lab, wt, [True], bce_prior_mode="ema")
    with pytest.raises(ValueError):
        _v6(lg, p0, nr, lab, wt, [True], bce_prior_mode="bogus")


def test_mil_bce_weight_zero_is_shift_invariant_and_split_banks():
    lg, p0, nr, lab, wt = _crop(0.4, 7)
    kw = dict(lambda_pair=0.5, lambda_neg=0.0, lambda_loc=0.0, bce_prior_mode="none", mil_bce_weight=0.0)
    r = _v6(lg, p0, nr, lab, wt, [False], score_bank=ScoreMemoryBank(64), score_bank_exact=ScoreMemoryBank(64), **kw)
    assert float(r["l_mil"]) == 0.0 and float(r["l_pair"]) > 0.0
    r["loss"].backward()
    # rank-only Lift9: the gradient has no common-mode component (sum over the field is ~0)
    assert abs(float(lg.grad.sum())) < 1e-5 * float(lg.grad.abs().sum())
    # mixed exact + MIL crops: exact scores go to the exact bank, MIL scores to the MIL bank
    lg2 = torch.cat([_crop(0.4, 1)[0], _crop(0.4, 2)[0]]).detach()
    c1, c2 = _crop(0.4, 1), _crop(0.4, 2)
    bm, bx = ScoreMemoryBank(4096), ScoreMemoryBank(4096)
    r = _v6(lg2, torch.cat([c1[1], c2[1]]), torch.cat([c1[2], c2[2]]), torch.cat([c1[3], c2[3]]), torch.cat([c1[4], c2[4]]),
            [True, False], lambda_pair=0.5, bce_prior_mode="none", score_bank=bm, score_bank_exact=bx)
    n_exact = int(c1[3].numel()); n_mil_valid = int(r["valid_bags"]) - n_exact
    assert bx.pos_buf.numel() + bx.neg_buf.numel() == n_exact
    assert bm.pos_buf.numel() + bm.neg_buf.numel() == n_mil_valid and torch.isfinite(r["loss"])


def test_kd_cal_shift():
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(1, 1, 16, 16, 16, generator=g) - 4
    p0 = torch.rand(1, 64, 3, generator=g) * 4 + 6
    nr = torch.zeros(1, 64, 3); nr[..., 1] = 1
    offs = torch.tensor(OFFSETS_VOX9) * 0.25
    zt = sample_normal_ray_logits(lg, p0[0], nr[0], offs)[0][None]
    ones = torch.ones(1, 16, 16, 16)
    kw = dict(off_scale=0.25, lambda_air=0.0)
    r0 = lift9_v8_distill_loss(lg, ones, ones, p0, nr, zt, torch.ones(1, 64), **kw)
    assert abs(float(r0["kd_cal_shift"])) < 1e-5
    r1 = lift9_v8_distill_loss(lg + 3.0, ones, ones, p0, nr, zt, torch.ones(1, 64), **kw)
    assert 1.5 < float(r1["kd_cal_shift"]) < 3.0


def _write_tier2_multi(tmp_path: Path, n_seg: int = 12, n_rows: int = 60):
    t2 = _tier2_builder(); spec = t2.PAIRS["PHerc0139"]; rng = np.random.default_rng(1)
    rows = []
    for k in range(n_seg):
        p9 = np.stack([260.0 + rng.uniform(-9, 9, n_rows), 470.0 + rng.uniform(-9, 9, n_rows), 640.0 + rng.uniform(-9, 9, n_rows)], 1)
        n9 = rng.normal(size=(n_rows, 3)); n9 /= np.linalg.norm(n9, axis=1, keepdims=True)
        zt = rng.normal(-4.0, 0.8, size=(n_rows, 17)).astype(np.float32); zt[: n_rows // 4, 8] = 4.0 + k
        rows.append({"segment": f"seg_{k:02d}", "patch_id": np.zeros(n_rows, np.int32), "u": rng.uniform(0, 9, n_rows), "v": rng.uniform(0, 9, n_rows),
                     "p9_zyx": p9, "n9_zyx": n9, "p24_zyx": p9 * (spec.lo_um / spec.hi_um), "z_teacher_17": zt, "n_ct_valid": np.full(n_rows, 17, np.uint8)})
    out = tmp_path / "t2m"; out.mkdir(parents=True, exist_ok=True)
    offs = [float(t) for t in t2.ray_offsets()]
    md = {"schema": t2.SCHEMA, "guard_sha": guard_sha(), "split": "train", "t_offsets_vox9": json.dumps(offs)}
    info = t2.write_targets(out / "targets_train.parquet", [t2.rows_table(spec, rows)], md)
    man = {"schema": t2.SCHEMA, "guard_sha": guard_sha(), "split": "train", "rays": {"t_offsets_vox9": offs}, "targets": info,
           "scrolls": [{"scroll": spec.scroll, "lo_volume": spec.lo_volume, "lo_um": spec.lo_um, "hi_volume": spec.hi_volume, "hi_um": spec.hi_um}]}
    (out / "manifest.json").write_text(json.dumps(man))
    return out / "manifest.json", n_seg * n_rows


def test_tier2_holdout_partition_and_distill_val(tmp_path: Path, monkeypatch):
    _, l9 = _write_lift9(tmp_path, s3_volume=_lo_url())
    mp, n = _write_tier2_multi(tmp_path)
    full = ctl.load_tier2_distill_scrolls(mp, l9)
    tr = ctl.load_tier2_distill_scrolls(mp, l9, holdout_mod=6, part="train")
    ho = ctl.load_tier2_distill_scrolls(mp, l9, holdout_mod=6, part="holdout")
    assert len(full[0]["p0"]) == n and len(tr[0]["p0"]) == n * 10 // 12 and len(ho[0]["p0"]) == n * 2 // 12
    key = lambda a: {tuple(np.round(r, 4)) for r in a}
    assert not (key(tr[0]["p0"]) & key(ho[0]["p0"])) and len(key(tr[0]["p0"]) | key(ho[0]["p0"])) == n
    # held-out segments are seg_05 and seg_11 (teacher centre logit 4 + k)
    assert sorted({round(float(v)) for v in ho[0]["teacher"][:, 8] if v > 3}) == [9, 15]
    assert ctl.load_tier2_distill_scrolls(mp, l9, part="holdout") == []

    # un-augmented deterministic held-out crops + teacher-agreement metrics
    l9v_path, l9v = _write_lift9(tmp_path / "val", s3_volume=_lo_url(), split="val")
    doc = json.loads(l9v_path.read_text())
    for sg in doc["segments"]:
        sg["scroll"] = "PHerc0814"
    l9v_path.write_text(json.dumps(doc))
    _fake_volume_io(monkeypatch)
    ds = Lift9CropDataset(l9v_path, crop_side=64, bags_per_crop=48, split="val", cache_dir=tmp_path / "c", seed=3, augment=False,
                          compute_geom=False, distill_manifest=mp, distill_holdout_mod=6, distill_eval=True)
    a = list(itertools.islice(iter(ds), 3)); b = list(itertools.islice(iter(ds), 3))
    for x, y in zip(a, b):
        assert bool(x["is_distill"]) and torch.equal(x["p0_local"], y["p0_local"]) and torch.equal(x["teacher_logits"], y["teacher_logits"])
    with pytest.raises(RuntimeError, match="holdout"):
        Lift9CropDataset(l9v_path, crop_side=64, bags_per_crop=48, split="val", augment=False, compute_geom=False,
                         distill_manifest=mp, distill_holdout_mod=0, distill_eval=True)

    class Fake(torch.nn.Module):
        def native_offset_scale(self): return 0.25
        def map_native_points(self, p): return p / 4.0
        def forward(self, ct, valid, geom=None):
            return torch.zeros(ct.shape[0], 1, 16, 16, 16) - 5.0
    m = ctl._run_distill_val(Fake(), ds, torch.device("cpu"), num_crops=3)
    assert m["t2_rays"] > 0 and m["t2_kd_kl"] > 0 and 0.0 <= m["t2_auc_max"] <= 1.0 and np.isfinite(m["t2_cal_shift"])


def test_replay_manifest_sampling_and_voxel_key(tmp_path: Path, monkeypatch):
    l9_path, _ = _write_lift9(tmp_path, s3_volume=_lo_url())
    rng = np.random.default_rng(0)
    rows = []
    for sc in ("PHerc0139", "PHerc0500P2"):
        for lb in ("ink", "no_ink"):
            pts = np.stack([260 + rng.uniform(-9, 9, 200), 470 + rng.uniform(-9, 9, 200), 640 + rng.uniform(-9, 9, 200)], 1).astype(np.float32)
            rows.append({"scroll": sc, "split": "train", "label": lb, "points_zyx": pts.tolist()})
    tbl = pa.Table.from_pylist(rows).replace_schema_metadata({"guard_sha": guard_sha()})
    rd = tmp_path / "replay"; rd.mkdir()
    pq.write_table(tbl, rd / "labels_L2_train.parquet")
    man = {"guard_sha": guard_sha(), "labels_train": {"path": str(rd / "labels_L2_train.parquet")}, "scrolls": [
        {"scroll": "PHerc0139", "split": "train", "volume": "u0139", "resolution": 2, "weight": 0.95, "voxel_um_l2": 9.596},
        {"scroll": "PHerc0500P2", "split": "train", "volume": "u0500", "resolution": 2, "weight": 0.05, "voxel_um_l2": 8.86}]}
    (rd / "manifest.json").write_text(json.dumps(man))
    _fake_volume_io(monkeypatch)
    seen = []
    real = ctl.check_z_range
    monkeypatch.setattr(ctl, "check_z_range", lambda sc, a, b, v, **k: (seen.append((sc, v)), real(sc, a, b, v, **k))[1])
    ds = Lift9CropDataset(l9_path, crop_side=64, bags_per_crop=48, split="train", seed=1, aug_3d=True, compute_geom=False,
                          replay_manifest=rd / "manifest.json", replay_frac=1.0, replay_scroll_sampling="manifest")
    assert ("PHerc0500P2", 8.86) in seen and ds.replay_probs.tolist() == pytest.approx([0.95, 0.05])
    seen.clear()
    items = list(itertools.islice(iter(ds), 60))
    assert all(bool(i["point_exact"]) for i in items)
    share = np.mean([sc == "PHerc0139" for sc, _ in seen])
    assert share > 0.8


def test_v9_distill_val_within_crop_metrics_and_cli():
    """v9: within-/between-crop AUC, constant-KL floor and crop-bootstrap SD are reported; prefix renames keys."""
    from linc_vesuvius.mil_model import OFFSETS_VOX9
    g = torch.Generator().manual_seed(0)

    class Fake(torch.nn.Module):
        def native_offset_scale(self): return 0.25
        def map_native_points(self, p): return p / 4.0
        def forward(self, ct, valid, geom=None):
            # crop-constant logit = pure between-crop signal, zero within-crop signal
            noise = torch.randn(1, 1, 16, 16, 16, generator=torch.Generator().manual_seed(1)) * 1e-3   # break exact ties
            return noise + ct.mean()

    items = []
    for k in range(6):
        n = 40
        p = torch.rand(n, 3, generator=g) * 20 + 22
        nrm = torch.zeros(n, 3); nrm[:, 1] = 1.0
        t = torch.full((n, len(OFFSETS_VOX9)), -8.0)
        t[: n // 2] = 4.0 if k % 2 == 0 else -8.0          # even crops: half the rays are teacher-positive
        t[n // 4 : n // 2] = 4.0 if k % 2 == 0 else -8.0
        items.append({"ct": torch.full((64, 64, 64), float(k % 2 == 0)), "valid": torch.ones(64, 64, 64, dtype=torch.bool),
                      "p0_local": p, "normal": nrm, "weight": torch.ones(n), "teacher_logits": t})
    m = ctl._run_distill_val(Fake(), items, torch.device("cpu"), num_crops=6, n_boot=20)
    assert m["t2_crops"] == 6 and m["t2_rays"] == 240
    assert m["t2_between_max"] > 0.7 and m["t2_auc_max"] > 0.7   # pooled AUC is high ...
    assert abs(m["t2_within_max"] - 0.5) < 0.2                            # ... with zero ray-level signal
    assert m["t2_const_kl"] > 0 and np.isfinite(m["t2_auc_max_sd"]) and "t2_within_ctr_sd" in m
    m2 = ctl._run_distill_val(Fake(), items, torch.device("cpu"), num_crops=6, prefix="t2tr", n_boot=0)
    assert "t2tr_within_ctr" in m2 and "t2_auc_max" not in m2
    a = ctl.build_arg_parser().parse_args(["--manifest", "m", "--stos-ckpt", "c", "--run-dir", "r", "--select-metric", "t2_within_ctr", "--distill-train-val-crops", "32"])
    assert a.select_metric == "t2_within_ctr" and a.distill_train_val_crops == 32
