"""Contract tests for the Dec 18 release tooling.

- `scripts/export_release_checkpoint.py`: EMA-only release asset (optimizer / scheduler / raw weights dropped),
  bit-exact weights and forward parity through `eval_pherc0841._load_eval_model`, sha256 manifest + sidecar,
  byte-reproducible output, atomic writes and fail-closed refusal of hostile inputs.
- `scripts/calibrate_logit_scale.py`: the exact `--logit-scale-json` contract of `linc_vesuvius.eval_pherc0841`
  (round-tripped through `_frozen_member_weights`), sigma semantics, guard-enforced calibration scrolls (never
  PHerc0841, never its evaluation predictions / labels) and the CLI end to end on a synthetic PHerc0814 val set.

CPU only, tiny real `stos` / `Lift9ArmS` checkpoints, no network, no scroll data.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


E = _load_script("export_release_checkpoint")
C = _load_script("calibrate_logit_scale")

from linc_vesuvius import eval_pherc0841 as ev  # noqa: E402
from linc_vesuvius import guard  # noqa: E402
from linc_vesuvius.guard import GuardError  # noqa: E402
from vesuvius.ink_detection.stos.model import stos, stos_config  # noqa: E402

CPU = torch.device("cpu")
RELEASE_KEYS = {"ema_model", "step", "output_stride", "input_upsample", "use_stride2_refiner", "use_geometry",
                "source_sha256"}


# ---------------------------------------------------------------------------------------------------------------
# fixtures: tiny real checkpoints in the exact on-disk formats of upstream stos and of colab_train_lift9
# ---------------------------------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tiny_stos(path: Path, seed: int = 21, side: int = 32, update: int = 3, head_scale: float = 1.0,
              width: int = 4) -> Path:
    cfg = stos_config(widths=(width,) * 6, blocks=(1, 1, 1, 1, 1, 1), field_width=width, ink_head="linear",
                      view_side=side)
    torch.manual_seed(seed)
    m = stos(cfg)
    sd = m.state_dict()
    if head_scale != 1.0:  # a linear head scaled by k scales every logit by exactly k
        sd = {k: (v * head_scale if k.startswith("ink.") else v) for k, v in sd.items()}
    torch.save({"teacher": sd, "settings": asdict(cfg), "update": update}, path)
    return path


def tiny_training_ckpt(path: Path, base: Path, *, refiner: bool = False, with_ema: bool = True, step: int = 3000,
                       seed: int = 5) -> Path:
    """A Lift9ArmS `latest.pt` exactly as `colab_train_lift9` writes it: model + opt + sched (+ ema_model)."""
    from linc_vesuvius.colab_train_lift9 import build_arm_s_model

    arm, _ = build_arm_s_model(base, device=CPU, use_geometry=False, use_stride2_refiner=refiner)
    ema = copy.deepcopy(arm)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in arm.parameters():
            p.add_(0.05 * torch.randn_like(p))
        for p in ema.parameters():
            p.add_(0.03 * torch.randn_like(p))
    opt = torch.optim.AdamW(arm.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    loss = sum((p.float() ** 2).sum() for p in arm.parameters())
    loss.backward()
    opt.step()
    sched.step()
    payload = {
        "step": step,
        "best_auc": 0.6027,
        "output_stride": int(arm.output_stride),
        "input_upsample": 1,
        "use_stride2_refiner": bool(refiner),
        "use_geometry": False,
        "model": arm.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
    }
    if with_ema:
        payload["ema_model"] = ema.state_dict()
    torch.save(payload, path)
    return path


@pytest.fixture(scope="module")
def base_ckpt(tmp_path_factory) -> Path:
    return tiny_stos(tmp_path_factory.mktemp("base") / "tiny_base.pt")


@pytest.fixture(scope="module")
def train_ckpt(tmp_path_factory, base_ckpt) -> Path:
    return tiny_training_ckpt(tmp_path_factory.mktemp("train") / "latest_step3000.pt", base_ckpt)


@pytest.fixture(scope="module")
def exported(tmp_path_factory, base_ckpt, train_ckpt):
    out = tmp_path_factory.mktemp("rel") / "lift9_tiny_ema_release.pt"
    doc = E.export_release(train_ckpt, out, base_stos=base_ckpt, device="cpu", parity_seed=0, parity_points=2048)
    return out, doc


# ---------------------------------------------------------------------------------------------------------------
# export_release_checkpoint.py
# ---------------------------------------------------------------------------------------------------------------


def test_export_keeps_only_ema_weights_and_minimal_metadata(exported, train_ckpt):
    out, doc = exported
    src = torch.load(train_ckpt, map_location="cpu", weights_only=True)
    rel = torch.load(out, map_location="cpu", weights_only=True)  # the asset itself is pickle-safe
    assert set(rel) == RELEASE_KEYS
    assert not {"opt", "sched", "model", "best_auc", "scaler", "teacher"} & set(rel)
    for k in ("step", "output_stride", "input_upsample", "use_stride2_refiner", "use_geometry"):
        assert rel[k] == src[k] and type(rel[k]) is type(src[k])
    assert rel["source_sha256"] == _sha256(train_ckpt)
    assert doc["dropped_keys"] == sorted(set(src) - RELEASE_KEYS)  # best_auc, model, opt, sched
    assert doc["metadata"] == {k: src[k] for k in ("step", "output_stride", "input_upsample", "use_stride2_refiner",
                                                   "use_geometry")}


def test_export_weights_are_bit_identical_to_the_source_ema_not_the_raw_model(exported, train_ckpt):
    out, _ = exported
    src = torch.load(train_ckpt, map_location="cpu", weights_only=True)
    rel = torch.load(out, map_location="cpu", weights_only=True)
    assert list(rel["ema_model"]) == list(src["ema_model"])  # same keys, same order
    for k, v in src["ema_model"].items():
        w = rel["ema_model"][k]
        assert w.dtype == v.dtype and w.shape == v.shape and torch.equal(w, v), k
    differs = [k for k in src["model"] if not torch.equal(src["model"][k], src["ema_model"][k])]
    assert differs  # the fixture's raw weights differ from its EMA: the asset really is the EMA


def test_export_forward_parity_is_exactly_zero_through_the_evaluator_loader(exported, train_ckpt, base_ckpt):
    out, doc = exported
    par = doc["parity"]
    assert par["state_dict_bit_exact"] is True and par["loaded_state_dict_bit_exact"] is True
    for key in ("field_max_abs_diff", "dense_logit_max_abs_diff", "point_logit_max_abs_diff",
                "source_repeat_max_abs_diff"):
        assert par[key] == 0.0, key
    assert par["cube_side"] == 32 and par["points"] == 2048 and 0.0 < par["valid_fraction"] < 1.0
    # independent re-check with the evaluator's own loader and forward
    from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity

    a = ev._load_eval_model(train_ckpt, device=CPU, base_stos_ckpt=base_ckpt)
    b = ev._load_eval_model(out, device=CPU, base_stos_ckpt=base_ckpt)
    assert a[2:6] == b[2:6]  # view side, field stride, input upsample, step
    g = torch.Generator().manual_seed(123)
    raw = torch.randint(1, 256, (32, 32, 32), generator=g, dtype=torch.uint8)
    valid = tile_validity(raw, MASK_TILE)[None]
    ct = torch.where(valid, normalize_raw_ct(raw[None]), 0.0)
    with torch.no_grad():
        assert torch.equal(a[6](ct, valid), b[6](ct, valid))


@pytest.mark.parametrize("refiner", [False, True])
def test_export_parity_holds_for_stride2_refiner_checkpoints(tmp_path, refiner):
    base = tiny_stos(tmp_path / "base8.pt", seed=9, width=8)  # the refiner's GroupNorm(8, C) needs C % 8 == 0
    src = tiny_training_ckpt(tmp_path / "latest.pt", base, refiner=refiner, step=1250)
    doc = E.export_release(src, tmp_path / "rel.pt", base_stos=base, device="cpu", parity_points=512)
    rel = torch.load(tmp_path / "rel.pt", weights_only=True)
    assert rel["use_stride2_refiner"] is refiner and rel["output_stride"] == (2 if refiner else 4)
    assert any(k.startswith("refiner.") for k in rel["ema_model"]) is refiner
    assert doc["parity"]["point_logit_max_abs_diff"] == 0.0 and doc["parity"]["field_stride"] == (2 if refiner else 4)


def test_export_sha256_manifest_and_sidecar_describe_the_file(exported, train_ckpt):
    out, doc = exported
    sha = _sha256(out)
    man = json.loads(E.manifest_path(out).read_text())
    assert man == json.loads(json.dumps(doc))
    assert man["format"] == E.MANIFEST_FORMAT
    assert man["file"] == out.name and man["sha256"] == sha and man["size_bytes"] == out.stat().st_size
    assert man["source"]["sha256"] == _sha256(train_ckpt)
    assert man["source"]["size_bytes"] == train_ckpt.stat().st_size
    assert man["source"]["name"] == f"{train_ckpt.parent.name}/{train_ckpt.name}"  # no absolute machine paths
    assert man["ema_state"]["tensors"] == len(torch.load(out, weights_only=True)["ema_model"])
    assert E.sidecar_path(out).read_text() == f"{sha}  {out.name}\n"  # `sha256sum -c` / `shasum -a 256 -c` format
    text = E.manifest_path(out).read_text()
    assert "/Users/" not in text and "/Volumes/" not in text and str(train_ckpt.parent.parent) not in text
    assert E.verify_release(out)["sha256"] == sha


def test_export_is_byte_reproducible_and_strips_the_optimizer(tmp_path, train_ckpt, base_ckpt, exported):
    out, doc = exported
    again = tmp_path / "again.pt"
    E.export_release(train_ckpt, again, base_stos=base_ckpt, device="cpu", parity_points=256)
    assert _sha256(again) == _sha256(out)  # same source -> same asset bytes -> a stable published sha256
    assert out.stat().st_size < 0.6 * train_ckpt.stat().st_size  # model + Adam moments dropped
    assert doc["size_ratio"] == pytest.approx(out.stat().st_size / train_ckpt.stat().st_size, abs=1e-6)


def test_export_cli_end_to_end_and_verify_detects_tampering(tmp_path, train_ckpt, base_ckpt, capsys):
    out = tmp_path / "cli" / "rel.pt"  # parent is created
    rc = E.main(["--src", str(train_ckpt), "--out", str(out), "--base-stos", str(base_ckpt), "--device", "cpu",
                 "--parity-points", "256"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert _sha256(out) in printed and "max |diff| = 0.0" in printed
    assert E.main(["--verify", str(out)]) == 0
    with open(out, "ab") as fh:  # one appended byte: sha256 no longer matches the manifest / sidecar
        fh.write(b"\0")
    assert E.main(["--verify", str(out)]) == 2


def _evil_pickle(path: Path, marker: Path) -> Path:
    class Evil:
        def __reduce__(self):
            return (Path.touch, (marker,))

    torch.save({"ema_model": {"stos.w": torch.zeros(1)}, "payload": Evil()}, path)
    return path


def _mutated(path: Path, src: Path, fn) -> Path:
    ck = torch.load(src, map_location="cpu", weights_only=True)
    torch.save(fn(ck), path)
    return path


def _with(ck: dict, **kw) -> dict:
    ck.update(kw)
    return ck


def _drop(ck: dict, key: str) -> dict:
    ck.pop(key)
    return ck


def _ema_set(ck: dict, key: str, value) -> dict:
    ck["ema_model"][key] = value
    return ck


def _ema_nan(ck: dict) -> dict:
    k = next(iter(ck["ema_model"]))
    ck["ema_model"][k] = ck["ema_model"][k].clone().fill_(float("nan"))
    return ck


HOSTILE = {
    "native_stos_teacher": lambda tmp, src, base: base,
    "no_ema_model": lambda tmp, src, base: _mutated(tmp / "x.pt", src, lambda ck: _drop(ck, "ema_model")),
    "ema_not_a_dict": lambda tmp, src, base: _mutated(tmp / "x.pt", src, lambda ck: _with(ck, ema_model=[1, 2])),
    "empty_ema": lambda tmp, src, base: _mutated(tmp / "x.pt", src, lambda ck: _with(ck, ema_model={})),
    "non_tensor_weight": lambda tmp, src, base: _mutated(tmp / "x.pt", src, lambda ck: _ema_set(ck, "stos.extra", 3)),
    "nan_weight": lambda tmp, src, base: _mutated(tmp / "x.pt", src, _ema_nan),
    "foreign_key_prefix": lambda tmp, src, base: _mutated(
        tmp / "x.pt", src, lambda ck: _ema_set(ck, "evil.weight", torch.zeros(2))),
    "missing_metadata": lambda tmp, src, base: _mutated(tmp / "x.pt", src, lambda ck: _drop(ck, "use_geometry")),
    "bad_metadata_type": lambda tmp, src, base: _mutated(tmp / "x.pt", src, lambda ck: _with(ck, step="3000")),
    "bool_as_stride": lambda tmp, src, base: _mutated(tmp / "x.pt", src, lambda ck: _with(ck, output_stride=True)),
    "flags_contradict_keys": lambda tmp, src, base: _mutated(
        tmp / "x.pt", src, lambda ck: _ema_set(ck, "refiner.proj.weight", torch.zeros(1, 4, 1, 1, 1))),
    "geometry_flag_without_film": lambda tmp, src, base: _mutated(
        tmp / "x.pt", src, lambda ck: _with(ck, use_geometry=True)),
    "top_level_list": lambda tmp, src, base: (torch.save([1, 2, 3], tmp / "x.pt"), tmp / "x.pt")[1],
    "truncated_file": lambda tmp, src, base: (
        (tmp / "x.pt").write_bytes(src.read_bytes()[: src.stat().st_size // 3]), tmp / "x.pt")[1],
    "empty_file": lambda tmp, src, base: ((tmp / "x.pt").write_bytes(b""), tmp / "x.pt")[1],
    "directory": lambda tmp, src, base: ((tmp / "d.pt").mkdir(), tmp / "d.pt")[1],
}


@pytest.mark.parametrize("case", sorted(HOSTILE))
def test_export_refuses_hostile_sources_and_writes_nothing(tmp_path, train_ckpt, base_ckpt, case):
    src = HOSTILE[case](tmp_path, train_ckpt, base_ckpt)
    out = tmp_path / "out" / "rel.pt"
    with pytest.raises(E.ExportError):
        E.export_release(src, out, base_stos=base_ckpt, device="cpu", parity_points=64)
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())
    rc = E.main(["--src", str(src), "--out", str(out), "--base-stos", str(base_ckpt), "--device", "cpu"])
    assert rc == 2 and not out.exists()


def test_export_refuses_code_execution_pickles_without_running_them(tmp_path, base_ckpt):
    marker = tmp_path / "pwned"
    src = _evil_pickle(tmp_path / "evil.pt", marker)
    with pytest.raises(E.ExportError, match="weights_only"):
        E.export_release(src, tmp_path / "rel.pt", base_stos=base_ckpt, device="cpu")
    assert not marker.exists() and not (tmp_path / "rel.pt").exists()


def test_export_refuses_re_exporting_a_release_asset(exported, tmp_path, base_ckpt):
    out, _ = exported
    with pytest.raises(E.ExportError, match="already a release"):
        E.export_release(out, tmp_path / "again.pt", base_stos=base_ckpt, device="cpu")


def test_export_refuses_unsafe_outputs(tmp_path, train_ckpt, base_ckpt, exported):
    out, _ = exported
    before = _sha256(out)
    with pytest.raises(E.ExportError, match="exists"):  # no silent overwrite
        E.export_release(train_ckpt, out, base_stos=base_ckpt, device="cpu")
    assert _sha256(out) == before
    with pytest.raises(E.ExportError, match="source"):  # never overwrite the training checkpoint
        E.export_release(train_ckpt, train_ckpt, base_stos=base_ckpt, device="cpu", force=True)
    link = tmp_path / "link.pt"
    link.symlink_to(tmp_path / "elsewhere.pt")
    with pytest.raises(E.ExportError, match="symlink"):
        E.export_release(train_ckpt, link, base_stos=base_ckpt, device="cpu", force=True)
    assert not (tmp_path / "elsewhere.pt").exists()


def test_export_parity_failure_leaves_no_asset_behind(tmp_path, train_ckpt, base_ckpt, monkeypatch):
    real = ev._load_eval_model
    calls = {"n": 0}

    def perturbed(path, **kw):  # the second load (the candidate asset) computes a slightly different field
        res = list(real(path, **kw))
        calls["n"] += 1
        if Path(path).name != Path(train_ckpt).name:
            fwd = res[6]
            res[6] = lambda ct, val, f=fwd: f(ct, val) + 1e-6
        return tuple(res)

    monkeypatch.setattr(ev, "_load_eval_model", perturbed)
    out = tmp_path / "rel.pt"
    with pytest.raises(E.ExportError, match="parity"):
        E.export_release(train_ckpt, out, base_stos=base_ckpt, device="cpu", parity_points=128)
    assert calls["n"] >= 2
    assert not out.exists() and not E.manifest_path(out).exists() and not E.sidecar_path(out).exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == []  # no temp files either


# ---------------------------------------------------------------------------------------------------------------
# calibrate_logit_scale.py
# ---------------------------------------------------------------------------------------------------------------


def _stats(sigma: float) -> dict:
    return {"sigma": sigma, "mean": -2.0, "n": 9000, "sigma_band_max": sigma, "sigma_point": sigma}


def test_logit_scale_json_is_exactly_what_eval_pherc0841_consumes(tmp_path):
    ckpts = [Path("/x/stos-25.57m-linear-fs4.pt"), Path("/y/lift9_v8b_ema_release.pt")]
    names = [c.name for c in ckpts]  # the evaluator keys members by basename
    doc = C.build_logit_scale_doc({names[0]: _stats(4.0), names[1]: _stats(1.0)}, ["PHerc0814"], {"seed": 819})
    path = C.write_logit_scale_json(tmp_path / "logit_scale.json", doc)
    raw = json.loads(path.read_text())
    assert raw["_meta"]["calibration_scrolls"] == ["PHerc0814"] and raw["_meta"]["format"] == C.FORMAT
    assert set(raw) == {"_meta", *names} and raw[names[1]]["sigma"] == 1.0
    w = ev._frozen_member_weights(names, None, path)
    np.testing.assert_allclose(w, [0.2, 0.8])  # w_m / sigma_m, normalised
    w2 = ev._frozen_member_weights(names, [0.75, 0.25], path)
    np.testing.assert_allclose(w2, np.array([0.75 / 4.0, 0.25 / 1.0]) / (0.75 / 4.0 + 0.25))
    np.testing.assert_allclose(C.check_logit_scale_doc(path, names), w)
    assert "NaN" not in path.read_text() and "Infinity" not in path.read_text()


@pytest.mark.parametrize("scrolls", [["PHerc0841"], ["0841"], ["pherc 0841"], ["PHerc0814", "PHerc0841"]])
def test_calibration_scrolls_never_include_the_evaluation_scroll(scrolls):
    with pytest.raises(GuardError):
        C.check_calibration_scrolls(scrolls)
    with pytest.raises(GuardError):
        C.build_logit_scale_doc({"a.pt": _stats(1.0)}, scrolls, {})


@pytest.mark.parametrize("scrolls", [[], ["PHerc0000"], ["not a scroll"], sorted(guard.RESERVED_REGIONS)[:1]])
def test_calibration_scrolls_must_be_known_clean_training_scrolls(scrolls):
    with pytest.raises(GuardError):
        C.check_calibration_scrolls(scrolls)


def test_logit_scale_doc_refuses_bad_names_and_degenerate_sigmas(tmp_path):
    for bad in ({"_meta": _stats(1.0)}, {"a.pt": _stats(0.0)}, {"a.pt": _stats(float("nan"))},
                {"a.pt": _stats(-1.0)}, {"a.pt": _stats(float("inf"))}, {"dir/a.pt": _stats(1.0)}, {}):
        with pytest.raises(C.CalibrationError):
            C.build_logit_scale_doc(bad, ["PHerc0814"], {})
    with pytest.raises(C.CalibrationError, match="duplicate"):
        C.member_names([Path("/a/latest_step3000.pt"), Path("/b/latest_step3000.pt")])
    assert C.member_names([Path("/a/x.pt"), Path("/b/y.pt")]) == ["x.pt", "y.pt"]


def test_summarize_logits_is_the_population_std_of_finite_values():
    rng = np.random.default_rng(0)
    x = rng.normal(-2.0, 3.0, size=5000)
    s = C.summarize_logits(x, min_points=100)
    assert s["sigma"] == pytest.approx(float(np.std(x)), rel=1e-12) and s["n"] == 5000
    assert s["mean"] == pytest.approx(float(np.mean(x)), rel=1e-12)
    with pytest.raises(C.CalibrationError):
        C.summarize_logits(x[:50], min_points=100)
    with pytest.raises(C.CalibrationError):
        C.summarize_logits(np.full(500, 1.5), min_points=100)  # sigma 0 cannot normalise anything
    with pytest.raises(C.CalibrationError):
        C.summarize_logits(np.r_[x, np.nan], min_points=100)


class _NoLabels(dict):
    def __getitem__(self, key):
        if key == "label":
            raise AssertionError("calibration must never read labels")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == "label":
            raise AssertionError("calibration must never read labels")
        return super().get(key, default)


def _crop(side: int = 32, n: int = 64, seed: int = 0, masked_slab: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    raw = rng.integers(1, 256, size=(side, side, side), dtype=np.uint8)
    if masked_slab:
        raw[:, :8, :] = 0
    valid = np.zeros_like(raw, dtype=bool)
    holds = raw.reshape(side, side // 8, 8, side // 8, 8).max(axis=(2, 4)) != 0
    valid[:] = np.repeat(np.repeat(holds, 8, axis=1), 8, axis=2)
    p = rng.uniform(side * 0.3, side * 0.7, size=(n, 3)).astype(np.float32)
    nv = rng.normal(size=(n, 3)).astype(np.float32)
    nv /= np.linalg.norm(nv, axis=1, keepdims=True)
    w = np.ones(n, dtype=np.float32)
    w[-4:] = 0.0  # padding rows (mask 0) are never scored
    return _NoLabels(ct=torch.from_numpy(raw.astype(np.float32) / 255.0)[None], valid=torch.from_numpy(valid)[None],
                     p0_local=torch.from_numpy(p)[None], normal=torch.from_numpy(nv)[None],
                     weight=torch.from_numpy(w)[None], label=object())


def test_sigma_scales_exactly_with_the_head_and_points_are_paired(tmp_path):
    a = tiny_stos(tmp_path / "a.pt", seed=3)
    b = tiny_stos(tmp_path / "b.pt", seed=3, head_scale=3.0)  # identical features, logits x3
    models = C.load_members([a, b], base_stos=None, device=CPU)
    crops = [_crop(seed=s) for s in range(3)]
    logits, info = C.collect_member_logits(models, crops, core_frac=1.0, autocast=False)
    assert logits["a.pt"].shape == logits["b.pt"].shape and logits["a.pt"].shape[1] == 9  # (points, offsets)
    np.testing.assert_allclose(logits["b.pt"], 3.0 * logits["a.pt"], rtol=1e-5, atol=1e-5)
    assert info["crops"] == 3 and info["points"] == logits["a.pt"].shape[0] and info["points"] <= 3 * 60
    sa = C.summarize_logits(logits["a.pt"], min_points=10)
    sb = C.summarize_logits(logits["b.pt"], min_points=10)
    assert sb["sigma"] == pytest.approx(3.0 * sa["sigma"], rel=1e-5)
    assert sb["sigma_band_max"] == pytest.approx(3.0 * sa["sigma_band_max"], rel=1e-5)
    doc = C.build_logit_scale_doc({"a.pt": sa, "b.pt": sb}, ["PHerc0814"], {})
    path = C.write_logit_scale_json(tmp_path / "s.json", doc)
    np.testing.assert_allclose(ev._frozen_member_weights(["a.pt", "b.pt"], None, path), [0.75, 0.25], rtol=1e-5)


def test_band_logits_match_the_evaluator_sampling_path(tmp_path):
    from vesuvius.ink_detection.stos.model import ink_logits, sample_field

    a = tiny_stos(tmp_path / "a.pt", seed=4)
    (m,) = C.load_members([a], base_stos=None, device=CPU)
    crop = _crop(seed=7, masked_slab=False)
    logits, info = C.collect_member_logits([m], [crop], core_frac=1.0, autocast=False)
    p = crop["p0_local"][0].numpy().astype(np.float64)[:-4]
    n = crop["normal"][0].numpy().astype(np.float64)[:-4]
    with torch.no_grad():
        field = m.fwd(crop["ct"], crop["valid"])
        q = p[:, None, :] + np.arange(-4, 5, dtype=np.float64)[None, :, None] * n[:, None, :]
        ref = ink_logits(m.head, sample_field(field[0].float(), torch.from_numpy(q.reshape(-1, 3).astype(np.float32)),
                                              m.stride)).float().numpy().reshape(len(p), 9)
    keep = info["kept_index"][0]
    np.testing.assert_allclose(logits["a.pt"], ref[keep], rtol=0, atol=1e-6)


def _write_lift9_val_manifest(root: Path, *, scroll: str = "PHerc0814", split: str = "val", extra_segments=(),
                              n: int = 3000, shape=(64, 64, 64), url: str | None = None) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(1)
    # dense enough that every 32^3 val crop holds >= 8 bags in its core (the dataset skips sparser crops)
    pts = rng.uniform(18, shape[0] - 18, size=(n, 3)).astype(np.float32)
    nv = rng.normal(size=(n, 3)).astype(np.float32)
    nv /= np.linalg.norm(nv, axis=1, keepdims=True)
    tbl = pa.table({"p0_z": pts[:, 0], "p0_y": pts[:, 1], "p0_x": pts[:, 2], "n_z": nv[:, 0], "n_y": nv[:, 1],
                    "n_x": nv[:, 2], "label": (rng.random(n) < 0.3).astype(np.float32),
                    "mask": np.ones(n, dtype=np.float32)})
    tbl = tbl.replace_schema_metadata({"guard_sha": guard.guard_sha()})
    root.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, root / "seg.parquet")
    seg = {"status": "ok", "split": split, "scroll": scroll, "segment": "20250101000000", "parquet": str(root / "seg.parquet"),
           "voxel_um": 9.362, "volume_shape_zyx": list(shape),
           "s3_volume": url or f"s3://bucket/{scroll}/volumes/fake.zarr"}
    man = {"guard_sha": guard.guard_sha(), "segments": [seg, *extra_segments]}
    (root / "manifest.json").write_text(json.dumps(man))
    return root / "manifest.json"


@pytest.fixture
def fake_volume(monkeypatch):
    from vesuvius.ink_detection import volume_io

    vol = np.random.default_rng(2).integers(1, 256, size=(64, 64, 64), dtype=np.uint8)
    opened = []

    def open_volume(path, resolution, *a, **kw):
        opened.append(str(path))
        return vol

    monkeypatch.setattr(volume_io, "open_volume", open_volume)
    return opened


def test_calibrate_cli_end_to_end_on_a_synthetic_pherc0814_val_split(tmp_path, base_ckpt, train_ckpt, fake_volume,
                                                                     capsys):
    man = _write_lift9_val_manifest(tmp_path / "lift9")
    rel = tmp_path / "lift9_tiny_ema_release.pt"
    E.export_release(train_ckpt, rel, base_stos=base_ckpt, device="cpu", parity_points=64)
    out = tmp_path / "results" / "logit_scale.json"
    rc = C.main(["--checkpoints", str(base_ckpt), str(rel), "--base-stos", str(base_ckpt), "--lift9-manifest",
                 str(man), "--crop-side", "32", "--bags-per-crop", "64", "--n-crops", "4", "--seed", "819",
                 "--core-frac", "1.0", "--min-points", "20", "--device", "cpu", "--out", str(out)])
    assert rc == 0, capsys.readouterr()
    doc = json.loads(out.read_text())
    assert doc["_meta"]["calibration_scrolls"] == ["PHerc0814"] and doc["_meta"]["split"] == "val"
    assert doc["_meta"]["labels_read"] is False and doc["_meta"]["source"]["crops"] == 4
    assert doc["_meta"]["guard_sha"] == guard.guard_sha()
    assert doc[base_ckpt.name]["checkpoint_sha256"] == _sha256(base_ckpt)
    assert doc[rel.name]["checkpoint_sha256"] == _sha256(rel)
    names = [base_ckpt.name, rel.name]
    w = ev._frozen_member_weights(names, None, out)
    sig = np.array([doc[n]["sigma"] for n in names])
    np.testing.assert_allclose(w, (1 / sig) / (1 / sig).sum())
    assert fake_volume and all("PHerc0814" in u for u in fake_volume)
    assert str(tmp_path) not in out.read_text()  # basenames only: publishable under results/


def _no_model_loads(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a model was loaded before the guard refused the inputs")

    monkeypatch.setattr(ev, "_load_eval_model", boom)


def test_calibrate_refuses_a_val_split_on_pherc0841_before_loading_any_model(tmp_path, base_ckpt, monkeypatch):
    _no_model_loads(monkeypatch)
    man = _write_lift9_val_manifest(tmp_path / "m", scroll="PHerc0841")
    with pytest.raises(GuardError, match="PHerc0841"):
        C.load_val_manifest(man)
    out = tmp_path / "o.json"
    assert C.main(["--checkpoints", str(base_ckpt), "--lift9-manifest", str(man), "--out", str(out)]) == 2
    assert not out.exists()


def test_calibrate_refuses_manifests_that_reference_pherc0841_anywhere(tmp_path, base_ckpt, monkeypatch):
    _no_model_loads(monkeypatch)
    hidden = {"status": "ok", "split": "train", "scroll": "PHerc0139", "segment": "x", "parquet": "missing.parquet",
              "voxel_um": 9.362, "volume_shape_zyx": [1, 1, 1],
              "s3_volume": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/v.zarr"}
    man = _write_lift9_val_manifest(tmp_path / "m", extra_segments=[hidden])
    with pytest.raises(GuardError, match="PHerc0841"):
        C.load_val_manifest(man)
    vol_id = guard._MANIFEST["eval_only_scrolls"]["PHerc0841"]["volume_9um"]
    man2 = _write_lift9_val_manifest(tmp_path / "m2", url=f"s3://bucket/PHerc0814/volumes/{vol_id}-x.zarr")
    with pytest.raises(GuardError):
        C.load_val_manifest(man2)
    out = tmp_path / "o.json"
    assert C.main(["--checkpoints", str(base_ckpt), "--lift9-manifest", str(man), "--out", str(out)]) == 2
    assert not out.exists()


def test_calibrate_refuses_pherc0841_evaluation_predictions_and_labels(tmp_path, base_ckpt, monkeypatch):
    _no_model_loads(monkeypatch)
    seg = {"point_logits": np.zeros(4), "band_max_logits": np.zeros(4), "labels": np.array([0, 1, 0, 1], bool),
           "block_ids": np.zeros(4, np.int64), "mesh_yx": np.zeros((4, 2), np.int64),
           "block_zyx": np.zeros((1, 3), np.int64)}
    preds = ev.write_preds_npz(tmp_path / "v8b_step3000_ema.npz", {"20260220213127-w00": seg}, {"scan": "9.366um"})
    with pytest.raises(GuardError, match="PHerc0841"):
        C.load_val_manifest(preds)
    renamed = tmp_path / "manifest.json"
    shutil.copy(preds, renamed)  # the content, not the file name, is what is refused
    with pytest.raises(GuardError, match="PHerc0841"):
        C.load_val_manifest(renamed)
    bench = tmp_path / "official_blend.json"
    bench.write_text(json.dumps({"results": [{"checkpoint": "x.pt", "scan": "9.366um", "segments": {}}]}))
    with pytest.raises(GuardError, match="PHerc0841"):
        C.load_val_manifest(bench)
    out = tmp_path / "o.json"
    for bad in (preds, renamed, bench):
        assert C.main(["--checkpoints", str(base_ckpt), "--lift9-manifest", str(bad), "--out", str(out)]) == 2
    assert not out.exists()


def test_calibrate_refuses_unknown_and_non_manifest_inputs(tmp_path, base_ckpt, monkeypatch):
    _no_model_loads(monkeypatch)
    man = _write_lift9_val_manifest(tmp_path / "m", scroll="PHerc0000")
    with pytest.raises(GuardError):
        C.load_val_manifest(man)
    junk = tmp_path / "junk.json"
    junk.write_text(json.dumps({"hello": 1}))
    with pytest.raises(C.CalibrationError):
        C.load_val_manifest(junk)
    no_val = _write_lift9_val_manifest(tmp_path / "t", split="train")
    with pytest.raises(C.CalibrationError, match="val"):
        C.load_val_manifest(no_val)
    out = tmp_path / "o.json"
    dup = ["--checkpoints", str(base_ckpt), str(base_ckpt), "--lift9-manifest", str(no_val), "--out", str(out)]
    assert C.main(dup) == 2 and not out.exists()


def test_calibrate_refuses_val_segments_without_a_voxel_size(tmp_path, base_ckpt, monkeypatch):
    _no_model_loads(monkeypatch)
    man = _write_lift9_val_manifest(tmp_path / "m")
    doc = json.loads(man.read_text())
    del doc["segments"][0]["voxel_um"]
    man.write_text(json.dumps(doc))
    out = tmp_path / "o.json"
    assert C.main(["--checkpoints", str(base_ckpt), "--lift9-manifest", str(man), "--out", str(out)]) == 2
    assert not out.exists()
