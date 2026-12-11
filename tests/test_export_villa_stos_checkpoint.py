"""Contract tests for `scripts/export_villa_stos_checkpoint.py`: Lift9 release EMA -> drop-in upstream `stos` checkpoint.

What must hold (each test names the break it catches):

- The exported file is exactly what UNMODIFIED upstream `vesuvius.ink_detection.stos` consumes: `load_checkpoint(path)`
  (default `weights="teacher"`, `strict=True`) builds the base architecture from `settings` and loads weights that are
  byte-identical to the release EMA (`teacher[k] == ema_model["stos." + k]`). Nothing else ships: no optimizer, no
  student, no local paths; `torch.load(weights_only=True)` works.
- Outputs are bit-identical (max |diff| == 0.0) to the Lift9 evaluator path that produced every scoreboard number
  (`eval_pherc0841._load_eval_model`: `Lift9ArmS.forward_field(ct, valid, None)` + `stos.ink`): directly, through
  upstream `infer_bbox` / `infer_surface`, and through the unmodified `python -m vesuvius.ink_detection.stos.infer`
  CLI (`--bbox` at output stride 1 and 4, `--tifxyz`).
- Fail-closed refusals (geometry / refiner / upsampled / missing / extra / non-finite / mistyped tensors, symlinks,
  non-release inputs, a failing parity gate) leave nothing behind; `--verify` detects tampering and wrong sources;
  exports are byte-reproducible; parity also holds under a pristine `git archive HEAD` snapshot of upstream.
- The published assets verify against their release sources and the guide publishes their real digests.

CPU only, tiny real `stos` / `Lift9ArmS` checkpoints, no network, no scroll data. Checks of the published assets and
of the pristine upstream snapshot skip when those files are absent.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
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
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Without ScrollPrize/villa's `vesuvius` package (and the evaluator's vendored `surface_benchmark`), skip cleanly
# instead of erroring at collection: every test here exercises upstream `stos` code.
pytest.importorskip("vesuvius.ink_detection.stos.infer", reason="needs ScrollPrize/villa's `vesuvius` package")
pytest.importorskip("vesuvius.ink_detection.stos.surface_benchmark",
                    reason="needs third_party/villa/surface_benchmark.py installed into villa (README, Install)")

X = _load_script("export_villa_stos_checkpoint")

import vesuvius  # noqa: E402
from linc_vesuvius import eval_pherc0841 as ev  # noqa: E402
from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity, try_open_raw_zarr  # noqa: E402
from vesuvius.ink_detection.stos.infer import infer_bbox, infer_surface  # noqa: E402
from vesuvius.ink_detection.stos.model import ink_logits, load_checkpoint, sample_field, stos, stos_config  # noqa: E402

CPU = torch.device("cpu")
SIDE = 32  # tiny view side (multiple of the deepest stride 32)
SRC_TRAINING_SHA = "5a" * 32
UPSTREAM_KEYS = {"teacher", "update", "settings", "provenance"}

DATA = Path(os.environ.get("VESUVIUS_DATA", os.environ.get("VESUVIUS_DATA", "data")))
RELEASE_DIR = Path(os.environ.get("LIFT9_RELEASE_DIR", DATA / "runs" / "lift9_release"))
BASE_STOS = Path(os.environ.get("STOS_BASE_CKPT", DATA / "models" / "stos" / "stos-25.57m-linear-fs4.pt"))
# the villa checkout whose `vesuvius/src` is imported (editable install): <villa>/vesuvius/src/vesuvius/__init__.py
VILLA_REPO = Path(os.environ.get("VILLA", Path(vesuvius.__file__).resolve().parents[3]))
GUIDE = REPO / "docs" / "VILLA_STOS_DROPIN_GUIDE.md"
PUBLISHED = {"v8b": "stos_9um_v8b_ema.pt", "v11a": "stos_9um_v11a_ema.pt"}


# ---------------------------------------------------------------------------------------------------------------
# fixtures: tiny real checkpoints in the exact on-disk formats of upstream stos and of the Lift9 release assets
# ---------------------------------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tiny_base(path: Path, *, seed: int = 21, side: int = SIDE, width: int = 4, update: int = 100000) -> Path:
    """`stos-25.57m-linear-fs4.pt` in miniature: {teacher, update, settings}, linear head, field stride 4."""
    cfg = stos_config(widths=(width,) * 6, blocks=(1,) * 6, field_width=width, ink_head="linear", view_side=side)
    torch.manual_seed(seed)
    torch.save({"teacher": stos(cfg).state_dict(), "update": update, "settings": asdict(cfg)}, path)
    return path


def release_payload(base: Path, *, seed: int = 5, step: int = 3000, geometry: bool = False, refiner: bool = False,
                    upsample: int = 1) -> dict:
    """A `lift9_*_ema_release.pt` payload (scripts/export_release_checkpoint.py format) of a perturbed Lift9ArmS."""
    from linc_vesuvius.colab_train_lift9 import build_arm_s_model

    arm, _ = build_arm_s_model(base, device=CPU, use_geometry=geometry, use_stride2_refiner=refiner,
                               input_upsample=upsample)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in arm.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return {
        "ema_model": arm.state_dict(),
        "step": step,
        "output_stride": int(arm.output_stride),
        "input_upsample": int(upsample),
        "use_stride2_refiner": bool(refiner),
        "use_geometry": bool(geometry),
        "source_sha256": SRC_TRAINING_SHA,
    }


def save(payload, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


@pytest.fixture(scope="module")
def base_ckpt(tmp_path_factory) -> Path:
    return tiny_base(tmp_path_factory.mktemp("base") / "tiny_stos_base.pt")


@pytest.fixture(scope="module")
def release_ckpt(tmp_path_factory, base_ckpt) -> Path:
    return save(release_payload(base_ckpt), tmp_path_factory.mktemp("rel") / "lift9_tiny_ema_release.pt")


@pytest.fixture(scope="module")
def exported(tmp_path_factory, base_ckpt, release_ckpt):
    """One full export with every gate on (direct, infer_bbox / infer_surface and upstream CLI parity)."""
    out = tmp_path_factory.mktemp("villa") / "stos_tiny_ema.pt"
    doc = X.export_villa_stos(release_ckpt, out, base_stos=base_ckpt, cli_check=True, parity_points=1024)
    return out, doc


# ---------------------------------------------------------------------------------------------------------------
# independent references: the evaluator's own Lift9 loader, upstream infer functions, hand-written inputs
# ---------------------------------------------------------------------------------------------------------------


class EvalView:
    """`eval_pherc0841._load_eval_model` output exposed with upstream's model interface (config, ink, __call__)."""

    def __init__(self, checkpoint: Path, base: Path) -> None:
        model, head, side, stride, up_k, step, fwd = ev._load_eval_model(checkpoint, device=CPU, base_stos_ckpt=base)
        self.model, self.ink, self.fwd, self.step, self.up_k = model, head, fwd, step, up_k
        self.config = model.stos.config if hasattr(model, "stos") else model.config
        assert (side, stride) == (self.config.view_side, self.config.field_stride)

    def __call__(self, ct: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.fwd(ct, valid)


def synthetic_ct(side: int, seed: int) -> np.ndarray:
    data = np.random.default_rng(seed).integers(1, 256, size=(side, side, side), dtype=np.uint8)
    data[:, :MASK_TILE, :] = 0  # one masked tile row in y for every slice
    data[: side // 2, -MASK_TILE:, -MASK_TILE:] = 0  # a masked corner tile in half of the slices
    return data


def write_raw_zarr(root: Path, data: np.ndarray, chunk: int) -> Path:
    """Uncompressed zarr v2 level `0` with '/' chunk keys: the layout upstream `try_open_raw_zarr` reads."""
    level = root / "0"
    level.mkdir(parents=True)
    meta = {"zarr_format": 2, "shape": list(data.shape), "chunks": [chunk] * 3, "dtype": "|u1", "compressor": None,
            "fill_value": 0, "filters": None, "order": "C", "dimension_separator": "/"}
    (level / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")
    n = [s // chunk for s in data.shape]
    for cz in range(n[0]):
        for cy in range(n[1]):
            for cx in range(n[2]):
                block = data[cz * chunk:(cz + 1) * chunk, cy * chunk:(cy + 1) * chunk, cx * chunk:(cx + 1) * chunk]
                p = level / str(cz) / str(cy) / str(cx)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(np.ascontiguousarray(block).tobytes())
    return root


def write_surface(path: Path, side: int) -> Path:
    """A gently curved synthetic sheet (tifxyz, XYZ order) inside the first window cell of a `side`^3 volume."""
    from vc_reader import tifxyz

    ys, xs = np.meshgrid(np.linspace(side / 8, side / 2 - 1.5, 11), np.linspace(side / 8, side / 2 - 1.5, 9),
                         indexing="ij")
    zs = side / 4 + (side / 32) * np.sin(xs / 5.0) * np.cos(ys / 7.0)
    xyz = np.ascontiguousarray(np.stack([xs, ys, zs], axis=-1).astype(np.float32))
    tifxyz.write(str(path), tifxyz.Surface(xyz, uuid="synthetic"), overwrite=True)
    return path


def run_upstream_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    r = subprocess.run([sys.executable, "-m", "vesuvius.ink_detection.stos.infer", *args], cwd=cwd,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, f"upstream stos.infer failed:\n{r.stderr[-3000:]}"
    return r


def max_abs_diff(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a)
    return float(np.abs(a[m] - b[m]).max()) if m.any() else 0.0


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (a.dtype == b.dtype and a.shape == b.shape
            and bytes(a.detach().contiguous().view(torch.uint8).numpy()) == bytes(b.detach().contiguous().view(torch.uint8).numpy()))


def string_values(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from string_values(k)
            yield from string_values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from string_values(v)


# ---------------------------------------------------------------------------------------------------------------
# the exported file is an upstream checkpoint carrying the release EMA, nothing else
# ---------------------------------------------------------------------------------------------------------------


def test_export_is_upstream_teacher_checkpoint_with_release_ema_bytes(exported, release_ckpt, base_ckpt, tmp_path_factory):
    out, _ = exported
    model, ck = load_checkpoint(out)  # unmodified upstream loader, default weights="teacher", strict=True
    rel = torch.load(release_ckpt, map_location="cpu", weights_only=True)
    base = torch.load(base_ckpt, map_location="cpu", weights_only=True)

    assert set(ck) == UPSTREAM_KEYS  # no optimizer / student / scheduler / raw weights
    assert ck["update"] == 3000 and type(ck["update"]) is int  # the release step, not the base run's 100000
    assert ck["settings"] == base["settings"]
    assert list(ck["teacher"]) == list(base["teacher"])  # upstream state_dict order
    for k, v in model.state_dict().items():
        assert same_bits(v, rel["ema_model"]["stos." + k]), k
        assert same_bits(ck["teacher"][k], rel["ema_model"]["stos." + k]), k
    torch.load(out, map_location="cpu", weights_only=True)  # safe to load without executing code
    for text in string_values({k: v for k, v in ck.items() if k != "teacher"}):
        assert str(tmp_path_factory.getbasetemp()) not in text and not text.startswith("/"), text


def test_export_reproduces_lift9_evaluator_outputs_bit_exact(exported, release_ckpt, base_ckpt):
    out, _ = exported
    src = EvalView(release_ckpt, base_ckpt)  # the loader behind every scoreboard number
    dst_eval = EvalView(out, None)  # the evaluator reads the export as a native stos checkpoint
    dst, _ = load_checkpoint(out)
    dst.eval()
    assert (dst_eval.step, dst_eval.up_k) == (3000, 1)

    side = 2 * SIDE  # a cube shape the exporter's own gate never used
    raw = torch.from_numpy(synthetic_ct(side, seed=11))[None]
    valid = tile_validity(raw[0], MASK_TILE)[None]
    ct = torch.where(valid, normalize_raw_ct(raw), 0.0)
    with torch.no_grad():
        f_src, f_eval, f_dst = src(ct, valid), dst_eval(ct, valid), dst(ct, valid)
        logits_arm = src.model(ct, valid)[:, 0]  # Lift9ArmS.forward (training-time logits)
        c = f_dst.shape[1]
        dense = ink_logits(dst.ink, f_dst.permute(0, 2, 3, 4, 1).reshape(-1, c)).view(logits_arm.shape)
        q = torch.rand((512, 3), generator=torch.Generator().manual_seed(3), dtype=torch.float64) * (side - 4)
        p_src = ink_logits(src.ink, sample_field(f_src[0], q.float(), 4))
        p_dst = ink_logits(dst.ink, sample_field(f_dst[0], q.float(), 4))
    assert torch.equal(f_src, f_dst) and torch.equal(f_eval, f_dst)
    assert torch.equal(logits_arm, dense) and torch.equal(p_src, p_dst)
    assert float(dense.std()) > 0.0  # not a degenerate constant output


@pytest.mark.parametrize("output_stride", [1, 4])
def test_unmodified_upstream_cli_bbox_reproduces_lift9_probabilities(exported, release_ckpt, base_ckpt, tmp_path,
                                                                     output_stride):
    out, _ = exported
    zarr_root = write_raw_zarr(tmp_path / "ct.zarr", synthetic_ct(SIDE, seed=7), chunk=SIDE // 2)
    vol = try_open_raw_zarr(zarr_root, 0)
    assert vol is not None  # the CLI's fast path, i.e. what the CLI below will read
    bbox = (0, 0, 0, SIDE, SIDE, SIDE)
    ref = infer_bbox(EvalView(release_ckpt, base_ckpt), vol, bbox, batch_size=2, step=SIDE // 2, device=CPU,
                     use_autocast=False, output_stride=output_stride)
    pred = tmp_path / "pred.npz"
    run_upstream_cli(["--checkpoint", str(out), "--volume", str(zarr_root), "--bbox", *map(str, bbox),
                      "--out", str(pred), "--device", "cpu", "--precision", "float32", "--batch-size", "2",
                      "--output-stride", str(output_stride)], cwd=tmp_path)
    got = np.load(pred)
    assert got["prob_DHW"].shape == ref.shape == (SIDE // output_stride,) * 3
    assert max_abs_diff(got["prob_DHW"], ref) == 0.0
    assert int(got["output_stride"]) == output_stride and got["bbox_zyx"].tolist() == list(bbox)
    assert 0.0 < float(ref.max()) and float(ref[ref > 0].std()) > 0.0  # real, varying probabilities


def test_unmodified_upstream_cli_tifxyz_reproduces_lift9_probabilities(exported, release_ckpt, base_ckpt, tmp_path):
    out, _ = exported
    zarr_root = write_raw_zarr(tmp_path / "ct.zarr", synthetic_ct(SIDE, seed=8), chunk=SIDE // 2)
    seg = write_surface(tmp_path / "segment", SIDE)
    ref = infer_surface(EvalView(release_ckpt, base_ckpt), try_open_raw_zarr(zarr_root, 0), seg, scale=1.0,
                        batch_size=2, step=SIDE // 2, device=CPU, use_autocast=False)
    pred = tmp_path / "surface.npz"
    run_upstream_cli(["--checkpoint", str(out), "--volume", str(zarr_root), "--tifxyz", str(seg), "--out", str(pred),
                      "--device", "cpu", "--precision", "float32", "--batch-size", "2"], cwd=tmp_path)
    got = np.load(pred)["prob_HW"]
    assert got.shape == ref.shape == (11, 9)
    assert int(np.isfinite(ref).sum()) > 0
    assert max_abs_diff(got, ref) == 0.0


def test_manifest_and_sidecar_describe_the_written_file(exported, release_ckpt, base_ckpt):
    out, doc = exported
    man = json.loads(X.manifest_path(out).read_text(encoding="utf-8"))
    assert man == doc
    assert man["file"] == out.name and man["sha256"] == _sha256(out) and man["size_bytes"] == out.stat().st_size
    assert X.sidecar_path(out).read_text(encoding="utf-8") == f"{_sha256(out)}  {out.name}\n"
    assert man["source"]["sha256"] == _sha256(release_ckpt) and man["base_stos"]["sha256"] == _sha256(base_ckpt)
    assert man["source"]["training_checkpoint_sha256"] == SRC_TRAINING_SHA
    assert man["key_map"]["missing"] == [] and man["key_map"]["extra"] == []
    n = len(torch.load(base_ckpt, map_location="cpu", weights_only=True)["teacher"])
    assert man["key_map"]["mapped"] == n == man["teacher_state"]["tensors"]
    par = man["parity"]
    diffs = {k: v for k, v in par.items() if k.endswith("max_abs_diff")}
    diffs.update({f"cli.{k}": v for k, v in par["cli"].items() if k.endswith("max_abs_diff")})
    assert len(diffs) >= 10 and set(diffs.values()) == {0.0}, diffs
    assert par["teacher_bytes_exact"] and par["loaded_state_dict_bytes_exact"] and par["outputs_finite"]
    assert man["upstream"]["cli_modules_match"] is True
    assert str(Path(out).parent) not in json.dumps(man)  # no local paths in the published manifest
    film2 = [k for k in torch.load(out, map_location="cpu", weights_only=True)["teacher"] if k.endswith("film.2.weight")]
    assert man["spacing_film"]["mlps"] == len(film2) == 13  # 2 stem + 4 x 2 stage + 3 join norms of the tiny net
    assert man["spacing_film"]["film2_weight_all_zero"] is False  # the fixture perturbed every parameter


def test_manifest_certifies_spacing_inert_film_only_when_it_is(base_ckpt, tmp_path):
    """film.2.weight == 0 everywhere => Norm FiLM == film.2.bias for any finite log2(spacing): spacing is inert."""
    payload = release_payload(base_ckpt)
    for k, v in payload["ema_model"].items():
        if k.endswith("film.2.weight"):
            v.zero_()
    src = save(payload, tmp_path / "src" / "lift9_film0_ema_release.pt")
    out = tmp_path / "out" / "stos_film0.pt"
    doc = X.export_villa_stos(src, out, base_stos=base_ckpt, cli_check=False)
    assert doc["spacing_film"]["film2_weight_all_zero"] is True
    model, _ = load_checkpoint(out)
    model.eval()
    raw = torch.from_numpy(synthetic_ct(SIDE, seed=4))[None]
    valid = tile_validity(raw[0], MASK_TILE)[None]
    ct = torch.where(valid, normalize_raw_ct(raw), 0.0)
    with torch.no_grad():
        ref = model(ct, valid)  # what stos.infer runs: no spacing_V
        for s in (2.399, 9.366 / 2.399, 9.366):
            assert torch.equal(model(ct, valid, torch.full((1,), s, dtype=torch.float64)), ref)
    assert X.verify_villa_stos(out)["upstream_load"] == "ok"


# ---------------------------------------------------------------------------------------------------------------
# fail-closed refusals: nothing is written
# ---------------------------------------------------------------------------------------------------------------


def _nothing_written(out: Path) -> bool:
    return not out.parent.exists() or not any(out.parent.iterdir())


def _drop_one(p):
    p["ema_model"].pop(next(iter(p["ema_model"])))


def _add_extra(p):
    p["ema_model"]["stos.extra_head.weight"] = torch.zeros(3)


def _add_film(p):
    p["ema_model"]["film.proj.weight"] = torch.zeros(8, 4, 1, 1, 1)


def _nan(p):
    k = next(k for k in p["ema_model"] if k.endswith("conv.weight"))
    p["ema_model"][k] = p["ema_model"][k].clone()
    p["ema_model"][k].view(-1)[3] = float("nan")


def _inf(p):
    k = next(k for k in p["ema_model"] if k.endswith("ink.linear.bias"))
    p["ema_model"][k] = torch.full_like(p["ema_model"][k], float("inf"))


def _reshape(p):
    k = next(k for k in p["ema_model"] if k.endswith("ink.linear.weight"))
    p["ema_model"][k] = p["ema_model"][k].reshape(-1)


def _to_double(p):
    k = next(iter(p["ema_model"]))
    p["ema_model"][k] = p["ema_model"][k].double()


def _set(key, value):
    return lambda p: p.__setitem__(key, value)


@pytest.mark.parametrize(
    "variant, mutate, match",
    [
        ({"geometry": True}, None, "use_geometry"),
        ({"refiner": True}, None, "use_stride2_refiner"),
        ({"upsample": 2}, None, "input_upsample"),
        ({}, _set("use_geometry", True), "use_geometry"),  # flag alone, no film.* weights
        ({}, _set("output_stride", 2), "output_stride"),
        ({}, _drop_one, "missing"),
        ({}, _add_extra, "extra"),
        ({}, _add_film, "film"),
        ({}, _nan, "non-finite"),
        ({}, _inf, "non-finite"),
        ({}, _reshape, "shape"),
        ({}, _to_double, "dtype"),
        ({}, _set("step", -1), "step"),
        ({}, _set("step", True), "step"),
        ({}, _set("source_sha256", "not-a-digest"), "source_sha256"),
        ({}, lambda p: p.__setitem__("opt", {"state": {}}), "release asset"),  # a training checkpoint
    ],
)
def test_refuses_unconvertible_sources_and_writes_nothing(base_ckpt, tmp_path, variant, mutate, match):
    if variant.get("refiner"):  # Stride2SkipRefiner uses GroupNorm(8, field_width): needs a width-8 base
        base_ckpt = tiny_base(tmp_path / "base_w8.pt", width=8)
    payload = release_payload(base_ckpt, **variant)
    if mutate is not None:
        mutate(payload)
    src = save(payload, tmp_path / "src" / "lift9_bad_ema_release.pt")
    out = tmp_path / "out" / "stos_bad.pt"
    with pytest.raises(X.ExportError, match=match):
        X.export_villa_stos(src, out, base_stos=base_ckpt, cli_check=False)
    assert _nothing_written(out)


def test_refuses_native_stos_and_pickled_objects(base_ckpt, tmp_path):
    out = tmp_path / "out" / "stos.pt"
    with pytest.raises(X.ExportError, match="release asset"):
        X.export_villa_stos(base_ckpt, out, base_stos=base_ckpt, cli_check=False)
    evil = tmp_path / "evil.pt"
    torch.save({"ema_model": {}, "obj": X.ExportError("not a tensor")}, evil)
    with pytest.raises(X.ExportError, match="weights_only"):
        X.export_villa_stos(evil, out, base_stos=base_ckpt, cli_check=False)
    assert _nothing_written(out)


def test_refuses_base_that_does_not_define_the_release_architecture(release_ckpt, tmp_path):
    wider = tiny_base(tmp_path / "wider_base.pt", width=8)
    out = tmp_path / "out" / "stos.pt"
    with pytest.raises(X.ExportError, match="shape"):
        X.export_villa_stos(release_ckpt, out, base_stos=wider, cli_check=False)
    assert _nothing_written(out)


def test_refuses_symlinks_and_unforced_overwrite(base_ckpt, release_ckpt, tmp_path):
    # NB: match "is a symlink", not "symlink": pytest names tmp_path after this test, so paths contain "symlink"
    out = tmp_path / "out" / "stos.pt"
    link_src = tmp_path / "link_src.pt"
    link_src.symlink_to(release_ckpt)
    with pytest.raises(X.ExportError, match="is a symlink"):
        X.export_villa_stos(link_src, out, base_stos=base_ckpt, cli_check=False)
    link_base = tmp_path / "link_base.pt"
    link_base.symlink_to(base_ckpt)
    with pytest.raises(X.ExportError, match="is a symlink"):
        X.export_villa_stos(release_ckpt, out, base_stos=link_base, cli_check=False)
    assert _nothing_written(out)

    target = tmp_path / "elsewhere.pt"
    target.write_bytes(b"keep me")
    out.parent.mkdir()
    for link in (out, X.manifest_path(out), X.sidecar_path(out)):  # force=True: only the symlink check may refuse
        link.symlink_to(target)
        with pytest.raises(X.ExportError, match="is a symlink"):
            X.export_villa_stos(release_ckpt, out, base_stos=base_ckpt, cli_check=False, force=True)
        assert target.read_bytes() == b"keep me" and link.is_symlink()
        link.unlink()
    assert _nothing_written(out)

    out.write_bytes(b"old")
    with pytest.raises(X.ExportError, match="exists; pass --force"):
        X.export_villa_stos(release_ckpt, out, base_stos=base_ckpt, cli_check=False)
    assert out.read_bytes() == b"old"
    with pytest.raises(X.ExportError, match="is the source checkpoint"):
        X.export_villa_stos(release_ckpt, release_ckpt, base_stos=base_ckpt, cli_check=False, force=True)
    X.export_villa_stos(release_ckpt, out, base_stos=base_ckpt, cli_check=False, force=True)
    assert load_checkpoint(out)[1]["update"] == 3000


def test_parity_gate_refuses_a_one_ulp_mismatch_and_leaves_nothing(base_ckpt, release_ckpt, tmp_path, monkeypatch):
    real = X.load_upstream_checkpoint

    def nudged(path, device="cpu"):
        model, ck = real(path, device)
        with torch.no_grad():
            w = model.decoder.field.weight.view(-1)
            w[0] = torch.nextafter(w[0], torch.tensor(float("inf")))
        return model, ck

    monkeypatch.setattr(X, "load_upstream_checkpoint", nudged)
    out = tmp_path / "out" / "stos.pt"
    with pytest.raises(X.ExportError, match="parity failed"):
        X.export_villa_stos(release_ckpt, out, base_stos=base_ckpt, cli_check=False)
    assert _nothing_written(out)


# ---------------------------------------------------------------------------------------------------------------
# --verify, CLI, reproducibility
# ---------------------------------------------------------------------------------------------------------------


def _copy_trio(out: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for p in (out, X.manifest_path(out), X.sidecar_path(out)):
        shutil.copy2(p, dest / p.name)
    return dest / out.name


def test_verify_accepts_the_export_and_rejects_tampering(exported, tmp_path):
    out = _copy_trio(exported[0], tmp_path / "pub")
    res = X.verify_villa_stos(out)
    assert res["sha256"] == _sha256(out) and res["upstream_load"] == "ok" and res["outputs_finite"]

    data = bytearray(out.read_bytes())
    pos = len(data) // 2
    data[pos] ^= 0x01
    out.write_bytes(bytes(data))
    with pytest.raises(X.ExportError, match="sha256/size"):
        X.verify_villa_stos(out)
    data[pos] ^= 0x01
    out.write_bytes(bytes(data))
    X.verify_villa_stos(out)

    side = X.sidecar_path(out)
    good = side.read_text(encoding="utf-8")
    side.write_text("0" * 64 + f"  {out.name}\n", encoding="utf-8")
    with pytest.raises(X.ExportError, match="sidecar does not match"):
        X.verify_villa_stos(out)
    side.write_text(good, encoding="utf-8")

    man = X.manifest_path(out)
    doc = json.loads(man.read_text(encoding="utf-8"))
    doc["upstream_contract"]["update"] = 4000
    man.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(X.ExportError, match="differ from the manifest"):
        X.verify_villa_stos(out)


def test_verify_with_sources_reruns_parity_and_rejects_a_wrong_source(exported, release_ckpt, base_ckpt, tmp_path):
    out = exported[0]
    res = X.verify_villa_stos(out, src=release_ckpt, base_stos=base_ckpt)
    assert res["parity"]["field_max_abs_diff"] == 0.0 and res["parity"]["infer_bbox_stride4_max_abs_diff"] == 0.0
    other = save(release_payload(base_ckpt, seed=99), tmp_path / "other_release.pt")
    with pytest.raises(X.ExportError, match="not the export's recorded source"):
        X.verify_villa_stos(out, src=other, base_stos=base_ckpt)


def test_cli_exit_codes(exported, release_ckpt, base_ckpt, tmp_path, capsys):
    out = tmp_path / "cli" / "stos_cli.pt"
    argv = ["--src", str(release_ckpt), "--base-stos", str(base_ckpt), "--out", str(out), "--no-cli-check"]
    assert X.main(argv) == 0 and out.is_file()
    assert X.main(argv) == 2  # exists, no --force
    assert X.main(["--verify", str(out)]) == 0
    assert "sha256 " + _sha256(out) in capsys.readouterr().out
    assert X.main(["--verify", str(tmp_path / "missing.pt")]) == 2
    assert X.main(["--src", str(release_ckpt), "--out", str(tmp_path / "x.pt")]) == 2  # no --base-stos


def test_export_is_byte_reproducible(exported, release_ckpt, base_ckpt, tmp_path):
    a = tmp_path / "a" / "first_name.pt"
    b = tmp_path / "b" / "other_name.pt"
    X.export_villa_stos(release_ckpt, a, base_stos=base_ckpt, cli_check=False)
    X.export_villa_stos(release_ckpt, b, base_stos=base_ckpt, cli_check=False)
    assert _sha256(a) == _sha256(b) == _sha256(exported[0])


def test_parity_holds_under_pristine_upstream_head_snapshot(exported, release_ckpt, base_ckpt, tmp_path):
    """Export again with `vesuvius` imported from `git archive HEAD` (no local edits): same bytes, recorded blobs."""
    if shutil.which("git") is None or not (VILLA_REPO / ".git").exists():
        pytest.skip(f"no git checkout of ScrollPrize/villa at {VILLA_REPO}")
    tar = subprocess.run(["git", "-C", str(VILLA_REPO), "archive", "--format=tar", "HEAD", "vesuvius/src/vesuvius"],
                         check=True, capture_output=True).stdout
    snap = tmp_path / "pristine"
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        tf.extractall(snap, filter="data")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(snap / "vesuvius" / "src"), str(REPO)])}
    out = tmp_path / "out" / "stos_pristine.pt"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "export_villa_stos_checkpoint.py"), "--src",
                        str(release_ckpt), "--base-stos", str(base_ckpt), "--out", str(out)],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    assert _sha256(out) == _sha256(exported[0])
    man = json.loads(X.manifest_path(out).read_text(encoding="utf-8"))
    rels = {
        "vesuvius.ink_detection.stos.model": "vesuvius/src/vesuvius/ink_detection/stos/model.py",
        "vesuvius.ink_detection.stos.infer": "vesuvius/src/vesuvius/ink_detection/stos/infer.py",
        "vesuvius.ink_detection.stos.data": "vesuvius/src/vesuvius/ink_detection/stos/data.py",
        "vesuvius.ink_detection.volume_io": "vesuvius/src/vesuvius/ink_detection/volume_io.py",
    }
    for mod, rel in rels.items():
        head = subprocess.run(["git", "-C", str(VILLA_REPO), "rev-parse", f"HEAD:{rel}"], check=True,
                              capture_output=True, text=True).stdout.strip()
        assert man["upstream"]["modules"][mod]["git_blob_sha1"] == head, mod
    assert man["upstream"]["cli_modules_match"] is True
    assert {v for k, v in man["parity"]["cli"].items() if k.endswith("max_abs_diff")} == {0.0}


# ---------------------------------------------------------------------------------------------------------------
# published assets (skip when the release files are not on this machine)
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tag", sorted(PUBLISHED))
def test_published_asset_verifies_against_its_release_source(tag):
    out = RELEASE_DIR / PUBLISHED[tag]
    src = RELEASE_DIR / f"lift9_{tag}_ema_release.pt"
    if not (out.is_file() and src.is_file() and BASE_STOS.is_file()):
        pytest.skip(f"published asset / release source / base stos not present under {RELEASE_DIR}")
    res = X.verify_villa_stos(out, src=src, base_stos=BASE_STOS)
    par = res["parity"]
    assert par["cube_side"] == 128 and par["field_shape"] == [1, 48, 32, 32, 32]
    assert {v for k, v in par.items() if k.endswith("max_abs_diff")} == {0.0}
    man = json.loads(X.manifest_path(out).read_text(encoding="utf-8"))
    rel_man = json.loads((RELEASE_DIR / f"lift9_{tag}_ema_release.manifest.json").read_text(encoding="utf-8"))
    assert man["source"]["ema_content_sha256"] == rel_man["ema_state"]["content_sha256"]
    assert man["source"]["sha256"] == rel_man["sha256"] and man["base_stos"]["sha256"] == rel_man["base_stos"]["sha256"]
    assert man["upstream_contract"]["update"] == rel_man["metadata"]["step"]
    assert man["spacing_film"] == {**man["spacing_film"], "mlps": 52, "film2_weight_all_zero": True}


def test_guide_publishes_the_real_asset_digests():
    if not GUIDE.is_file() or not all((RELEASE_DIR / f).is_file() for f in PUBLISHED.values()):
        pytest.skip("guide or published assets not present")
    text = GUIDE.read_text(encoding="utf-8")
    for name in PUBLISHED.values():
        line = (RELEASE_DIR / (name + ".sha256")).read_text(encoding="utf-8").strip()
        assert line == f"{_sha256(RELEASE_DIR / name)}  {name}"
        assert re.search(rf"^{re.escape(line)}$", text, flags=re.M), f"{name}: digest line missing from the guide"
