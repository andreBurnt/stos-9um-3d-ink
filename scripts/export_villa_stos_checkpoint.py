#!/usr/bin/env python3
"""Export a Lift9 release EMA as a drop-in checkpoint for UNMODIFIED upstream ScrollPrize/villa `stos`.

`--src` is a release asset written by `scripts/export_release_checkpoint.py` (`lift9_<tag>_ema_release.pt` =
{ema_model, step, output_stride, input_upsample, use_stride2_refiner, use_geometry, source_sha256}). With
`use_geometry=False`, `use_stride2_refiner=False` and `input_upsample=1`, `Lift9ArmS.forward_field(ct, valid)` is
`self.stos(ct, valid)`: the upstream `stos` network built from `--base-stos` (`stos-25.57m-linear-fs4.pt`) with no
wrapper code, read out by `stos.ink`. Its EMA state dict is therefore `{"stos." + k: v}` over exactly the base
`teacher` keys, and this tool writes

    <out>                      {"teacher": {k: ema_model["stos." + k]} in upstream order, "update": <release step>,
                                "settings": <base architecture, canonical>, "provenance": <names and sha256s>}
                               -- the schema of the official checkpoint ({teacher, update, settings}) plus one
                               provenance dict; no optimizer, no student, no local paths; loads with
                               torch.load(weights_only=True) and with upstream load_checkpoint(path) (strict)
    <out stem>.manifest.json   upstream contract, source / base digests, key map, teacher summary, parity results,
                               sha256 + git blob ids of the upstream modules that were exercised
    <out>.sha256               "<sha256>  <out name>" for `sha256sum -c` / `shasum -a 256 -c`

Spacing: upstream `stos.infer` (and `stos.train`) call `model(ct, valid)` without `spacing_V`, so `stos.forward`
uses ones and every FiLM norm reads log2(1) = 0. Lift9 training and `eval_pherc0841` call the same forward the same
way, so no spacing flag exists or is needed. Preprocessing is identical too: `tile_validity` (8x8 y/x tiles) and
`normalize_raw_ct` (uint8 / 255, uint16 / 65535), zero outside the valid mask.

Fail-closed (exit 2, nothing written): geometry FiLM, stride-2 refiner or input upsampling (no upstream
equivalent); missing, extra, mistyped, misshapen or non-finite tensors; a base whose `teacher` does not match its own
`settings`; anything that is not a release asset (training checkpoints, native stos files, pickled objects: inputs
are unpickled with `weights_only=True` only); symlinked inputs or outputs; an existing <out> without `--force`.

Mandatory parity gate (CPU, fp32, before anything is renamed into place): the source Lift9ArmS is built exactly as
`eval_pherc0841._load_eval_model` builds it (`colab_train_lift9.build_arm_s_model` + `load_state_dict(strict=True)`;
that module is imported directly because the evaluator imports a file that exists only in a local villa checkout),
the candidate is loaded by upstream `load_checkpoint`, and on a deterministic synthetic uint8 cube (side = view
side, 128) with masked tiles, max |diff| must be 0.0 for: the field, `Lift9ArmS.forward` logits vs upstream dense
`ink_logits`, `sample_field` point logits, a repeat of the source, upstream `infer_bbox` at output stride 1 and 4 and
upstream `infer_surface` on a synthetic tifxyz (both read through upstream `try_open_raw_zarr`); then the unmodified
CLI `python -m vesuvius.ink_detection.stos.infer` runs as a subprocess (`--bbox` at both strides and `--tifxyz`) and
must reproduce the Lift9 probabilities bit for bit, importing the same upstream files (sha256-compared).

    python scripts/export_villa_stos_checkpoint.py \\
        --src runs/lift9_release/lift9_v8b_ema_release.pt \\
        --base-stos models/stos/stos-25.57m-linear-fs4.pt \\
        --out runs/lift9_release/stos_9um_v8b_ema.pt
    python scripts/export_villa_stos_checkpoint.py --verify runs/lift9_release/stos_9um_v8b_ema.pt [--cli-check]
    python scripts/export_villa_stos_checkpoint.py --verify runs/lift9_release/stos_9um_v8b_ema.pt \\
        --src runs/lift9_release/lift9_v8b_ema_release.pt --base-stos models/stos/stos-25.57m-linear-fs4.pt

`--verify` alone checks sha256 / size against manifest and sidecar, the structure and contents against the
manifest, a strict upstream load and a finite forward (`--cli-check`: also the upstream CLI against in-process
upstream inference). With `--src` and `--base-stos` it re-runs the full parity gate against the release source.

Exit codes: 0 OK, 2 refused (nothing written), 1 unexpected error.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity, try_open_raw_zarr  # noqa: E402
from vesuvius.ink_detection.stos.infer import infer_bbox, infer_surface  # noqa: E402
from vesuvius.ink_detection.stos.model import (  # noqa: E402
    DEEPEST_STRIDE,
    config_from_settings,
    ink_logits,
    load_checkpoint,
    sample_field,
    stos,
)

FORMAT = "linc_vesuvius.villa_stos_checkpoint/v1"
CHECKPOINT_KEYS: tuple[str, ...] = ("teacher", "update", "settings", "provenance")
RELEASE_META: dict[str, type] = {
    "step": int,
    "output_stride": int,
    "input_upsample": int,
    "use_stride2_refiner": bool,
    "use_geometry": bool,
}
RELEASE_KEYS: tuple[str, ...] = ("ema_model", *RELEASE_META, "source_sha256")
PREFIX = "stos."
UPSTREAM_MODULES: tuple[str, ...] = (
    "vesuvius.ink_detection.stos.model",
    "vesuvius.ink_detection.stos.infer",
    "vesuvius.ink_detection.stos.data",
    "vesuvius.ink_detection.volume_io",
)
CLI_MODULE = "vesuvius.ink_detection.stos.infer"
PARITY_BATCH = 2  # same batch composition in-process and in the CLI: CPU kernels may round differently per batch
LIFT9_LOADER = (
    "linc_vesuvius.colab_train_lift9.build_arm_s_model(base, use_geometry=False, use_stride2_refiner=False, "
    "input_upsample=1) + load_state_dict(ema_model, strict=True); fwd = forward_field(ct, valid, None), "
    "head = stos.ink (= eval_pherc0841._load_eval_model, Lift9 branch)"
)
UPSTREAM_LOADER = "vesuvius.ink_detection.stos.model.load_checkpoint(path, weights='teacher')"
CONTRACT_TEXT = {
    "loader": UPSTREAM_LOADER,
    "cli": "python -m vesuvius.ink_detection.stos.infer --checkpoint <file> --volume <zarr> --resolution <level> "
    "(--bbox Z0 Y0 X0 Z1 Y1 X1 | --tifxyz <dir>) --out <path>",
    "weights": "teacher",
    "spacing": "stos.infer never passes spacing_V, so stos.forward uses ones and every FiLM norm reads log2(1) = 0, "
    "exactly as in Lift9 training and eval_pherc0841: no spacing flag exists or is needed",
    "preprocessing": "identical in stos.infer and eval_pherc0841: valid = tile_validity(raw, 8) (8x8 y/x tiles holding "
    "any non-zero voxel), ct = where(valid, normalize_raw_ct(raw), 0) (uint8 / 255, uint16 / 65535)",
    "input": "~9.4 um voxels, e.g. level 0 of a 9.366 um scan (Lift9 was fine-tuned on ~9.4-9.6 um CT: native 9.36 um "
    "scans plus blurred level-2 crops of 2.4 um scans; benchmarked on level 0 of the 9.366 um PHerc0841 scan); not ~2.4 um",
}
_PROBE = r"""
import hashlib, importlib, json, sys
out = {}
for name in sys.argv[1:]:
    data = open(importlib.import_module(name).__file__, "rb").read()
    out[name] = {"sha256": hashlib.sha256(data).hexdigest(),
                 "git_blob_sha1": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()}
print(json.dumps(out, sort_keys=True))
"""


class ExportError(ValueError):
    """The input cannot be exported / the export cannot be verified (fail-closed; nothing is written)."""


# --------------------------------------------------------------------------------------------------------- files


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def manifest_path(out: Path) -> Path:
    out = Path(out)
    return out.with_name(out.stem + ".manifest.json")


def sidecar_path(out: Path) -> Path:
    out = Path(out)
    return out.with_name(out.name + ".sha256")


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = _tmp_path(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_checkpoint(path: Path, what: str) -> tuple[Any, str, int]:
    """(object, sha256, size) of a file read ONCE from disk and unpickled with weights_only=True."""
    path = Path(path)
    if path.is_symlink():
        raise ExportError(f"{what} {path}: is a symlink; refusing to follow it")
    if not path.is_file():
        raise ExportError(f"{what} {path}: not a regular file")
    data = path.read_bytes()
    if not data:
        raise ExportError(f"{what} {path}: empty file")
    try:
        obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as exc:  # any unpickling / zip / format failure is a refusal
        first = str(exc).splitlines()[0][:200] if str(exc) else ""
        raise ExportError(
            f"{what} {path.name}: cannot be loaded with torch.load(weights_only=True); refusing to unpickle "
            f"arbitrary objects ({type(exc).__name__}: {first})"
        ) from exc
    return obj, hashlib.sha256(data).hexdigest(), len(data)


def _flat_bytes(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and _flat_bytes(a) == _flat_bytes(b)


def _states_bits_equal(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> bool:
    return list(a) == list(b) and all(_bits_equal(a[k], b[k]) for k in a)


def content_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Serialization-independent hash (key, dtype, shape, raw bytes, in order); same as the release manifests'."""
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(f"{k}|{str(v.dtype).removeprefix('torch.')}|{tuple(v.shape)}|".encode())
        h.update(_flat_bytes(v))
    return h.hexdigest()


def state_summary(state: Mapping[str, torch.Tensor]) -> dict:
    return {
        "tensors": len(state),
        "parameters": int(sum(v.numel() for v in state.values())),
        "bytes": int(sum(v.numel() * v.element_size() for v in state.values())),
        "dtypes": dict(sorted(collections.Counter(str(v.dtype).removeprefix("torch.") for v in state.values()).items())),
        "content_sha256": content_sha256(state),
    }


def spacing_film(teacher: Mapping[str, torch.Tensor]) -> dict:
    """Is the spacing FiLM inert? Norm = (1 + g) * x_hat + o with (g, o) = film(log2 spacing); film.2 is the last
    Linear, so film.2.weight == 0 everywhere makes (g, o) == film.2.bias for ANY finite log2(spacing)."""
    w2 = [v for k, v in teacher.items() if k.endswith("norm.film.2.weight")]
    return {
        "mlps": len(w2),
        "film2_weight_all_zero": bool(w2) and all(bool((v == 0).all()) for v in w2),
        "meaning": "true: every Norm's FiLM output is the constant film.2.bias, so outputs are identical for any "
        "positive finite spacing_V (stos.infer passes none: ones); 0, negative or infinite spacing gives NaN",
    }


def _module_digest(path: str) -> dict:
    data = Path(path).read_bytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "git_blob_sha1": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
    }


def upstream_module_digests() -> dict:
    """sha256 + git blob id of the upstream files imported by this process (compare with `git ls-tree <commit>`)."""
    return {name: _module_digest(sys.modules[name].__file__) for name in UPSTREAM_MODULES}


def _json_normal(obj: Any) -> Any:
    return json.loads(json.dumps(obj, allow_nan=False))


# --------------------------------------------------------------------------------------------------------- checks


def validate_base(base: Any, where: str):
    """(config, teacher, update) of an upstream stos checkpoint whose `teacher` is what its own `settings` build."""
    if not isinstance(base, Mapping) or "teacher" not in base or "settings" not in base:
        raise ExportError(f"base stos {where}: not an upstream stos checkpoint (needs 'teacher' and 'settings')")
    settings = base["settings"]
    if not isinstance(settings, Mapping):
        raise ExportError(f"base stos {where}: 'settings' is {type(settings).__name__}, not a dict")
    try:
        cfg = config_from_settings(dict(settings))
        cfg.validate()
    except Exception as exc:
        raise ExportError(f"base stos {where}: upstream config_from_settings rejects its settings: {exc}") from exc
    if dict(settings) != asdict(cfg):  # upstream would silently drop / default anything non-canonical
        raise ExportError(f"base stos {where}: settings {dict(settings)} are not the canonical architecture {asdict(cfg)}")
    if cfg.ink_head != "linear":
        raise ExportError(f"base stos {where}: ink_head {cfg.ink_head!r}; Lift9ArmS reads logits from a linear head")
    teacher = base["teacher"]
    if not isinstance(teacher, Mapping) or not teacher:
        raise ExportError(f"base stos {where}: 'teacher' is not a non-empty state dict")
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        schema = [(k, tuple(v.shape), v.dtype) for k, v in stos(cfg).state_dict().items()]
    got = [(k, tuple(v.shape), v.dtype) if isinstance(v, torch.Tensor) else (k, None, None) for k, v in teacher.items()]
    if got != schema:
        raise ExportError(f"base stos {where}: 'teacher' is not the state dict its own settings build")
    update = base.get("update")
    if update is not None and type(update) is not int:
        raise ExportError(f"base stos {where}: 'update' is {type(update).__name__}, not int")
    return cfg, teacher, update


def validate_release(rel: Any, where: str, cfg, base_teacher: Mapping[str, torch.Tensor]) -> tuple[dict, dict]:
    """Release metadata and the stripped EMA (`ema_model["stos." + k]` for every base teacher key k)."""
    if not isinstance(rel, Mapping):
        raise ExportError(f"source {where}: top-level object is {type(rel).__name__}, not a checkpoint dict")
    if "teacher" in rel:
        raise ExportError(f"source {where}: already an upstream stos checkpoint ('teacher'), not a Lift9 release asset")
    if set(rel) != set(RELEASE_KEYS):
        raise ExportError(
            f"source {where}: not a Lift9 release asset (keys {sorted(rel)}, expected {sorted(RELEASE_KEYS)}); "
            f"export training checkpoints with scripts/export_release_checkpoint.py first"
        )
    meta: dict[str, Any] = {}
    for k, typ in RELEASE_META.items():
        if type(rel[k]) is not typ:  # exact: a bool is not a step
            raise ExportError(f"source {where}: {k!r} must be {typ.__name__}, got {type(rel[k]).__name__} {rel[k]!r}")
        meta[k] = rel[k]
    if meta["use_geometry"]:
        raise ExportError(f"source {where}: use_geometry=True: the umbilicus FiLM adapter (film.*) has no upstream "
                          f"stos equivalent")
    if meta["use_stride2_refiner"]:
        raise ExportError(f"source {where}: use_stride2_refiner=True: the Stride2SkipRefiner head (refiner.*) has no "
                          f"upstream stos equivalent")
    if meta["input_upsample"] != 1:
        raise ExportError(f"source {where}: input_upsample={meta['input_upsample']}: upstream stos.infer feeds native "
                          f"CT; an upsampling wrapper cannot be expressed as an upstream checkpoint")
    if meta["output_stride"] != cfg.field_stride:
        raise ExportError(f"source {where}: output_stride={meta['output_stride']} but the base field_stride is "
                          f"{cfg.field_stride}")
    if meta["step"] < 0:
        raise ExportError(f"source {where}: step {meta['step']} < 0")
    sha = rel["source_sha256"]
    if not (isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)):
        raise ExportError(f"source {where}: source_sha256 is not a sha256 hex digest")
    ema = rel["ema_model"]
    if not isinstance(ema, Mapping) or not ema:
        raise ExportError(f"source {where}: 'ema_model' is not a non-empty state dict")
    for k in ema:
        if not isinstance(k, str):
            raise ExportError(f"source {where}: EMA key {k!r} is not a string")
        if k.startswith("film."):
            raise ExportError(f"source {where}: {k}: umbilicus FiLM (film.*) weights although use_geometry=False")
        if k.startswith("refiner."):
            raise ExportError(f"source {where}: {k}: refiner.* weights although use_stride2_refiner=False")
    extra = sorted(k for k in ema if not k.startswith(PREFIX) or k[len(PREFIX):] not in base_teacher)
    if extra:
        raise ExportError(f"source {where}: {len(extra)} extra tensor(s) with no upstream teacher key: {extra[:5]}")
    missing = [k for k in base_teacher if PREFIX + k not in ema]
    if missing:
        raise ExportError(f"source {where}: {len(missing)} missing tensor(s): {[PREFIX + k for k in missing[:5]]}")
    stripped: dict[str, torch.Tensor] = {}
    for k, ref in base_teacher.items():
        v = ema[PREFIX + k]
        if not isinstance(v, torch.Tensor):
            raise ExportError(f"source {where}: {PREFIX + k} is {type(v).__name__}, not a tensor")
        if v.dtype != ref.dtype:
            raise ExportError(f"source {where}: {PREFIX + k} dtype {v.dtype} != upstream {ref.dtype} (no silent casts)")
        if tuple(v.shape) != tuple(ref.shape):
            raise ExportError(f"source {where}: {PREFIX + k} shape {tuple(v.shape)} != upstream {tuple(ref.shape)}")
        if v.is_floating_point() and not bool(torch.isfinite(v).all()):
            raise ExportError(f"source {where}: {PREFIX + k} has non-finite values")
        stripped[k] = v
    return meta, stripped


def validate_export(ck: Any, where: str):
    """(config, teacher) of an exported checkpoint: exactly CHECKPOINT_KEYS, canonical settings, matching teacher."""
    if not isinstance(ck, Mapping) or set(ck) != set(CHECKPOINT_KEYS):
        keys = sorted(ck) if isinstance(ck, Mapping) else type(ck).__name__
        raise ExportError(f"{where}: not an exported villa stos checkpoint (keys {keys})")
    cfg, teacher, _ = validate_base({"teacher": ck["teacher"], "settings": ck["settings"]}, where)
    if type(ck["update"]) is not int or ck["update"] < 0:
        raise ExportError(f"{where}: 'update' must be a non-negative int")
    prov = ck["provenance"]
    if not isinstance(prov, Mapping) or prov.get("format") != FORMAT:
        raise ExportError(f"{where}: provenance is not {FORMAT}")
    if any(not isinstance(v, (str, int, bool)) for v in prov.values()):
        raise ExportError(f"{where}: provenance holds non-plain values")
    for k, v in teacher.items():
        if v.is_floating_point() and not bool(torch.isfinite(v).all()):
            raise ExportError(f"{where}: teacher {k} has non-finite values")
    return cfg, teacher


def build_payload(meta: dict, stripped: Mapping[str, torch.Tensor], cfg, *, src_name: str, src_sha: str,
                  training_sha: str, base_name: str, base_sha: str, base_update: int | None) -> dict:
    teacher = collections.OrderedDict(
        (k, v.detach().clone(memory_format=torch.contiguous_format)) for k, v in stripped.items()
    )
    provenance = {
        "format": FORMAT,
        "model": "Lift9ArmS EMA (use_geometry=False, use_stride2_refiner=False, input_upsample=1); "
        "teacher[k] = ema_model['stos.' + k]",
        "source_file": src_name,
        "source_sha256": src_sha,
        "source_step": int(meta["step"]),
        "training_checkpoint_sha256": training_sha,
        "base_stos_file": base_name,
        "base_stos_sha256": base_sha,
    }
    if base_update is not None:
        provenance["base_stos_update"] = int(base_update)
    return {"teacher": teacher, "update": int(meta["step"]), "settings": asdict(cfg), "provenance": provenance}


# --------------------------------------------------------------------------------------------------------- parity


class Lift9EvalView:
    """The evaluator's Lift9 path (fwd = forward_field(ct, valid, None), head = stos.ink) with upstream's model
    interface (`config`, `ink`, `__call__(ct, valid) -> field`), so upstream infer functions can drive it."""

    def __init__(self, arm) -> None:
        self.arm = arm
        self.config = arm.stos.config
        self.ink = arm.stos.ink

    def __call__(self, ct: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.arm.forward_field(ct, valid, None)


def load_lift9_source(base_stos: Path, ema_model: Mapping[str, torch.Tensor]):
    from linc_vesuvius.colab_train_lift9 import build_arm_s_model

    arm, _ = build_arm_s_model(Path(base_stos), device=torch.device("cpu"), use_geometry=False,
                               use_stride2_refiner=False, input_upsample=1)
    arm.load_state_dict(ema_model, strict=True)
    return arm.eval()


def load_upstream_checkpoint(path: Path, device: str | torch.device = "cpu"):
    """The unmodified upstream loader: `load_checkpoint(path, weights='teacher')`, strict state-dict load."""
    model, ck = load_checkpoint(path, weights="teacher", device=device)
    return model.eval(), ck


def synthetic_ct(side: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed))
    raw = torch.randint(1, 256, (side, side, side), generator=g, dtype=torch.uint8)
    raw[:, :MASK_TILE, :] = 0  # an all-zero 8x8-tile row in every slice: scan-mask path
    raw[: side // 2, -MASK_TILE:, -MASK_TILE:] = 0  # a masked corner tile in half of the slices
    return raw


def write_raw_zarr(root: Path, data: np.ndarray, chunk: int) -> Path:
    """Uncompressed zarr v2 level 0 with '/' keys: what upstream `try_open_raw_zarr` (and so the CLI) reads."""
    level = root / "0"
    level.mkdir(parents=True)
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")
    (level / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": list(data.shape), "chunks": [chunk] * 3, "dtype": data.dtype.str,
        "compressor": None, "fill_value": 0, "filters": None, "order": "C", "dimension_separator": "/",
    }), encoding="utf-8")
    counts = [-(-s // chunk) for s in data.shape]
    for cz in range(counts[0]):
        for cy in range(counts[1]):
            for cx in range(counts[2]):
                block = np.zeros((chunk,) * 3, dtype=data.dtype)
                part = data[cz * chunk:(cz + 1) * chunk, cy * chunk:(cy + 1) * chunk, cx * chunk:(cx + 1) * chunk]
                block[: part.shape[0], : part.shape[1], : part.shape[2]] = part
                p = level / str(cz) / str(cy) / str(cx)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(block.tobytes())
    return root


def write_surface(path: Path, side: int) -> Path:
    """A curved synthetic tifxyz sheet (XYZ order) in the first window cell of a `side`^3 volume."""
    from vc_reader import tifxyz

    ys, xs = np.meshgrid(np.linspace(side / 8, side / 2 - 2, 13), np.linspace(side / 8, side / 2 - 2, 11),
                         indexing="ij")
    zs = side / 4 + (side / 32) * np.sin(xs / 4.0) * np.cos(ys / 6.0)
    xyz = np.ascontiguousarray(np.stack([xs, ys, zs], axis=-1).astype(np.float32))
    tifxyz.write(str(path), tifxyz.Surface(xyz, uuid="parity"), overwrite=True)
    return path


def _max_abs_diff(a, b) -> float:
    a = np.asarray(a.detach().cpu() if isinstance(a, torch.Tensor) else a, dtype=np.float64)
    b = np.asarray(b.detach().cpu() if isinstance(b, torch.Tensor) else b, dtype=np.float64)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return math.inf
    m = ~np.isnan(a)
    return float(np.abs(a[m] - b[m]).max()) if m.any() else 0.0


def _dense_logits(head, field: torch.Tensor) -> torch.Tensor:
    b, c, d, h, w = field.shape
    return ink_logits(head, field.permute(0, 2, 3, 4, 1).reshape(-1, c)).view(b, d, h, w)


def _run_cli(args: list[str], cwd: Path) -> None:
    r = subprocess.run([sys.executable, "-m", CLI_MODULE, *args], cwd=cwd, capture_output=True, text=True,
                       timeout=3600)
    if r.returncode != 0:
        raise ExportError(f"upstream `python -m {CLI_MODULE}` failed ({r.returncode}):\n{r.stderr[-2000:]}")


def cli_checks(candidate: Path, zarr_root: Path, seg: Path, side: int, stride: int, refs: dict, workdir: Path) -> dict:
    """Run the unmodified upstream CLI on the candidate; compare with in-process references, bit for bit."""
    common = ["--checkpoint", str(candidate), "--volume", str(zarr_root), "--device", "cpu", "--precision", "float32",
              "--batch-size", str(PARITY_BATCH)]
    bbox = ["--bbox", "0", "0", "0", str(side), str(side), str(side)]
    res: dict[str, Any] = {"entrypoint": f"python -m {CLI_MODULE}", "device": "cpu", "precision": "float32",
                           "batch_size": PARITY_BATCH}
    for name, extra, key in (
        ("bbox_stride1", [*bbox, "--output-stride", "1"], "prob_DHW"),
        (f"bbox_stride{stride}", [*bbox, "--output-stride", str(stride)], "prob_DHW"),
        ("tifxyz", ["--tifxyz", str(seg)], "prob_HW"),
    ):
        out = workdir / f"cli_{name}.npz"
        _run_cli([*common, *extra, "--out", str(out)], workdir)
        with np.load(out) as z:
            got = z[key]
        res[f"{name}_max_abs_diff"] = _max_abs_diff(got, refs[name])
    r = subprocess.run([sys.executable, "-c", _PROBE, *UPSTREAM_MODULES], cwd=workdir, capture_output=True, text=True,
                       timeout=600)
    if r.returncode != 0:
        raise ExportError(f"upstream module probe failed:\n{r.stderr[-2000:]}")
    res["modules_match"] = json.loads(r.stdout) == upstream_module_digests()
    return res


def check_parity(ema_model: Mapping[str, torch.Tensor], base_stos: Path, candidate: Path, *, side: int | None = None,
                 seed: int = 0, n_points: int = 4096, cli_check: bool = True) -> dict:
    """Source Lift9ArmS (evaluator path) vs the candidate through upstream: every comparison must be exactly 0.0."""
    arm = load_lift9_source(base_stos, ema_model)
    up, _ = load_upstream_checkpoint(candidate, torch.device("cpu"))
    cfg = up.config
    s = int(side or cfg.view_side)
    if s < cfg.view_side or s % DEEPEST_STRIDE:
        raise ExportError(f"parity cube side {s} must be a multiple of {DEEPEST_STRIDE} and >= view side {cfg.view_side}")
    if n_points < 1:
        raise ExportError(f"parity points must be >= 1, got {n_points}")
    stride = int(cfg.field_stride)
    raw = synthetic_ct(s, seed)
    valid = tile_validity(raw, MASK_TILE)[None]
    ct = torch.where(valid, normalize_raw_ct(raw[None]), 0.0)
    g = torch.Generator().manual_seed(int(seed) + 1)
    q = (torch.rand((int(n_points), 3), generator=g, dtype=torch.float64) * (s - stride)).to(torch.float32)
    with torch.no_grad():
        f_src = arm.forward_field(ct, valid, None).float()
        f_rep = arm.forward_field(ct, valid, None).float()
        f_up = up(ct, valid).float()
        lg_arm = arm(ct, valid)[:, 0].float()  # Lift9ArmS.forward: the training-time logits
        d_src, d_up = _dense_logits(arm.stos.ink, f_src), _dense_logits(up.ink, f_up)
        p_src = ink_logits(arm.stos.ink, sample_field(f_src[0], q, stride))
        p_up = ink_logits(up.ink, sample_field(f_up[0], q, stride))
    par: dict[str, Any] = {
        "device": "cpu",
        "precision": "float32 (no autocast)",
        "threads": torch.get_num_threads(),
        "source_loader": LIFT9_LOADER,
        "export_loader": UPSTREAM_LOADER,
        "loaded_state_dict_bytes_exact": _states_bits_equal(arm.stos.state_dict(), up.state_dict()),
        "cube_side": s,
        "seed": int(seed),
        "valid_fraction": round(float(valid.float().mean()), 6),
        "points": int(n_points),
        "view_side": int(cfg.view_side),
        "field_stride": stride,
        "field_shape": list(f_up.shape),
        "field_max_abs_diff": _max_abs_diff(f_src, f_up),
        "lift9_forward_logit_max_abs_diff": _max_abs_diff(lg_arm, d_up),
        "dense_logit_max_abs_diff": _max_abs_diff(d_src, d_up),
        "point_logit_max_abs_diff": _max_abs_diff(p_src, p_up),
        "source_repeat_max_abs_diff": _max_abs_diff(f_src, f_rep),
    }
    finite = [bool(torch.isfinite(t).all()) for t in (f_src, f_up, lg_arm, d_up, p_up)]

    view = Lift9EvalView(arm)
    step = cfg.view_side // 2  # the upstream CLI default
    kw = dict(batch_size=PARITY_BATCH, step=step, device=torch.device("cpu"), use_autocast=False)
    with tempfile.TemporaryDirectory(prefix="villa_stos_parity_") as wd:
        workdir = Path(wd)
        zarr_root = write_raw_zarr(workdir / "ct.zarr", raw.numpy(), chunk=max(MASK_TILE, s // 2))
        seg = write_surface(workdir / "segment", s)
        vol = try_open_raw_zarr(zarr_root, 0)
        if vol is None:
            raise ExportError("synthetic zarr is not readable by upstream try_open_raw_zarr")
        bbox = (0, 0, 0, s, s, s)
        refs: dict[str, np.ndarray] = {}
        for name, os_ in (("bbox_stride1", 1), (f"bbox_stride{stride}", stride)):
            ref = infer_bbox(view, vol, bbox, output_stride=os_, **kw)
            got = infer_bbox(up, vol, bbox, output_stride=os_, **kw)
            par[f"infer_{name}_max_abs_diff"] = _max_abs_diff(ref, got)
            finite.append(bool(np.isfinite(got).all()))
            refs[name] = ref
        ref = infer_surface(view, vol, seg, scale=1.0, **kw)
        got = infer_surface(up, vol, seg, scale=1.0, **kw)
        par["infer_surface_max_abs_diff"] = _max_abs_diff(ref, got)
        par["surface_points_scored"] = int(np.isfinite(got).sum())
        refs["tifxyz"] = ref
        par["bbox_probability_range"] = [float(refs["bbox_stride1"].min()), float(refs["bbox_stride1"].max())]
        par["cli"] = (cli_checks(candidate, zarr_root, seg, s, stride, refs, workdir) if cli_check
                      else {"skipped": True})
    par["outputs_finite"] = all(finite)
    return par


def _require_parity(par: dict) -> None:
    diffs = {k: v for k, v in par.items() if k.endswith("max_abs_diff")}
    cli = par.get("cli", {})
    diffs.update({f"cli.{k}": v for k, v in cli.items() if k.endswith("max_abs_diff")})
    bad = {k: v for k, v in diffs.items() if v != 0.0}
    flags = {k: par.get(k) for k in ("teacher_bytes_exact", "loaded_state_dict_bytes_exact", "outputs_finite")}
    if not cli.get("skipped"):
        flags["cli.modules_match"] = cli.get("modules_match")
    if bad or not all(v is True for v in flags.values()) or par.get("surface_points_scored", 0) < 1:
        raise ExportError(f"parity failed (nothing published): {bad or ''} {flags} "
                          f"surface_points_scored={par.get('surface_points_scored')}")


# --------------------------------------------------------------------------------------------------------- export


def export_villa_stos(src: Path, out: Path, *, base_stos: Path, parity_side: int | None = None, parity_seed: int = 0,
                      parity_points: int = 4096, cli_check: bool = True, force: bool = False) -> dict:
    """Write <out>, its manifest and sidecar; return the manifest. Raises ExportError on refusal (nothing written)."""
    if base_stos is None:
        raise ExportError("--base-stos is required (it defines the upstream architecture)")
    src, out, base_stos = Path(src), Path(out), Path(base_stos)
    for p in (out, manifest_path(out), sidecar_path(out)):
        if p.is_symlink():
            raise ExportError(f"{p}: is a symlink; refusing to write through it")
    if out.exists():
        if not force:
            raise ExportError(f"{out}: exists; pass --force to replace it")
        if not out.is_file():
            raise ExportError(f"{out}: exists and is not a regular file")
    for p, what in ((src, "source"), (base_stos, "base stos")):
        if os.path.realpath(out) == os.path.realpath(p):
            raise ExportError(f"{out}: is the {what} checkpoint; refusing to overwrite it")

    with torch.random.fork_rng(devices=[]):
        rel, src_sha, src_size = read_checkpoint(src, "source")
        base, base_sha, _ = read_checkpoint(base_stos, "base stos")
        cfg, base_teacher, base_update = validate_base(base, base_stos.name)
        meta, stripped = validate_release(rel, src.name, cfg, base_teacher)
        payload = build_payload(meta, stripped, cfg, src_name=src.name, src_sha=src_sha,
                                training_sha=rel["source_sha256"], base_name=base_stos.name, base_sha=base_sha,
                                base_update=base_update)
        changed = sum(not _bits_equal(stripped[k], base_teacher[k]) for k in base_teacher)

        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = _tmp_path(out)
        try:
            with open(tmp, "wb") as fh:  # a file object: the archive name inside does not depend on <out>
                torch.save(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            written, _, _ = read_checkpoint(tmp, "written")
            _, w_teacher = validate_export(written, tmp.name)
            exact = (_states_bits_equal(w_teacher, stripped) and written["update"] == payload["update"]
                     and written["settings"] == payload["settings"] and written["provenance"] == payload["provenance"])
            par = {"teacher_bytes_exact": bool(exact),
                   **check_parity(rel["ema_model"], base_stos, tmp, side=parity_side, seed=parity_seed,
                                  n_points=parity_points, cli_check=cli_check)}
            _require_parity(par)
            if sha256_file(src) != src_sha or sha256_file(base_stos) != base_sha:
                raise ExportError("the source or the base changed while it was being exported")
            out_sha, out_size = sha256_file(tmp), tmp.stat().st_size
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)

    cli = par["cli"]
    doc = _json_normal({
        "format": FORMAT,
        "file": out.name,
        "sha256": out_sha,
        "size_bytes": out_size,
        "keys": list(CHECKPOINT_KEYS),
        "upstream_contract": {**CONTRACT_TEXT, "update": payload["update"], "settings": payload["settings"]},
        "source": {
            "name": src.name,
            "sha256": src_sha,
            "size_bytes": src_size,
            "metadata": meta,
            "training_checkpoint_sha256": rel["source_sha256"],
            "ema_content_sha256": content_sha256(rel["ema_model"]),
        },
        "base_stos": {"name": base_stos.name, "sha256": base_sha, "update": base_update},
        "key_map": {
            "rule": "teacher[k] = ema_model['stos.' + k], upstream state_dict order, bytes unchanged",
            "mapped": len(payload["teacher"]),
            "missing": [],
            "extra": [],
            "changed_vs_base": int(changed),
        },
        "teacher_state": state_summary(payload["teacher"]),
        "spacing_film": spacing_film(payload["teacher"]),
        "provenance": payload["provenance"],
        "parity": par,
        "upstream": {
            "modules": upstream_module_digests(),
            "cli_modules_match": cli.get("modules_match") if not cli.get("skipped") else None,
        },
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    })
    _write_text_atomic(manifest_path(out), json.dumps(doc, indent=2, allow_nan=False) + "\n")
    _write_text_atomic(sidecar_path(out), f"{out_sha}  {out.name}\n")
    return doc


# --------------------------------------------------------------------------------------------------------- verify


def verify_villa_stos(path: Path, *, src: Path | None = None, base_stos: Path | None = None, cli_check: bool = False,
                      parity_side: int | None = None, parity_seed: int = 0, parity_points: int = 4096) -> dict:
    """Re-check an exported checkpoint against its manifest / sidecar, upstream's loader and (optionally) its source."""
    path = Path(path)
    if (src is None) != (base_stos is None):
        raise ExportError("pass both --src and --base-stos to re-run parity against the release source, or neither")
    for p in (path, manifest_path(path), sidecar_path(path)):
        if p.is_symlink():
            raise ExportError(f"{p}: is a symlink; refusing to follow it")
        if not p.is_file():
            raise ExportError(f"{p}: missing; the export, its manifest and its sidecar must all exist")
    try:
        man = json.loads(manifest_path(path).read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ExportError(f"{manifest_path(path).name}: unreadable manifest ({exc})") from exc
    if not isinstance(man, dict) or man.get("format") != FORMAT or man.get("file") != path.name:
        raise ExportError(f"{manifest_path(path).name}: not the {FORMAT} manifest of {path.name}")
    sha, size = sha256_file(path), path.stat().st_size
    if sha != man.get("sha256") or size != man.get("size_bytes"):
        raise ExportError(f"{path.name}: sha256/size {sha}/{size} != manifest {man.get('sha256')}/{man.get('size_bytes')}")
    if sidecar_path(path).read_text(encoding="utf-8").split() != [sha, path.name]:
        raise ExportError(f"{sidecar_path(path).name}: sidecar does not match {path.name} ({sha})")

    with torch.random.fork_rng(devices=[]):
        ck, _, _ = read_checkpoint(path, "export")
        cfg, teacher = validate_export(ck, path.name)
        contract = man.get("upstream_contract") or {}
        if (ck["update"] != contract.get("update") or _json_normal(ck["settings"]) != contract.get("settings")
                or state_summary(teacher) != man.get("teacher_state")
                or spacing_film(teacher) != man.get("spacing_film")
                or _json_normal(dict(ck["provenance"])) != man.get("provenance")
                or man.get("keys") != list(CHECKPOINT_KEYS)):
            raise ExportError(f"{path.name}: contents differ from the manifest (update / settings / teacher / provenance)")
        try:
            model, _ = load_upstream_checkpoint(path, torch.device("cpu"))
        except Exception as exc:
            raise ExportError(f"{path.name}: upstream load_checkpoint failed: {type(exc).__name__}: {exc}") from exc
        raw = synthetic_ct(cfg.view_side, parity_seed)
        valid = tile_validity(raw, MASK_TILE)[None]
        ct = torch.where(valid, normalize_raw_ct(raw[None]), 0.0)
        with torch.no_grad():
            field = model(ct, valid)
            finite = bool(torch.isfinite(field).all()) and bool(torch.isfinite(_dense_logits(model.ink, field)).all())
        if not finite:
            raise ExportError(f"{path.name}: non-finite outputs on the synthetic cube")
        res: dict[str, Any] = {"file": path.name, "sha256": sha, "size_bytes": size, "update": ck["update"],
                               "tensors": len(teacher), "upstream_load": "ok", "outputs_finite": True}

        if src is not None:
            rel, src_sha, _ = read_checkpoint(Path(src), "source")
            base, base_sha, _ = read_checkpoint(Path(base_stos), "base stos")
            prov = ck["provenance"]
            if src_sha != prov.get("source_sha256") or src_sha != man.get("source", {}).get("sha256"):
                raise ExportError(f"source {Path(src).name} ({src_sha}) is not the export's recorded source "
                                  f"({prov.get('source_sha256')})")
            if base_sha != prov.get("base_stos_sha256"):
                raise ExportError(f"base stos {Path(base_stos).name} ({base_sha}) is not the export's recorded base")
            b_cfg, base_teacher, _ = validate_base(base, Path(base_stos).name)
            _, stripped = validate_release(rel, Path(src).name, b_cfg, base_teacher)
            par = {"teacher_bytes_exact": _states_bits_equal(teacher, stripped),
                   **check_parity(rel["ema_model"], Path(base_stos), path, side=parity_side, seed=parity_seed,
                                  n_points=parity_points, cli_check=cli_check)}
            _require_parity(par)
            res["parity"] = par
        elif cli_check:
            res["cli"] = _cli_smoke(model, path, cfg, parity_seed)
    return res


def _cli_smoke(model, path: Path, cfg, seed: int) -> dict:
    """Without a source: the upstream CLI must reproduce in-process upstream inference with the same file."""
    s, stride = int(cfg.view_side), int(cfg.field_stride)
    kw = dict(batch_size=PARITY_BATCH, step=s // 2, device=torch.device("cpu"), use_autocast=False)
    with tempfile.TemporaryDirectory(prefix="villa_stos_verify_") as wd:
        workdir = Path(wd)
        raw = synthetic_ct(s, seed)
        zarr_root = write_raw_zarr(workdir / "ct.zarr", raw.numpy(), chunk=max(MASK_TILE, s // 2))
        seg = write_surface(workdir / "segment", s)
        vol = try_open_raw_zarr(zarr_root, 0)
        bbox = (0, 0, 0, s, s, s)
        refs = {"bbox_stride1": infer_bbox(model, vol, bbox, output_stride=1, **kw),
                f"bbox_stride{stride}": infer_bbox(model, vol, bbox, output_stride=stride, **kw),
                "tifxyz": infer_surface(model, vol, seg, scale=1.0, **kw)}
        res = cli_checks(path, zarr_root, seg, s, stride, refs, workdir)
    bad = {k: v for k, v in res.items() if k.endswith("max_abs_diff") and v != 0.0}
    if bad or not res["modules_match"]:
        raise ExportError(f"{path.name}: upstream CLI differs from in-process upstream inference: {bad} "
                          f"modules_match={res['modules_match']}")
    return res


# --------------------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=None, help="Lift9 release asset lift9_<tag>_ema_release.pt")
    ap.add_argument("--base-stos", type=Path, default=None, help="stos-25.57m-linear-fs4.pt (upstream architecture)")
    ap.add_argument("--out", type=Path, default=None, help="exported upstream stos checkpoint (.pt)")
    ap.add_argument("--parity-side", type=int, default=None, help="parity cube side (default: the model's view side)")
    ap.add_argument("--parity-seed", type=int, default=0)
    ap.add_argument("--parity-points", type=int, default=4096)
    ap.add_argument("--force", action="store_true", help="replace an existing --out")
    ap.add_argument("--no-cli-check", action="store_true", help="export: skip the upstream CLI subprocess runs")
    ap.add_argument("--cli-check", action="store_true", help="--verify: also run the upstream CLI")
    ap.add_argument("--verify", type=Path, default=None, help="re-check an exported checkpoint (see above)")
    args = ap.parse_args(argv)
    try:
        if args.verify is not None:
            if args.out is not None:
                raise ExportError("--verify takes no --out")
            res = verify_villa_stos(args.verify, src=args.src, base_stos=args.base_stos, cli_check=args.cli_check,
                                    parity_side=args.parity_side, parity_seed=args.parity_seed,
                                    parity_points=args.parity_points)
            par = res.get("parity")
            print(f"export_villa_stos_checkpoint: VERIFIED {res['file']} sha256 {res['sha256']} "
                  f"({res['size_bytes']:,} bytes, {res['tensors']} teacher tensors, update {res['update']}; upstream "
                  f"load_checkpoint strict OK, finite outputs"
                  + (f"; parity vs {args.src.name}: every max |diff| = 0.0 on a {par['cube_side']}^3 cube" if par else "")
                  + ("; upstream CLI reproduced" if args.cli_check else "") + ")")
            return 0
        if args.src is None or args.out is None or args.base_stos is None:
            raise ExportError("--src, --base-stos and --out are required (or --verify PATH)")
        doc = export_villa_stos(args.src, args.out, base_stos=args.base_stos, parity_side=args.parity_side,
                                parity_seed=args.parity_seed, parity_points=args.parity_points,
                                cli_check=not args.no_cli_check, force=args.force)
    except ExportError as exc:
        print(f"export_villa_stos_checkpoint: REFUSED: {exc}", file=sys.stderr)
        return 2
    par, cli = doc["parity"], doc["parity"]["cli"]
    n_diffs = sum(k.endswith("max_abs_diff") for k in (*par, *cli))
    print(f"export_villa_stos_checkpoint: OK -> {args.out}")
    print(f"  file     {doc['file']}  {doc['size_bytes']:,} bytes  sha256 {doc['sha256']}")
    print(f"  source   {doc['source']['name']}  sha256 {doc['source']['sha256']}  step {doc['source']['metadata']['step']}")
    print(f"  base     {doc['base_stos']['name']}  sha256 {doc['base_stos']['sha256']}")
    print(f"  mapping  teacher[k] = ema_model['stos.' + k]: {doc['key_map']['mapped']} tensors "
          f"({doc['teacher_state']['parameters']:,} parameters, {doc['teacher_state']['dtypes']}), "
          f"{doc['key_map']['changed_vs_base']} differ from the base; keys {', '.join(doc['keys'])}")
    print(f"  parity   {n_diffs} comparisons on a {par['cube_side']}^3 cube (cpu fp32, {par['threads']} threads): "
          f"every max |diff| = 0.0; upstream CLI "
          + ("skipped" if cli.get("skipped") else f"bbox s1/s{par['field_stride']} + tifxyz bit-exact, same modules"))
    print(f"  upstream model.py git blob {doc['upstream']['modules']['vesuvius.ink_detection.stos.model']['git_blob_sha1']}")
    print(f"  manifest {manifest_path(args.out).name}; sidecar {sidecar_path(args.out).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
