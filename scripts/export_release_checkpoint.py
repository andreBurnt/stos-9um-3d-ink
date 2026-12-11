#!/usr/bin/env python3
"""Export a Lift9 training checkpoint as a minimal, EMA-only release asset with a sha256 manifest.

`linc_vesuvius.colab_train_lift9` writes `latest.pt` = {step, best_auc, output_stride, input_upsample,
use_stride2_refiner, use_geometry, model, opt, sched, ema_model[, scaler]}: raw weights, EMA weights and two Adam
moments, about 4x the size of the model. The release model is the EMA. This tool writes

    <out>                      {"ema_model", "step", "output_stride", "input_upsample", "use_stride2_refiner",
                                "use_geometry", "source_sha256"}; loads with torch.load(weights_only=True)
    <out stem>.manifest.json   sha256 and size of <out>, source sha256 / size / keys, dropped keys, EMA tensor
                               summary and content hash, base checkpoint hash, parity results
    <out>.sha256               "<sha256>  <out name>" for `sha256sum -c` / `shasum -a 256 -c`

and refuses to publish anything it cannot prove equal to the source EMA:

1. The source is read once into memory, hashed, and unpickled with `weights_only=True` (no code execution).
2. Structure checks fail closed: a dict with a non-empty `ema_model` of finite tensors under `stos.` / `refiner.` /
   `film.`; all five metadata fields present with exact types; flags consistent with the keys; not a native
   `stos` checkpoint (`teacher`) and not already a release asset.
3. The asset is written to a hidden temp file next to <out> and checked there: reloaded with `weights_only=True`,
   EMA tensors bit-identical to the source (keys, order, dtype, shape, values), metadata equal; then both files are
   loaded through `linc_vesuvius.eval_pherc0841._load_eval_model` (the evaluator's own loader): loaded state dicts
   bit-identical, and max |diff| == 0.0 for the field, the dense logits and the evaluator-path point logits
   (`sample_field` + `ink_logits` at random sub-voxel points inside the field reach) on a deterministic random
   uint8 CT cube with one masked slab, at the model's view side, in fp32 on CPU.
4. Only then is it renamed into place (`os.replace`), followed by the manifest and the sidecar (also atomic). The
   source is re-hashed at the end to prove it did not change during the export. On any failure nothing is left
   behind.

    python scripts/export_release_checkpoint.py \\
        --src  runs/lift9_colab/lift9_v8b_kd55_replay25_rank20/latest_step3000.pt \\
        --out  runs/lift9_release/lift9_v8b_ema_release.pt \\
        --base-stos models/stos/stos-25.57m-linear-fs4.pt
    python scripts/export_release_checkpoint.py --verify runs/lift9_release/lift9_v8b_ema_release.pt

Exit codes: 0 OK, 2 refused (nothing written), 1 unexpected error.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from linc_vesuvius import eval_pherc0841 as ev  # noqa: E402
from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity  # noqa: E402
from vesuvius.ink_detection.stos.model import ink_logits, sample_field  # noqa: E402

MANIFEST_FORMAT = "linc_vesuvius.release_checkpoint/v1"
META_TYPES: dict[str, type] = {
    "step": int,
    "output_stride": int,
    "input_upsample": int,
    "use_stride2_refiner": bool,
    "use_geometry": bool,
}
RELEASE_KEYS: tuple[str, ...] = ("ema_model", *META_TYPES, "source_sha256")
ALLOWED_PREFIXES = ("stos.", "refiner.", "film.")
PARITY_KEYS = ("field_max_abs_diff", "dense_logit_max_abs_diff", "point_logit_max_abs_diff", "source_repeat_max_abs_diff")


class ExportError(ValueError):
    """The source cannot be exported as a release asset (fail-closed; nothing is written)."""


# --------------------------------------------------------------------------------------------------------- paths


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


# --------------------------------------------------------------------------------------------------------- checks


def read_checkpoint(path: Path) -> tuple[Any, str, int]:
    """(object, sha256, size) of a checkpoint read ONCE from disk and unpickled with weights_only=True."""
    path = Path(path)
    if not path.is_file():
        raise ExportError(f"{path}: not a regular file")
    data = path.read_bytes()
    if not data:
        raise ExportError(f"{path}: empty file")
    try:
        obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as exc:  # any unpickling / zip / format failure is a refusal
        raise ExportError(
            f"{path}: cannot be loaded with torch.load(weights_only=True); refusing to unpickle arbitrary objects "
            f"({type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''})"
        ) from exc
    return obj, hashlib.sha256(data).hexdigest(), len(data)


def _check_ema(ema: Any, where: str) -> None:
    if not isinstance(ema, Mapping) or not ema:
        raise ExportError(f"{where}: 'ema_model' must be a non-empty state dict, got {type(ema).__name__}")
    for k, v in ema.items():
        if not isinstance(k, str) or not k.startswith(ALLOWED_PREFIXES):
            raise ExportError(f"{where}: unexpected EMA key {k!r} (allowed prefixes {', '.join(ALLOWED_PREFIXES)})")
        if not isinstance(v, torch.Tensor):
            raise ExportError(f"{where}: EMA entry {k!r} is {type(v).__name__}, not a tensor")
        if v.is_floating_point() and not bool(torch.isfinite(v).all()):
            raise ExportError(f"{where}: EMA tensor {k!r} has non-finite values")
    if not any(k.startswith("stos.") for k in ema):
        raise ExportError(f"{where}: no stos.* backbone weights in 'ema_model'")


def _check_meta(ckpt: Mapping, ema: Mapping, where: str) -> dict:
    meta: dict[str, Any] = {}
    for k, typ in META_TYPES.items():
        if k not in ckpt:
            raise ExportError(f"{where}: missing architecture metadata {k!r}")
        if type(ckpt[k]) is not typ:  # exact: a bool is not a stride, a str is not a step
            raise ExportError(f"{where}: {k!r} must be {typ.__name__}, got {type(ckpt[k]).__name__} {ckpt[k]!r}")
        meta[k] = ckpt[k]
    if meta["step"] < 0 or meta["output_stride"] < 1 or meta["input_upsample"] not in (1, 2):
        raise ExportError(f"{where}: implausible metadata {meta}")
    for flag, prefix in (("use_stride2_refiner", "refiner."), ("use_geometry", "film.")):
        present = any(k.startswith(prefix) for k in ema)
        if meta[flag] != present:
            raise ExportError(
                f"{where}: {flag}={meta[flag]} but {prefix}* weights are {'present' if present else 'absent'}; "
                f"the evaluator would build a different network"
            )
    return meta


def validate_source(ckpt: Any, where: str) -> dict:
    """Fail-closed structure check of a Lift9 training checkpoint; returns its architecture metadata."""
    if not isinstance(ckpt, Mapping):
        raise ExportError(f"{where}: top-level object is {type(ckpt).__name__}, not a checkpoint dict")
    if "teacher" in ckpt:
        raise ExportError(f"{where}: native stos checkpoint ('teacher' weights); publish the upstream file as is")
    if "source_sha256" in ckpt and set(ckpt) <= set(RELEASE_KEYS):
        raise ExportError(f"{where}: already a release asset; export from the training checkpoint instead")
    if "ema_model" not in ckpt:
        raise ExportError(f"{where}: no 'ema_model'; the release is the EMA, refusing to fall back to raw weights")
    _check_ema(ckpt["ema_model"], where)
    return _check_meta(ckpt, ckpt["ema_model"], where)


def validate_release(ckpt: Any, where: str) -> dict:
    """Structure check of a release asset (exactly RELEASE_KEYS)."""
    if not isinstance(ckpt, Mapping) or set(ckpt) != set(RELEASE_KEYS):
        keys = sorted(ckpt) if isinstance(ckpt, Mapping) else type(ckpt).__name__
        raise ExportError(f"{where}: not a release asset (keys {keys})")
    _check_ema(ckpt["ema_model"], where)
    sha = ckpt["source_sha256"]
    if not (isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)):
        raise ExportError(f"{where}: source_sha256 is not a sha256 hex digest")
    return _check_meta(ckpt, ckpt["ema_model"], where)


def _state_equal(a: Mapping, b: Mapping) -> bool:
    if list(a) != list(b):
        return False
    return all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in a)


def _ema_summary(ema: Mapping[str, torch.Tensor]) -> dict:
    h = hashlib.sha256()
    for k, v in ema.items():  # serialization-independent content hash: key, dtype, shape, raw bytes, in order
        h.update(f"{k}|{str(v.dtype).removeprefix('torch.')}|{tuple(v.shape)}|".encode())
        h.update(v.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return {
        "tensors": len(ema),
        "parameters": int(sum(v.numel() for v in ema.values())),
        "bytes": int(sum(v.numel() * v.element_size() for v in ema.values())),
        "dtypes": dict(sorted(collections.Counter(str(v.dtype).removeprefix("torch.") for v in ema.values()).items())),
        "prefixes": dict(sorted(collections.Counter(k.split(".", 1)[0] for k in ema).items())),
        "content_sha256": h.hexdigest(),
    }


def build_release_payload(ckpt: Mapping, meta: dict, source_sha256: str) -> dict:
    ema = collections.OrderedDict(
        (k, v.detach().clone(memory_format=torch.contiguous_format)) for k, v in ckpt["ema_model"].items()
    )
    return {"ema_model": ema, **{k: meta[k] for k in META_TYPES}, "source_sha256": source_sha256}


# --------------------------------------------------------------------------------------------------------- parity


def _max_abs_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.shape != y.shape:
        return float("inf")
    if x.numel() == 0:
        return 0.0
    return float((x.double() - y.double()).abs().max().item())


def check_parity(
    source: Path,
    candidate: Path,
    *,
    base_stos: Path | None,
    device: str = "cpu",
    side: int | None = None,
    seed: int = 0,
    n_points: int = 4096,
) -> dict:
    """Load both files through the evaluator's loader and compare state dicts and outputs on one random cube."""
    dev = torch.device(device)
    ma, ha, side_a, stride_a, up_a, step_a, fa = ev._load_eval_model(Path(source), device=dev, base_stos_ckpt=base_stos)
    mb, hb, side_b, stride_b, up_b, step_b, fb = ev._load_eval_model(Path(candidate), device=dev, base_stos_ckpt=base_stos)
    if (side_a, stride_a, up_a, step_a) != (side_b, stride_b, up_b, step_b):
        raise ExportError(
            f"parity: the evaluator loads different models: source (side, stride, upsample, step) = "
            f"{(side_a, stride_a, up_a, step_a)} vs asset {(side_b, stride_b, up_b, step_b)}"
        )
    loaded_exact = _state_equal(ma.state_dict(), mb.state_dict())
    s = int(side or side_a)
    if s < 2 * MASK_TILE or s % MASK_TILE:
        raise ExportError(f"parity cube side {s} must be a multiple of {MASK_TILE} and >= {2 * MASK_TILE}")
    if n_points < 1:
        raise ExportError(f"parity points must be >= 1, got {n_points}")
    g = torch.Generator().manual_seed(int(seed))
    raw = torch.randint(1, 256, (s, s, s), generator=g, dtype=torch.uint8)
    raw[:, :MASK_TILE, :] = 0  # one all-zero slab of 8x8 tiles: exercises the scan-mask path
    valid = tile_validity(raw, MASK_TILE)[None].to(dev)
    ct = torch.where(valid, normalize_raw_ct(raw[None].to(dev)), 0.0)
    reach = ev._field_reach_phys(s, stride_a, up_a)
    q = torch.rand((int(n_points), 3), generator=g, dtype=torch.float64) * reach  # evaluator membership 0 <= q <= reach
    if up_a > 1:
        q = float(up_a) * q + 0.5 * (float(up_a) - 1.0)
    q32 = q.to(torch.float32).to(dev)
    with torch.no_grad():
        fa1 = fa(ct, valid).float()
        fa2 = fa(ct, valid).float()
        fb1 = fb(ct, valid).float()
        ch = fa1.shape[1]
        da = ink_logits(ha, fa1.permute(0, 2, 3, 4, 1).reshape(-1, ch)).float()
        db = ink_logits(hb, fb1.permute(0, 2, 3, 4, 1).reshape(-1, ch)).float()
        pa = ink_logits(ha, sample_field(fa1[0], q32, stride_a)).float()
        pb = ink_logits(hb, sample_field(fb1[0], q32, stride_b)).float()
    finite = all(bool(torch.isfinite(t).all()) for t in (fa1, fb1, da, db, pa, pb))
    return {
        "loader": "linc_vesuvius.eval_pherc0841._load_eval_model",
        "device": str(dev),
        "precision": "float32 (no autocast)",
        "cube_side": s,
        "seed": int(seed),
        "points": int(n_points),
        "valid_fraction": round(float(valid.float().mean()), 6),
        "view_side": int(side_a),
        "field_stride": int(stride_a),
        "input_upsample": int(up_a),
        "step": int(step_a),
        "field_shape": list(fa1.shape),
        "loaded_state_dict_bit_exact": bool(loaded_exact),
        "field_max_abs_diff": _max_abs_diff(fa1, fb1),
        "dense_logit_max_abs_diff": _max_abs_diff(da, db),
        "point_logit_max_abs_diff": _max_abs_diff(pa, pb),
        "source_repeat_max_abs_diff": _max_abs_diff(fa1, fa2),
        "outputs_finite": bool(finite),
    }


def _require_parity(par: dict) -> None:
    bad = [k for k in PARITY_KEYS if par.get(k) != 0.0]
    if bad or not par.get("state_dict_bit_exact") or not par.get("loaded_state_dict_bit_exact") or not par.get("outputs_finite"):
        raise ExportError(
            "parity failed: " + ", ".join(f"{k}={par.get(k)}" for k in (*PARITY_KEYS, "state_dict_bit_exact",
                                                                         "loaded_state_dict_bit_exact", "outputs_finite"))
        )


# --------------------------------------------------------------------------------------------------------- export


def export_release(
    src: Path,
    out: Path,
    *,
    base_stos: Path | None,
    device: str = "cpu",
    parity_side: int | None = None,
    parity_seed: int = 0,
    parity_points: int = 4096,
    force: bool = False,
) -> dict:
    """Write the EMA-only asset, its manifest and sidecar; return the manifest. Raises ExportError on refusal."""
    src, out = Path(src), Path(out)
    for p in (out, manifest_path(out), sidecar_path(out)):
        if p.is_symlink():
            raise ExportError(f"{p}: is a symlink; refusing to write through it")
    if os.path.realpath(out) == os.path.realpath(src):
        raise ExportError(f"{out}: is the source checkpoint; refusing to overwrite it")
    if out.exists() and not force:
        raise ExportError(f"{out}: exists; pass --force to replace it")
    if out.exists() and not out.is_file():
        raise ExportError(f"{out}: exists and is not a regular file")
    if base_stos is not None and not Path(base_stos).is_file():
        raise ExportError(f"{base_stos}: base stos checkpoint not found (it defines the Lift9ArmS architecture)")

    ckpt, src_sha, src_size = read_checkpoint(src)
    meta = validate_source(ckpt, src.name)
    payload = build_release_payload(ckpt, meta, src_sha)
    dropped = sorted(k for k in ckpt if k not in RELEASE_KEYS)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(out)
    try:
        with open(tmp, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        rel = torch.load(tmp, map_location="cpu", weights_only=True)
        validate_release(rel, tmp.name)
        exact = (
            _state_equal(ckpt["ema_model"], rel["ema_model"])
            and all(rel[k] == meta[k] and type(rel[k]) is type(meta[k]) for k in META_TYPES)
            and rel["source_sha256"] == src_sha
        )
        par = check_parity(src, tmp, base_stos=base_stos, device=device, side=parity_side, seed=parity_seed,
                           n_points=parity_points)
        parity = {"state_dict_bit_exact": bool(exact), **par}
        _require_parity(parity)
        if sha256_file(src) != src_sha:
            raise ExportError(f"{src}: changed while it was being exported")
        out_sha, out_size = sha256_file(tmp), tmp.stat().st_size
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)

    doc = {
        "format": MANIFEST_FORMAT,
        "file": out.name,
        "sha256": out_sha,
        "size_bytes": out_size,
        "size_ratio": round(out_size / src_size, 6),
        "keys": list(RELEASE_KEYS),
        "metadata": meta,
        "source": {"name": f"{src.parent.name}/{src.name}", "sha256": src_sha, "size_bytes": src_size,
                   "keys": sorted(ckpt)},
        "dropped_keys": dropped,
        "ema_state": _ema_summary(payload["ema_model"]),
        "base_stos": ({"name": Path(base_stos).name, "sha256": sha256_file(Path(base_stos))} if base_stos else None),
        "parity": parity,
        "torch_version": torch.__version__,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    _write_text_atomic(manifest_path(out), json.dumps(doc, indent=2, allow_nan=False) + "\n")
    _write_text_atomic(sidecar_path(out), f"{out_sha}  {out.name}\n")
    return doc


def verify_release(path: Path) -> dict:
    """Re-check a published asset against its manifest and sidecar (sha256, size, structure)."""
    path = Path(path)
    if not path.is_file() or not manifest_path(path).is_file() or not sidecar_path(path).is_file():
        raise ExportError(f"{path}: asset, {manifest_path(path).name} and {sidecar_path(path).name} must all exist")
    man = json.loads(manifest_path(path).read_text(encoding="utf-8"))
    if man.get("format") != MANIFEST_FORMAT or man.get("file") != path.name:
        raise ExportError(f"{manifest_path(path)}: not the manifest of {path.name}")
    sha = sha256_file(path)
    if sha != man.get("sha256") or path.stat().st_size != man.get("size_bytes"):
        raise ExportError(f"{path}: sha256/size {sha}/{path.stat().st_size} != manifest {man.get('sha256')}/{man.get('size_bytes')}")
    if sidecar_path(path).read_text(encoding="utf-8").split() != [sha, path.name]:
        raise ExportError(f"{sidecar_path(path)}: does not match {path.name}")
    ckpt, _, _ = read_checkpoint(path)
    meta = validate_release(ckpt, path.name)
    if meta != man.get("metadata") or _ema_summary(ckpt["ema_model"]) != man.get("ema_state"):
        raise ExportError(f"{path}: contents differ from the manifest's metadata / EMA summary")
    return {"file": path.name, "sha256": sha, "size_bytes": man["size_bytes"], "metadata": meta,
            "tensors": man["ema_state"]["tensors"], "source_sha256": ckpt["source_sha256"]}


# --------------------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=None, help="Lift9 training checkpoint (latest.pt) with ema_model")
    ap.add_argument("--out", type=Path, default=None, help="release asset path (.pt)")
    ap.add_argument("--base-stos", type=Path, default=None, help="stos-25.57m-linear-fs4.pt (Lift9ArmS architecture)")
    ap.add_argument("--device", default="cpu", help="parity device (default cpu, fp32)")
    ap.add_argument("--parity-side", type=int, default=None, help="parity cube side (default: the model's view side)")
    ap.add_argument("--parity-seed", type=int, default=0)
    ap.add_argument("--parity-points", type=int, default=4096)
    ap.add_argument("--force", action="store_true", help="replace an existing asset")
    ap.add_argument("--verify", type=Path, default=None, help="only re-check an existing asset against its manifest")
    args = ap.parse_args(argv)
    try:
        if args.verify is not None:
            if args.src is not None or args.out is not None:
                raise ExportError("--verify takes no --src/--out")
            res = verify_release(args.verify)
            print(f"export_release_checkpoint: VERIFIED {res['file']} sha256 {res['sha256']} ({res['size_bytes']:,} bytes, "
                  f"{res['tensors']} EMA tensors, step {res['metadata']['step']}, source {res['source_sha256'][:16]}...)")
            return 0
        if args.src is None or args.out is None or args.base_stos is None:
            raise ExportError("--src, --out and --base-stos are required (or --verify PATH)")
        doc = export_release(args.src, args.out, base_stos=args.base_stos, device=args.device,
                             parity_side=args.parity_side, parity_seed=args.parity_seed,
                             parity_points=args.parity_points, force=args.force)
    except ExportError as exc:
        print(f"export_release_checkpoint: REFUSED: {exc}", file=sys.stderr)
        return 2
    par, ema = doc["parity"], doc["ema_state"]
    print(f"export_release_checkpoint: OK -> {args.out}")
    print(f"  asset    {doc['file']}  {doc['size_bytes']:,} bytes ({100 * doc['size_ratio']:.1f} % of the source)  sha256 {doc['sha256']}")
    print(f"  source   {doc['source']['name']}  {doc['source']['size_bytes']:,} bytes  sha256 {doc['source']['sha256']}")
    print(f"  kept     ema_model ({ema['tensors']} tensors, {ema['parameters']:,} parameters, {ema['dtypes']}) + "
          f"{', '.join(f'{k}={v}' for k, v in doc['metadata'].items())}")
    print(f"  dropped  {', '.join(doc['dropped_keys']) or '(nothing)'}")
    print(f"  parity   EMA tensors bit-exact; evaluator-loaded state dicts bit-exact; {par['cube_side']}^3 cube on "
          f"{par['device']} ({par['valid_fraction']:.3f} valid), field / dense logits / {par['points']} point logits: "
          f"max |diff| = 0.0 (source repeat 0.0)")
    print(f"  manifest {manifest_path(args.out).name}; sidecar {sidecar_path(args.out).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
