#!/usr/bin/env python3
"""Freeze per-checkpoint logit scales (sigma) for a pre-registered ensemble, on Track A validation data only.

`python -m linc_vesuvius.eval_pherc0841 --ensemble --logit-scale-json FILE` averages member logits with weights
w_m / sigma_m (`eval_pherc0841._frozen_member_weights`). For a rank metric a per-member offset cannot change the
AUC, so this is z-scoring each member. sigma_m has to be fixed BEFORE PHerc0841 is touched, on clean-training
validation data. This script measures it on the Lift9 validation split (PHerc0814, a whole held-out scroll) and
writes the file the evaluator reads:

    {"_meta": {"format": "linc_vesuvius.logit_scale/v1", "calibration_scrolls": ["PHerc0814"], ...},
     "<checkpoint basename>": {"sigma": ..., "mean": ..., "n": ..., ...}, ...}

What sigma is. For each validation crop every member computes its field once, through the evaluator's own loader
and forward. At every Lift9 surface point of the crop, the logit is sampled at the 9 normal offsets -4..+4 voxels
with the evaluator's `sample_field` + `ink_logits`: exactly the per-query logits that `--ensemble` averages. sigma
is their population standard deviation (ddof 0) over all kept queries. A point is kept only if, for every member,
its whole ray lies inside the field reach and inside the central `--core-frac` of the crop (where the Gaussian
blend puts most weight), and the voxel nearest each ray sample is inside the scan mask (upstream's gate). All
members are scored on the same points. The band-max and offset-0 standard deviations are reported as well.

What it never uses. Labels: the crops come from the trainer's own validation stream (`Lift9CropDataset`,
split="val", augment=False), and only CT, the scan mask, surface points, normals and the padding mask are read.
PHerc0841: before any model is loaded, the inputs are refused if the manifest, any segment, path or volume URL
points at an evaluation-only scroll (by scroll id, volume id or benchmark segment id), or if the file is an
`eval_pherc0841` output (`--save-preds` arrays or result JSON). Calibration scrolls must be clean-training scrolls
(`linc_vesuvius.guard`), the rule the evaluator enforces again when it reads the file.

    python scripts/calibrate_logit_scale.py \\
        --checkpoints "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" lift9_v8b_ema_release.pt \\
        --base-stos "$VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt" \\
        --lift9-manifest "$VESUVIUS_DATA/data/lift9/manifest.json" --cache-dir "$VESUVIUS_DATA/cache/train" \\
        --crop-side 256 --bags-per-crop 2048 --n-crops 64 --seed 819 --device cuda \\
        --out results/logit_scale_val.json

`--seed 819 --crop-side 256 --bags-per-crop 2048 --n-crops 64` reproduces the validation crops of the v8 runs
(`colab_train_lift9 --seed 42 --crop-side 256 --bags-per-crop 2048 --val-crops 64`: its validation stream is seeded
with seed + 777). Exit codes: 0 OK, 2 refused (nothing written), 1 unexpected error.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import itertools
import json
import math
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from linc_vesuvius import eval_pherc0841 as ev  # noqa: E402
from linc_vesuvius import guard  # noqa: E402
from linc_vesuvius.guard import GuardError, canonical_scroll_id  # noqa: E402
from vesuvius.ink_detection.stos.model import ink_logits, sample_field  # noqa: E402

FORMAT = "linc_vesuvius.logit_scale/v1"
SCAN = "9.366um"
STATISTIC = (
    "population std (ddof 0) of per-query logits at normal offsets -4..+4 voxels of Lift9 validation surface points "
    "(the quantity eval_pherc0841 --ensemble averages), single window per crop, paired over members"
)


class CalibrationError(ValueError):
    """Inputs or statistics that cannot produce a valid logit-scale file (fail-closed; nothing is written)."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------- guard


def _eval_only_tokens() -> dict[str, str]:
    """Identifier -> evaluation-only scroll: scroll ids, volume ids and the benchmark's segment ids."""
    toks: dict[str, str] = {}
    for sid, entry in guard._MANIFEST["eval_only_scrolls"].items():
        num = sid.removeprefix("PHerc")
        vols = {str(v) for k, v in entry.items() if k.startswith("volume")}
        for t in {sid, num, *vols}:
            if len(t) >= 4:
                toks[t] = sid
    for seg in ev.SEGMENTS:  # surface benchmark segments (all on the evaluation scroll)
        for t in {str(seg), str(seg).split("-", 1)[0]}:
            if len(t) >= 4:
                toks[t] = next(iter(guard.EVAL_ONLY_SCROLLS)) if len(guard.EVAL_ONLY_SCROLLS) == 1 else "evaluation-only"
    return toks


_EVAL_TOKENS = _eval_only_tokens()
_EVAL_RX = re.compile(
    r"(?<![A-Za-z0-9])(?:PHerc[\s._-]*)?(?:"
    + "|".join(re.escape(t) for t in sorted(_EVAL_TOKENS, key=len, reverse=True))
    + r")(?![A-Za-z0-9])",
    re.I,
)


def _strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def _eval_hits(obj: Any) -> list[str]:
    hits = set()
    for s in _strings(obj):
        for m in _EVAL_RX.finditer(s):
            tok = re.sub(r"^PHerc[\s._-]*", "", m.group(0), flags=re.I)
            hits.add(_EVAL_TOKENS.get(tok) or _EVAL_TOKENS.get(f"PHerc{tok}") or m.group(0))
    return sorted(hits)


def check_calibration_scrolls(scrolls: Sequence[str]) -> list[str]:
    """Canonical, sorted calibration scrolls; each must be a clean-training scroll (never PHerc0841)."""
    if not scrolls:
        raise GuardError("no calibration scrolls given")
    out = []
    for s in scrolls:
        cid = canonical_scroll_id(str(s))
        if cid in guard.EVAL_ONLY_SCROLLS:
            raise GuardError(f"{cid} is evaluation-only: it is never used for training, validation or calibration")
        if cid not in guard.CLEAN_TRAINING_SCROLLS:
            raise GuardError(f"{cid} is not a clean-training scroll; logit scales must come from Track A val scrolls")
        out.append(cid)
    return sorted(set(out))


def refuse_evaluation_artifact(path: Path) -> None:
    """Refuse eval_pherc0841 outputs (they carry PHerc0841 labels) whatever the file is called."""
    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head == b"PK\x03\x04":  # zip: an .npz (or a checkpoint), never a manifest
        try:
            with np.load(path, allow_pickle=False) as z:
                files = list(z.files)
                meta = json.loads(str(z["meta"])) if "meta" in files else {}
        except Exception:
            files, meta = [], {}
        if meta.get("format") == ev.PREDS_FORMAT or meta.get("scan") == SCAN or _eval_hits(files):
            raise GuardError(f"{path.name}: eval_pherc0841 predictions with PHerc0841 labels; never a calibration input")
        raise CalibrationError(f"{path.name}: a zip archive, not a Lift9 manifest")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"{path.name}: not a JSON Lift9 manifest ({exc})") from exc
    if isinstance(doc, Mapping) and (
        isinstance(doc.get("results"), list)
        or doc.get("format") in (ev.PREDS_FORMAT, "linc_vesuvius.bootstrap_compare/v1")
        or "mean_over_segments" in doc
        or doc.get("scan") == SCAN
    ):
        raise GuardError(f"{path.name}: an eval_pherc0841 / bootstrap result on PHerc0841; never a calibration input")


def load_val_manifest(path: Path) -> tuple[dict, list[str]]:
    """Fail-closed Lift9 manifest check; returns (manifest, canonical val scrolls). Loads no CT and no model."""
    path = Path(path)
    if not path.is_file():
        raise CalibrationError(f"{path}: not a file")
    refuse_evaluation_artifact(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping) or not isinstance(doc.get("segments"), list):
        raise CalibrationError(f"{path.name}: not a Lift9 manifest (no 'segments' list)")
    hits = _eval_hits(doc)
    if hits:
        raise GuardError(f"{path.name}: references the evaluation-only scroll ({', '.join(hits)}); refusing to calibrate")
    val = set()
    for seg in doc["segments"]:
        if not isinstance(seg, Mapping):
            raise CalibrationError(f"{path.name}: malformed segment entry {seg!r}")
        cid = canonical_scroll_id(str(seg.get("scroll", "")))
        if cid in guard.EVAL_ONLY_SCROLLS:
            raise GuardError(f"{path.name}: segment on evaluation-only {cid}; refusing to calibrate")
        if cid not in guard.ALL_KNOWN_SCROLLS:
            raise GuardError(f"{path.name}: unknown scroll {cid} (fail-closed)")
        if seg.get("status") == "ok" and seg.get("split") == "val":
            val.add(cid)
    if not val:
        raise CalibrationError(f"{path.name}: no status=ok split=val segments to calibrate on")
    guard.verify_guard_sha(doc.get("guard_sha"))
    return dict(doc), check_calibration_scrolls(sorted(val))


# --------------------------------------------------------------------------------------------------------- members


def member_names(paths: Sequence[Path]) -> list[str]:
    """The evaluator keys members by checkpoint basename; they must be unique."""
    names = [Path(p).name for p in paths]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise CalibrationError(f"duplicate checkpoint basenames {dup}: eval_pherc0841 keys members by basename")
    if not names or any(n in ("", "_meta") for n in names):
        raise CalibrationError(f"bad checkpoint names {names}")
    return names


@dataclass
class Member:
    name: str
    sha256: str
    fwd: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    head: Any
    side: int
    stride: int
    up_k: int
    step: int
    device: torch.device


def load_members(paths: Sequence[Path], *, base_stos: Path | None, device: str | torch.device) -> list[Member]:
    names = member_names(paths)
    dev = torch.device(device)
    out = []
    for name, p in zip(names, paths, strict=True):
        _, head, side, stride, up_k, step, fwd = ev._load_eval_model(Path(p), device=dev, base_stos_ckpt=base_stos)
        out.append(Member(name, sha256_file(Path(p)), fwd, head, int(side), int(stride), int(up_k), int(step), dev))
    return out


# --------------------------------------------------------------------------------------------------------- statistic


def _crop_arrays(crop: Mapping) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """CT, scan mask, points, normals and padding mask of one crop (labels are never read)."""
    ct, valid, p, n, w = crop["ct"], crop["valid"], crop["p0_local"], crop["normal"], crop["weight"]
    if ct.ndim == 3:  # straight from the dataset: add the batch dimension
        ct, valid, p, n, w = ct[None], valid[None], p[None], n[None], w[None]
    if ct.ndim != 4 or ct.shape[0] != 1 or len(set(ct.shape[1:])) != 1:
        raise CalibrationError(f"expected one cubic crop, got CT shape {tuple(ct.shape)}")
    as64 = lambda t: t[0].detach().cpu().numpy().astype(np.float64)  # noqa: E731
    return ct.float(), valid.bool(), as64(p), as64(n), as64(w)


def collect_member_logits(
    members: Sequence[Member], crops: Iterable[Mapping], *, core_frac: float = 0.5, autocast: bool = True
) -> tuple[dict[str, np.ndarray], dict]:
    """(points, 9) per-query logits per member on the same kept points of every crop, plus bookkeeping."""
    if not members:
        raise CalibrationError("no members")
    if not (0.0 < core_frac <= 1.0):
        raise CalibrationError(f"--core-frac must be in (0, 1], got {core_frac}")
    offs = np.asarray(ev.OFFSETS[SCAN], dtype=np.float64)
    dev = members[0].device
    out: dict[str, list[np.ndarray]] = {m.name: [] for m in members}
    kept_index: list[np.ndarray] = []
    n_crops = n_rows = 0
    for crop in crops:
        ct, valid, p, n, w = _crop_arrays(crop)
        side = int(ct.shape[-1])
        rows = np.flatnonzero(w > 0.0)  # padding rows have mask 0
        q = p[rows][:, None, :] + offs[None, :, None] * n[rows][:, None, :]  # (R, O, 3) crop-local voxels
        reach = min(ev._field_reach_phys(side, m.stride, m.up_k) for m in members)
        lo = 0.5 * (1.0 - core_frac) * (side - 1)
        hi = min(reach, (side - 1) - lo)
        inside = np.isfinite(q).all(axis=(1, 2)) & (q >= lo).all(axis=(1, 2)) & (q <= hi).all(axis=(1, 2))
        near = np.clip(np.floor(q.astype(np.float32) + np.float32(0.5)), 0, side - 1).astype(np.int64)
        mask = valid[0].cpu().numpy()
        seen = mask[near[..., 0], near[..., 1], near[..., 2]].all(axis=1)
        keep = inside & seen
        kept_index.append(np.flatnonzero(keep))
        n_crops += 1
        n_rows += len(rows)
        if not keep.any():
            continue
        qk = q[keep].reshape(-1, 3)
        ct_d, valid_d = ct.to(dev), valid.to(dev)
        for m in members:
            with torch.no_grad():
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                    enabled=bool(autocast) and dev.type in ("cuda", "mps")):
                    field = m.fwd(ct_d, valid_d)
                qq = qk if m.up_k == 1 else float(m.up_k) * qk + 0.5 * (float(m.up_k) - 1.0)
                feats = sample_field(field[0].float(), torch.from_numpy(qq.astype(np.float32)).to(dev), m.stride)
                lg = ink_logits(m.head, feats).float().cpu().numpy().astype(np.float64)
            out[m.name].append(lg.reshape(-1, len(offs)))
    logits = {k: (np.concatenate(v) if v else np.empty((0, len(offs)))) for k, v in out.items()}
    info = {"crops": n_crops, "rows": int(n_rows), "points": int(next(iter(logits.values())).shape[0]),
            "kept_index": kept_index, "core_frac": float(core_frac), "offsets_vox": offs.tolist()}
    return logits, info


def summarize_logits(x: np.ndarray, *, min_points: int = 1000) -> dict:
    """sigma = population std over all queries; band-max and offset-0 spreads for reference."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] < int(min_points):
        raise CalibrationError(f"{a.shape[0] if a.ndim else 0} calibration points < --min-points {min_points}")
    if not np.isfinite(a).all():
        raise CalibrationError("non-finite logits")
    sigma = float(a.std())
    if not (math.isfinite(sigma) and sigma > 0.0):
        raise CalibrationError(f"sigma {sigma} cannot normalise a member")
    bm = a.max(axis=1)
    q = np.percentile(a, [1, 50, 99])
    return {
        "sigma": sigma,
        "mean": float(a.mean()),
        "n": int(a.size),
        "points": int(a.shape[0]),
        "offsets": int(a.shape[1]),
        "sigma_band_max": float(bm.std()),
        "mean_band_max": float(bm.mean()),
        "sigma_point": float(a[:, a.shape[1] // 2].std()),
        "quantiles": {"p01": float(q[0]), "p50": float(q[1]), "p99": float(q[2])},
    }


# --------------------------------------------------------------------------------------------------------- file


def build_logit_scale_doc(stats: Mapping[str, Mapping], calibration_scrolls: Sequence[str], meta: Mapping) -> dict:
    scrolls = check_calibration_scrolls(calibration_scrolls)
    if not stats:
        raise CalibrationError("no members")
    doc: dict[str, Any] = {"_meta": {"format": FORMAT, "calibration_scrolls": scrolls, **dict(meta)}}
    for name, st in stats.items():
        if not isinstance(name, str) or not name or name == "_meta" or "/" in name or "\\" in name:
            raise CalibrationError(f"bad member name {name!r}: must be a checkpoint basename")
        sig = st.get("sigma") if isinstance(st, Mapping) else None
        if isinstance(sig, bool) or not isinstance(sig, (int, float)) or not math.isfinite(sig) or sig <= 0.0:
            raise CalibrationError(f"{name}: sigma must be a finite positive number, got {sig!r}")
        doc[name] = dict(st)
    return doc


def check_logit_scale_doc(path: Path, names: Sequence[str]) -> np.ndarray:
    """The evaluator's own reader: returns the frozen member weights it would use (equal base weights)."""
    return ev._frozen_member_weights(list(names), None, Path(path))


def write_logit_scale_json(path: Path, doc: Mapping) -> Path:
    """Atomic write, then a round trip through eval_pherc0841._frozen_member_weights before it lands."""
    path = Path(path)
    names = [k for k in doc if k != "_meta"]
    text = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        check_logit_scale_doc(tmp, names)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


# --------------------------------------------------------------------------------------------------------- data


def lift9_val_crops(
    manifest: Path, *, crop_side: int, bags_per_crop: int, n_crops: int, seed: int, cache_dir: Path | None,
    cache_gb: int = 20,
) -> Iterator[Mapping]:
    """The trainer's un-augmented validation stream (split="val"), first `n_crops` crops."""
    from linc_vesuvius.colab_train_lift9 import Lift9CropDataset

    try:
        ds = Lift9CropDataset(
            Path(manifest), crop_side=int(crop_side), bags_per_crop=int(bags_per_crop), split="val",
            cache_dir=Path(cache_dir) if cache_dir else None, total_cache_gb=int(cache_gb), seed=int(seed),
            start_step=0, augment=False, compute_geom=False, pos_anchor_prob=0.50,
        )
    except GuardError:
        raise
    except RuntimeError as exc:
        raise CalibrationError(f"{Path(manifest).name}: {exc}") from exc
    return itertools.islice(iter(ds), int(n_crops))


# --------------------------------------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True, help="ensemble members (basenames unique)")
    ap.add_argument("--base-stos", type=Path, default=None, help="stos-25.57m-linear-fs4.pt (Lift9ArmS architecture)")
    ap.add_argument("--lift9-manifest", type=Path, required=True, help="Lift9 manifest; its split=val segments are used")
    ap.add_argument("--cache-dir", type=Path, default=None, help="CT chunk cache (as for training)")
    ap.add_argument("--cache-gb", type=int, default=20)
    ap.add_argument("--crop-side", type=int, default=256)
    ap.add_argument("--bags-per-crop", type=int, default=2048)
    ap.add_argument("--n-crops", type=int, default=64)
    ap.add_argument("--seed", type=int, default=819, help="validation stream seed (the trainer uses --seed + 777)")
    ap.add_argument("--core-frac", type=float, default=0.5, help="keep rays inside this central fraction of the crop")
    ap.add_argument("--min-points", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-autocast", action="store_true", help="fp32 on CUDA/MPS (the evaluator uses bf16 autocast)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        names = member_names(args.checkpoints)
        if args.n_crops < 1 or args.crop_side < 16 or args.crop_side % 8 or not (0.0 < args.core_frac <= 1.0):
            raise CalibrationError("need --n-crops >= 1, --crop-side a multiple of 8 (>= 16), 0 < --core-frac <= 1")
        manifest, scrolls = load_val_manifest(args.lift9_manifest)  # before any model or CT is loaded
        val = [s for s in manifest["segments"] if s.get("status") == "ok" and s.get("split") == "val"]
        try:
            vox = [float(s["voxel_um"]) for s in val]
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationError(f"{args.lift9_manifest.name}: a val segment has no usable voxel_um ({exc!r})") from exc
        if not all(math.isfinite(v) and v > 0 for v in vox):
            raise CalibrationError(f"{args.lift9_manifest.name}: val segment voxel sizes {vox} are not positive")
        guard.check_infer_crop_edge((args.crop_side,) * 3, max(vox))
        for c in args.checkpoints:
            if not c.is_file():
                raise CalibrationError(f"{c}: checkpoint not found")
        members = load_members(args.checkpoints, base_stos=args.base_stos, device=args.device)
        crops = lift9_val_crops(args.lift9_manifest, crop_side=args.crop_side, bags_per_crop=args.bags_per_crop,
                                n_crops=args.n_crops, seed=args.seed, cache_dir=args.cache_dir, cache_gb=args.cache_gb)
        logits, info = collect_member_logits(members, crops, core_frac=args.core_frac, autocast=not args.no_autocast)
        if info["crops"] < args.n_crops:
            raise CalibrationError(f"only {info['crops']} of {args.n_crops} validation crops were produced")
        stats = {
            m.name: {**summarize_logits(logits[m.name], min_points=args.min_points), "checkpoint_sha256": m.sha256,
                     "step": m.step, "view_side": m.side, "field_stride": m.stride, "input_upsample": m.up_k}
            for m in members
        }
        meta = {
            "statistic": STATISTIC,
            "split": "val",
            "labels_read": False,
            "source": {
                "manifest": args.lift9_manifest.name,
                "manifest_sha256": sha256_file(args.lift9_manifest),
                "val_segments": len(val),
                "crops": info["crops"],
                "crop_side": int(args.crop_side),
                "bags_per_crop": int(args.bags_per_crop),
                "seed": int(args.seed),
                "core_frac": float(args.core_frac),
                "offsets_vox": info["offsets_vox"],
                "rows": info["rows"],
                "points": info["points"],
            },
            "device": str(members[0].device),
            "autocast_bf16": bool(not args.no_autocast and members[0].device.type in ("cuda", "mps")),
            "evaluator_contract": "eval_pherc0841._frozen_member_weights: weight_m = w_m / sigma_m, normalised",
            "guard_sha": guard.guard_sha(),
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
        doc = build_logit_scale_doc(stats, scrolls, meta)
        write_logit_scale_json(args.out, doc)
    except (GuardError, CalibrationError) as exc:
        print(f"calibrate_logit_scale: REFUSED: {exc}", file=sys.stderr)
        return 2
    w = check_logit_scale_doc(args.out, names)
    print(f"calibrate_logit_scale: OK -> {args.out}")
    print(f"  calibration scrolls {', '.join(scrolls)} (split val, {info['crops']} crops of {args.crop_side}^3, "
          f"{info['points']:,} points x {len(info['offsets_vox'])} offsets, core {args.core_frac:.2f}, seed {args.seed})")
    for name, wi in zip(names, w, strict=True):
        s = stats[name]
        print(f"  {name:<40} sigma {s['sigma']:.4f} (mean {s['mean']:+.3f}; band-max sigma {s['sigma_band_max']:.4f}) "
              f"-> equal-weight ensemble weight {wi:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
