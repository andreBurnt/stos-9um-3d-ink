#!/usr/bin/env python3
"""Tier-2 cross-scan teacher-distillation targets for Lift9 v8 (Track A, public scrolls only).

Implements docs/FABLE_V6_BREAKTHROUGH_AUDIT.md section 3.5 "Tier 2: real cross-scan pairs", use (ii):
run the pretrained stos teacher on the ~2.4 um scan, where it is in-distribution, along normal rays
of a registered surface, and store its depth profile as a soft target for the ~9 um student:

    P_9(u, v, t) = X_9(u, v) + t * n_9(u, v)      <->      P_2.4 = W_{9 -> 2.4}(P_9)
    L_xkd = mean_t BCE(sigmoid(z_T(t)), z_S(P_9(u, v, t)))

What is paired (verified on S3 2026-12-10, see docs/TIER2_BUILD_VERIFICATION.md)
---------------------------------------------------------------------------------
Each scroll has ONE human-reviewed "r2" registration (similarity/affine + thin-plate-spline bend) and
segment meshes on both scans that share one UV grid and are *exact* images of each other under that
warp (max 0.01 um). So ``X_9[i, j]`` and ``X_2.4[i, j]`` are the same physical point up to the
registration's own hold-out residual, which this script recomputes from ``holdout.json`` and gates.

    scroll        Lift9 scan (lo)             teacher scan (hi)           lo mesh / hi mesh
    PHerc0139     20250728140407  9.362 um    20260102150214  2.399 um    -9.362um-t2 / 20260930100252-2.399um
    PHerc0009B    20250521125136  8.640 um    20250820154339  2.401 um    -8.64um     / -2.401um-t2
    PHerc0500P2   20250820143440  9.362 um    20250526151718  2.215 um    -9.362um-t2 / -2.215um-t2

Ray mapping. ``--ray-mode warp`` (default) pushes every 9 um sample point through the published warp,
which is exact for the registration and has no normal-sign or voxel-ratio ambiguity. ``--ray-mode
formula`` uses the audit's ``P_2.4 = X_2.4 + t' n_2.4`` with ``t' = t * voxel_9 / voxel_2.4``; the dry
run measures how far the two disagree (sub-micron) and checks ``n_9`` against the pushed-forward
``n_2.4`` (Jacobian of the warp) so a flipped normal fails closed.

I/O budget. The hi-res volumes are zarr v2 with *uncompressed* 128^3 uint8 chunks, so a chunk-aligned
128^3 teacher window is exactly one 2.1 MB object. Windows are therefore snapped to the chunk grid and
only surface points whose whole ray lies in the window core (``--edge-margin``) are kept:
200 patches/scroll -> 600 objects -> 1.26 GB.

Mesh vertices are 86-192 um apart, far sparser than a 307 um window, so the surface is sampled on a
bilinear sub-lattice of the shared UV grid (``--surface-pitch-vox9``, default 1 lo voxel). Pass
``--surface-pitch-vox9 0`` to keep only true grid vertices.

Guard. Hard allowlist of three scrolls; every URL is checked against it before any request; every patch
goes through ``guard.check_z_range(..., purpose="train")`` on both scans; outputs carry ``guard_sha``.

Outputs (``--out-dir``, default /content/tier2_distill):
  targets_train.parquet   zstd; one row per surface point with CT on the whole ray in BOTH scans: scroll, segment, patch_id, u, v, p9_zyx,
                          n9_zyx, p24_zyx, z_teacher_17, n_ct_valid, voxel9_um, voxel_hi_um
  manifest.json           guard_sha, registration residuals, per-scroll counts, bytes, timings

Usage::

    # CPU-only metadata verification (no torch, no GPU, a few MB of meshes)
    python scripts/build_tier2_distill_targets.py --dry-run-metadata
    # Colab build
    PYTHONPATH=/content/linc-vesuvius:/content/villa/vesuvius/src python \\
      scripts/build_tier2_distill_targets.py --patches-per-scroll 200 \\
      --checkpoint /content/models/stos-25.57m-linear-fs4.pt --out-dir /content/tier2_distill
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as _dt
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from linc_vesuvius import guard  # noqa: E402
from linc_vesuvius.guard import GuardError, canonical_scroll_id, check_z_range, guard_sha, verify_guard_sha  # noqa: E402

# --------------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------------

SCHEMA = "tier2_distill/v1"
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
HTTP_HEADERS = {"User-Agent": "tier2-distill-builder/1.0"}
CHUNK = 128
OVERPLAN = 1.15  # spare candidate windows per scroll, used only when a window is masked/empty CT
N_OFFSETS = 17
T_MAX_VOX9 = 6.0
DEFAULT_OUT = "/content/tier2_distill"
DEFAULT_CACHE = "/content/tier2_cache"
DEFAULT_CKPT = "/content/models/stos-25.57m-linear-fs4.pt"
LINES_UP = "lines-up"


@dataclass(frozen=True)
class PairSpec:
    """One scroll's verified cross-scan pair. ``moving`` is the side the transform file maps *from*."""

    scroll: str
    lo_volume: str
    lo_um: float
    hi_volume: str
    hi_um: float
    lo_mesh_suffix: str  # appended to "<segment-id>-on-"
    hi_mesh_suffix: str
    transform: str
    moving: str  # "hi" or "lo"

    @property
    def lo_volume_id(self) -> str:
        return self.lo_volume.split("-", 1)[0]

    @property
    def lo_url(self) -> str:
        return f"{BUCKET}/{self.scroll}/volumes/{self.lo_volume}"

    @property
    def hi_url(self) -> str:
        return f"{BUCKET}/{self.scroll}/volumes/{self.hi_volume}"

    @property
    def transform_url(self) -> str:
        return f"{BUCKET}/{self.scroll}/transforms/{self.transform}"


PAIRS: dict[str, PairSpec] = {
    "PHerc0139": PairSpec(
        scroll="PHerc0139",
        lo_volume="20250728140407-9.362um-1.2m-113keV-masked.zarr",
        lo_um=9.362,
        hi_volume="20260102150214-2.399um-0.2m-78keV-masked.zarr",
        hi_um=2.399,
        lo_mesh_suffix="20250728140407-9.362um-t2.tifxyz",
        # 20260930100252 is registered to 20260102150214 by an identity r1 transform; this mesh is the
        # one the r2 warp maps exactly onto the 9.362um-t2 mesh. The 2.403um-t2 meshes are a different scan.
        hi_mesh_suffix="20260930100252-2.399um.tifxyz",
        transform="20260102150214-to-20250728140407-r2",
        moving="hi",
    ),
    "PHerc0009B": PairSpec(
        scroll="PHerc0009B",
        lo_volume="20250521125136-8.640um-1.2m-116keV-masked.zarr",
        lo_um=8.64,
        hi_volume="20250820154339-2.401um-0.3m-77keV-masked.zarr",
        hi_um=2.401,
        lo_mesh_suffix="20250521125136-8.64um.tifxyz",
        hi_mesh_suffix="20250820154339-2.401um-t2.tifxyz",
        transform="20250521125136-to-20250820154339-r2",
        moving="lo",
    ),
    "PHerc0500P2": PairSpec(
        scroll="PHerc0500P2",
        lo_volume="20250820143440-9.362um-1.2m-113keV-masked.zarr",
        lo_um=9.362,
        hi_volume="20250526151718-2.215um-0.4m-111keV-masked.zarr",
        hi_um=2.215,
        lo_mesh_suffix="20250820143440-9.362um-t2.tifxyz",
        hi_mesh_suffix="20250526151718-2.215um-t2.tifxyz",
        transform="20250526151718-to-20250820143440-r2",
        moving="hi",
    ),
}


def log(msg: str) -> None:
    print(f"[tier2 {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def ray_offsets() -> np.ndarray:
    """The 17 normal offsets in lo-scan (9 um) voxels: -6 .. +6 in steps of 0.75."""
    return np.linspace(-T_MAX_VOX9, T_MAX_VOX9, N_OFFSETS)


# --------------------------------------------------------------------------------------------------
# Guard
# --------------------------------------------------------------------------------------------------


def pair_for(raw_scroll: str) -> PairSpec:
    """Allowlisted, guard-clean training scroll -> its pair spec. Everything else raises ``GuardError``."""
    cid = canonical_scroll_id(raw_scroll)
    if cid in guard.EVAL_ONLY_SCROLLS:
        raise GuardError(f"Leakage blocked: {cid} is eval-only and can never enter Tier-2 distillation")
    if cid in guard.RESERVED_REGIONS:
        raise GuardError(f"{cid} is a reserved Grand Prize scroll and is not supported by Tier-2")
    if cid not in PAIRS or cid not in guard.CLEAN_TRAINING_SCROLLS:
        raise GuardError(f"Fail-closed: scroll {raw_scroll!r} (canonical {cid!r}) is not on the Tier-2 allowlist")
    spec = PAIRS[cid]
    clean = guard._MANIFEST["clean_training_scrolls"][cid]
    if str(clean["volume"]) != spec.lo_volume_id or abs(float(clean["voxel_um"]) - spec.lo_um) > 1e-6:
        raise GuardError(f"{cid}: Tier-2 lo scan {spec.lo_volume} is not the guard manifest's Lift9 scan {clean}")
    return spec


def assert_allowed_url(url: str) -> str:
    """Every request must target ``<bucket>/<allowlisted scroll>/...``; anything else is refused unsent."""
    prefix = BUCKET + "/"
    q = urllib.parse.urlsplit(url)
    if not url.startswith(prefix):
        raise GuardError(f"refusing URL outside the open-data bucket: {url}")
    path = urllib.parse.unquote(q.path).lstrip("/")
    if q.query:  # bucket listing: the scroll lives in the prefix parameter
        path = urllib.parse.parse_qs(q.query).get("prefix", [""])[0]
    head = path.split("/", 1)[0]
    if head not in PAIRS or "/" not in path:
        raise GuardError(f"refusing URL outside the Tier-2 scroll allowlist: {url}")
    pair_for(head)
    return url


def guard_patch(spec: PairSpec, lo_zyx: np.ndarray, origin_hi: Sequence[int], side: int) -> dict[str, Any]:
    """Fail-closed ``purpose="train"`` check of one patch on both scans."""
    pair_for(spec.scroll)
    lo_zyx = np.asarray(lo_zyx, dtype=np.float64)
    if lo_zyx.size == 0 or not np.isfinite(lo_zyx).all():
        raise GuardError(f"{spec.scroll}: empty or non-finite 9 um sample points")
    z_lo = (float(lo_zyx[..., 0].min()), float(lo_zyx[..., 0].max()))
    check_z_range(spec.scroll, z_lo[0], z_lo[1], spec.lo_um, purpose="train")
    z_hi = (float(origin_hi[0]), float(origin_hi[0] + side - 1))
    check_z_range(spec.scroll, z_hi[0], z_hi[1], spec.hi_um, purpose="train")
    return {"z_lo": list(z_lo), "z_hi": list(z_hi)}


# --------------------------------------------------------------------------------------------------
# HTTP / S3
# --------------------------------------------------------------------------------------------------


def http_get(url: str, *, timeout: float = 60.0, retries: int = 4, missing_ok: bool = False) -> bytes | None:
    assert_allowed_url(url)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HTTP_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and missing_ok:
                return None
            if exc.code in (400, 401, 403, 404):
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
        time.sleep(0.5 * 2**attempt)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")


def cached_get(url: str, cache_dir: Path | None, **kw: Any) -> bytes | None:
    assert_allowed_url(url)
    if cache_dir is None:
        return http_get(url, **kw)
    dest = Path(cache_dir) / url[len(BUCKET) + 1 :]
    if dest.exists():
        return dest.read_bytes()
    data = http_get(url, **kw)
    if data is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + f".{os.getpid()}.{time.monotonic_ns()}.part")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    return data


def list_prefix(prefix: str, delimiter: str = "/") -> tuple[list[str], list[str]]:
    """Anonymous ListObjectsV2: ``(common prefixes, keys)`` under ``prefix`` (paginated)."""
    dirs: list[str] = []
    keys: list[str] = []
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix, "delimiter": delimiter}
        if token:
            q["continuation-token"] = token
        body = http_get(f"{BUCKET}/?{urllib.parse.urlencode(q)}")
        root = ET.fromstring(body)
        ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
        dirs += [e.findtext(f"{ns}Prefix") for e in root.findall(f"{ns}CommonPrefixes")]
        keys += [e.findtext(f"{ns}Key") for e in root.findall(f"{ns}Contents")]
        if root.findtext(f"{ns}IsTruncated") != "true":
            return dirs, keys
        token = root.findtext(f"{ns}NextContinuationToken")


def discover_segments(spec: PairSpec, workers: int = 16) -> dict[str, Any]:
    """Segments that have both meshes of the verified pair: ``{"paired": [(segment, mesh_id)], ...}``."""
    seg_dirs, _ = list_prefix(f"{spec.scroll}/segments/")

    def probe(seg_prefix: str) -> tuple[str, str] | None:
        meshes, _ = list_prefix(f"{seg_prefix}mesh/")
        names = {m.rstrip("/").rsplit("/", 1)[-1] for m in meshes}
        for name in sorted(names):
            if name.endswith("-on-" + spec.lo_mesh_suffix):
                mesh_id = name[: -len("-on-" + spec.lo_mesh_suffix)]
                if f"{mesh_id}-on-{spec.hi_mesh_suffix}" in names:
                    return seg_prefix.rstrip("/").rsplit("/", 1)[-1], mesh_id
        return None

    with cf.ThreadPoolExecutor(workers) as ex:
        found = list(ex.map(probe, seg_dirs))
    return {"segments_total": len(seg_dirs), "paired": sorted(f for f in found if f)}


# --------------------------------------------------------------------------------------------------
# Registration warp (reimplements villa volreg `Correction`: affine + regularised 3D thin-plate spline)
# --------------------------------------------------------------------------------------------------


def _spline_apply(rec: dict[str, Any], pts_xyz: np.ndarray, batch: int = 8192) -> np.ndarray:
    """``-|x - c_i| @ W + [1 x] @ A`` on coordinates normalised by ``centre``/``scale`` (kernel U(r) = -r)."""
    centre = np.asarray(rec["centre"], dtype=np.float64)
    scale = float(rec["scale"])
    ctrl = (np.asarray(rec["control_points"], dtype=np.float64) - centre) / scale
    weights = np.asarray(rec["weights"], dtype=np.float64)
    affine = np.asarray(rec["affine"], dtype=np.float64)
    out = np.empty((len(pts_xyz), 3), dtype=np.float64)
    for a in range(0, len(pts_xyz), batch):
        q = (pts_xyz[a : a + batch] - centre) / scale
        dist = np.sqrt(((q[:, None, :] - ctrl[None, :, :]) ** 2).sum(-1))
        out[a : a + batch] = -dist @ weights + affine[0] + q @ affine[1:]
    return out


class Warp:
    """A published ``fit/transform.json``: maps the *moving* scan's xyz voxels to the *fixed* scan's."""

    def __init__(self, transform: dict[str, Any]) -> None:
        m = np.asarray(transform["transformation_matrix"], dtype=np.float64)
        if m.shape != (3, 4):
            raise ValueError(f"transformation_matrix shape {m.shape}, expected (3, 4)")
        self.matrix = m
        self.inverse_matrix = np.linalg.inv(np.vstack([m, [0, 0, 0, 1]]))[:3]
        self.deformation = transform.get("deformation")
        if self.deformation is not None:
            if self.deformation.get("model") != "thin-plate-spline" or self.deformation.get("kernel") != "-r":
                raise ValueError(f"unsupported deformation {self.deformation.get('model')}/{self.deformation.get('kernel')}")
            if "inverse" not in self.deformation:
                raise ValueError("deformation carries no fitted inverse; refusing to use the unbent affine inverse")
        self.det = float(np.linalg.det(m[:, :3]))

    def moving_to_fixed(self, xyz: np.ndarray, *, affine_only: bool = False) -> np.ndarray:
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        out = xyz @ self.matrix[:, :3].T + self.matrix[:, 3]
        if self.deformation is not None and not affine_only:
            out = out + _spline_apply(self.deformation, xyz)
        return out

    def fixed_to_moving(self, xyz: np.ndarray, *, affine_only: bool = False) -> np.ndarray:
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        out = xyz @ self.inverse_matrix[:, :3].T + self.inverse_matrix[:, 3]
        if self.deformation is not None and not affine_only:
            out = out + _spline_apply(self.deformation["inverse"], xyz)
        return out


@dataclass
class ScanMap:
    """Direction-aware wrapper: lo (Lift9) scan <-> hi (teacher) scan, in xyz voxels."""

    warp: Warp
    moving: str

    def lo_to_hi(self, xyz: np.ndarray, **kw: Any) -> np.ndarray:
        return self.warp.moving_to_fixed(xyz, **kw) if self.moving == "lo" else self.warp.fixed_to_moving(xyz, **kw)

    def hi_to_lo(self, xyz: np.ndarray, **kw: Any) -> np.ndarray:
        return self.warp.moving_to_fixed(xyz, **kw) if self.moving == "hi" else self.warp.fixed_to_moving(xyz, **kw)


def holdout_units(holdout: dict[str, Any]) -> list[tuple[str, list[float], list[float]]]:
    """``(id, coarse centre zyx, measured fine zyx)`` of every hold-out patch/octant a human marked "lines-up"."""
    units = []
    for patch in holdout["patches"]:
        if (patch.get("answer") or {}).get("answer") == LINES_UP:
            units.append((patch["id"], patch["centre_zyx"], patch["fine_zyx"]))
        for octant in patch.get("octants") or []:
            if (octant.get("answer") or {}).get("answer") == LINES_UP:
                units.append((f"{patch['id']}.{octant['index']}", octant["centre_zyx"], octant["fine_zyx"]))
    return units


def score_holdout(scan_map: ScanMap, holdout: dict[str, Any], hi_um: float, *, affine_only: bool = False) -> dict[str, Any]:
    """Held-out registration residual: |warp(coarse centre) - independently measured fine point|, 3D, in um.

    Same definition as villa ``volreg.scoring.score``; the units were not used to fit the transform.
    """
    units = holdout_units(holdout)
    if not units:
        return {"lines_up": 0}
    centres = np.array([u[1] for u in units], dtype=np.float64)[:, ::-1]
    fine = np.array([u[2] for u in units], dtype=np.float64)[:, ::-1]
    d = np.linalg.norm(scan_map.lo_to_hi(centres, affine_only=affine_only) - fine, axis=1)
    order = np.argsort(-d)
    return {
        "lines_up": len(units),
        "median_fine_voxels": float(np.median(d)),
        "p90_fine_voxels": float(np.percentile(d, 90)),
        "worst_fine_voxels": float(d.max()),
        "median_um": float(np.median(d) * hi_um),
        "p90_um": float(np.percentile(d, 90) * hi_um),
        "worst_um": float(d.max() * hi_um),
        "worst_units": [[units[i][0], round(float(d[i] * hi_um), 3)] for i in order[:3]],
    }


def load_registration(spec: PairSpec, cache_dir: Path | None) -> dict[str, Any]:
    def get(name: str) -> dict[str, Any]:
        return json.loads(cached_get(f"{spec.transform_url}/{name}", cache_dir))

    transform, fit, holdout, review, pair = (
        get(n) for n in ("fit/transform.json", "fit/fit.json", "holdout.json", "final-review.json", "pair.json")
    )
    return {"transform": transform, "fit": fit, "holdout": holdout, "review": review, "pair": pair}


def check_registration(spec: PairSpec, reg: dict[str, Any], max_residual_um: float) -> tuple[ScanMap, dict[str, Any]]:
    """Validate the published record against the pair spec and gate its hold-out residual (fail-closed)."""
    transform, fit, pair, review = reg["transform"], reg["fit"], reg["pair"], reg["review"]
    fixed_vol = spec.lo_volume if spec.moving == "hi" else spec.hi_volume
    moving_vol = spec.hi_volume if spec.moving == "hi" else spec.lo_volume
    if str(transform.get("fixed_volume", "")).rstrip("/") != fixed_vol:
        raise GuardError(f"{spec.scroll}: transform fixed_volume {transform.get('fixed_volume')!r} != {fixed_vol!r}")
    if fixed_vol not in pair["fixed"]["url"] or moving_vol not in pair["moving"]["url"]:
        raise GuardError(f"{spec.scroll}: pair.json volumes do not match the pair spec")
    if abs(float(fit["fine_um"]) - spec.hi_um) > 1e-6 or abs(float(fit["coarse_um"]) - spec.lo_um) > 1e-6:
        raise GuardError(f"{spec.scroll}: fit voxel sizes {fit['fine_um']}/{fit['coarse_um']} != {spec.hi_um}/{spec.lo_um}")
    decision = review.get("decision") or {}
    if review.get("status") != "decided" or decision.get("publish") != "bend":
        raise GuardError(f"{spec.scroll}: registration is not a human-decided 'bend' publication: {review.get('status')}/{decision}")
    geometry = (transform.get("fit") or {}).get("geometry") or {}
    warp = Warp(transform)
    if geometry.get("reflected") or warp.det == 0:
        raise GuardError(f"{spec.scroll}: reflected or singular registration")
    scan_map = ScanMap(warp, spec.moving)
    bend = score_holdout(scan_map, reg["holdout"], spec.hi_um)
    affine = score_holdout(scan_map, reg["holdout"], spec.hi_um, affine_only=True)
    published = fit["scores"]["bend"]
    for key in ("median_fine_voxels", "p90_fine_voxels", "worst_fine_voxels"):
        if abs(bend[key] - float(published[key])) > 5e-3:
            raise GuardError(f"{spec.scroll}: recomputed hold-out {key}={bend[key]:.4f} != published {published[key]:.4f}")
    answers: dict[str, int] = {}
    for patch in reg["holdout"]["patches"]:
        a = (patch.get("answer") or {}).get("answer") or "unanswered"
        answers[a] = answers.get(a, 0) + 1
    report = {
        "transform": spec.transform,
        "moving": spec.moving,
        "model": (transform.get("fit") or {}).get("model"),
        "scale": geometry.get("scale"),
        "nominal_scale": (spec.hi_um / spec.lo_um) if spec.moving == "hi" else (spec.lo_um / spec.hi_um),
        "det_sign": int(np.sign(warp.det)),
        "reflected": bool(geometry.get("reflected")),
        "landmarks": len(transform.get("moving_landmarks") or []),
        "round_trip_max_vox": transform["deformation"]["inverse"].get("round_trip_max") if warp.deformation else 0.0,
        "review": {"status": review.get("status"), "publish": decision.get("publish"), "at": decision.get("at")},
        "bar_passes": bool(published.get("bar", {}).get("passes")),
        "holdout_patches": len(reg["holdout"]["patches"]),
        "holdout_answers": answers,
        "holdout_bend": bend,
        "holdout_affine_only": affine,
        "matches_published_scores": True,
        "max_residual_um_gate": max_residual_um,
        "voxels9_at_worst": bend["worst_um"] / spec.lo_um,
    }
    if bend["lines_up"] < 20:
        raise GuardError(f"{spec.scroll}: only {bend['lines_up']} lines-up hold-out units")
    if bend["worst_um"] >= max_residual_um:
        raise GuardError(f"{spec.scroll}: worst hold-out residual {bend['worst_um']:.2f} um >= gate {max_residual_um} um")
    return scan_map, report


# --------------------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------------------


def read_tifxyz(dir_url: str, cache_dir: Path | None) -> np.ndarray:
    """A tifxyz mesh as (H, W, 3) float64 xyz voxels, NaN where undefined (-1 sentinel or non-finite)."""
    import io

    import tifffile

    planes = [tifffile.imread(io.BytesIO(cached_get(f"{dir_url}/{c}.tif", cache_dir))) for c in "xyz"]
    xyz = np.stack(planes, axis=-1).astype(np.float64)
    bad = ~np.isfinite(xyz).all(-1) | (xyz == -1.0).all(-1) | (xyz[..., 2] <= 0)
    xyz[bad] = np.nan
    return xyz


def grid_normals(xyz_hw3: np.ndarray) -> np.ndarray:
    """Unit normals with the upstream ``stos.surface_benchmark.normals`` convention (NaN next to holes)."""
    n = np.cross(np.gradient(xyz_hw3, axis=1), np.gradient(xyz_hw3, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


@dataclass
class SegmentPair:
    scroll: str
    segment: str
    x_lo: np.ndarray  # (H, W, 3) xyz, lo voxels
    x_hi: np.ndarray
    n_lo: np.ndarray = field(init=False)
    n_hi: np.ndarray = field(init=False)
    step_um: float = field(init=False)

    def __post_init__(self) -> None:
        self.n_lo = grid_normals(self.x_lo)
        self.n_hi = grid_normals(self.x_hi)

    def finish(self, lo_um: float) -> "SegmentPair":
        with np.errstate(invalid="ignore"):
            d = np.concatenate(
                [np.linalg.norm(np.diff(self.x_lo, axis=a), axis=-1).ravel() for a in (0, 1)]
            )
        d = d[np.isfinite(d)]
        if len(d) == 0:
            raise GuardError(f"{self.scroll}/{self.segment}: mesh has no valid grid edges")
        self.step_um = float(np.median(d) * lo_um)
        return self

    @property
    def usable(self) -> np.ndarray:
        return np.isfinite(self.x_lo).all(-1) & np.isfinite(self.x_hi).all(-1) & np.isfinite(self.n_lo).all(-1) & np.isfinite(self.n_hi).all(-1)


def load_segment_pair(spec: PairSpec, segment: str, mesh_id: str, cache_dir: Path | None) -> SegmentPair:
    base = f"{BUCKET}/{spec.scroll}/segments/{segment}/mesh/{mesh_id}-on-"
    return SegmentPair(
        spec.scroll, segment, read_tifxyz(base + spec.lo_mesh_suffix, cache_dir), read_tifxyz(base + spec.hi_mesh_suffix, cache_dir)
    ).finish(spec.lo_um)


def check_segment_pair(
    spec: PairSpec,
    seg: SegmentPair,
    scan_map: ScanMap,
    *,
    max_mesh_warp_um: float = 0.5,
    min_normal_cos: float = 0.99,
    max_points: int = 20000,
    seed: int = 0,
) -> dict[str, Any]:
    """Grid-index pairing + normal-sign parity of one segment (fail-closed).

    1. Same grid shape and identical valid mask on both scans.
    2. ``W(X_hi[i, j]) == X_lo[i, j]``: the lo mesh is the published warp of the hi mesh.
    3. ``n_lo`` agrees in sign and direction with ``n_hi`` pushed through the warp's Jacobian.
    4. Reports how far the audit's ``X_hi + t (v_lo / v_hi) n_hi`` is from the exact warped ray at |t| = 6.
    """
    name = f"{spec.scroll}/{seg.segment}"
    if seg.x_lo.shape != seg.x_hi.shape:
        raise GuardError(f"{name}: grid shapes differ {seg.x_lo.shape} vs {seg.x_hi.shape}; not a shared UV grid")
    v_lo, v_hi = np.isfinite(seg.x_lo).all(-1), np.isfinite(seg.x_hi).all(-1)
    if not np.array_equal(v_lo, v_hi):
        raise GuardError(f"{name}: valid masks differ ({int(v_lo.sum())} vs {int(v_hi.sum())} vertices)")
    idx = np.argwhere(seg.usable)
    if len(idx) < 16:
        raise GuardError(f"{name}: only {len(idx)} usable vertices")
    rng = np.random.default_rng(seed)
    if len(idx) > max_points:
        idx = idx[np.sort(rng.choice(len(idx), max_points, replace=False))]
    x_lo, x_hi = seg.x_lo[idx[:, 0], idx[:, 1]], seg.x_hi[idx[:, 0], idx[:, 1]]
    n_lo, n_hi = seg.n_lo[idx[:, 0], idx[:, 1]], seg.n_hi[idx[:, 0], idx[:, 1]]

    warp_um = np.linalg.norm(scan_map.hi_to_lo(x_hi) - x_lo, axis=1) * spec.lo_um
    affine_um = np.linalg.norm(scan_map.hi_to_lo(x_hi, affine_only=True) - x_lo, axis=1) * spec.lo_um

    eps = 2.0  # hi voxels
    push = scan_map.hi_to_lo(x_hi + eps * n_hi) - scan_map.hi_to_lo(x_hi - eps * n_hi)
    push_len = np.linalg.norm(push, axis=1)
    cos = (push * n_lo).sum(1) / push_len
    normal_scale = push_len / (2 * eps)  # lo voxels per hi voxel along the normal
    nominal = spec.hi_um / spec.lo_um

    t = T_MAX_VOX9
    dev = []
    for sign in (-1.0, 1.0):
        exact = scan_map.lo_to_hi(x_lo + sign * t * n_lo)
        formula = x_hi + sign * t * (spec.lo_um / spec.hi_um) * n_hi
        dev.append(np.linalg.norm(exact - formula, axis=1) * spec.hi_um)
    dev_um = np.maximum(*dev)

    out = {
        "segment": seg.segment,
        "grid_shape": list(seg.x_lo.shape[:2]),
        "valid_vertices": int(v_lo.sum()),
        "masks_identical": True,
        "grid_step_um": seg.step_um,
        "vertices_checked": int(len(idx)),
        "mesh_warp_residual_um": {"median": float(np.median(warp_um)), "max": float(warp_um.max())},
        "mesh_affine_only_residual_um": {"median": float(np.median(affine_um)), "p90": float(np.percentile(affine_um, 90)), "max": float(affine_um.max())},
        "normal_cos": {"min": float(cos.min()), "median": float(np.median(cos)), "frac_positive": float((cos > 0).mean())},
        "normal_scale_lo_per_hi": {"median": float(np.median(normal_scale)), "nominal": nominal, "rel_dev": float(np.median(normal_scale) / nominal - 1.0)},
        "formula_vs_warp_at_t6_um": {"median": float(np.median(dev_um)), "p99": float(np.percentile(dev_um, 99)), "max": float(dev_um.max())},
    }
    if out["mesh_warp_residual_um"]["max"] > max_mesh_warp_um:
        raise GuardError(f"{name}: lo mesh is not the r2 warp of the hi mesh (max {warp_um.max():.2f} um > {max_mesh_warp_um} um)")
    if out["normal_cos"]["frac_positive"] < 1.0 or out["normal_cos"]["min"] < min_normal_cos:
        raise GuardError(f"{name}: normal parity failed (min cos {cos.min():.4f}, positive {out['normal_cos']['frac_positive']:.4f})")
    return out


# --------------------------------------------------------------------------------------------------
# Patch planning
# --------------------------------------------------------------------------------------------------


def bilinear(grid_hwc: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    """Bilinear sample at fractional (row, col); NaN outside the grid or next to an undefined vertex."""
    h, w = grid_hwc.shape[:2]
    y0 = np.clip(np.floor(fy).astype(np.int64), 0, h - 2)
    x0 = np.clip(np.floor(fx).astype(np.int64), 0, w - 2)
    wy, wx = (fy - y0)[..., None], (fx - x0)[..., None]
    out = (
        grid_hwc[y0, x0] * (1 - wy) * (1 - wx)
        + grid_hwc[y0 + 1, x0] * wy * (1 - wx)
        + grid_hwc[y0, x0 + 1] * (1 - wy) * wx
        + grid_hwc[y0 + 1, x0 + 1] * wy * wx
    )
    out[(fy < 0) | (fx < 0) | (fy > h - 1) | (fx > w - 1)] = np.nan
    return out


def subdivision(step_um: float, lo_um: float, pitch_vox9: float) -> int:
    """UV sub-lattice factor so neighbouring surface samples are about ``pitch_vox9`` lo voxels apart."""
    if pitch_vox9 <= 0:
        return 1
    return max(1, int(round(step_um / (pitch_vox9 * lo_um))))


@dataclass
class PatchPlan:
    scroll: str
    segment: str
    origin_hi_zyx: tuple[int, int, int]
    side: int
    uv: np.ndarray  # (N, 2) fractional grid (row, col)
    p_lo_zyx: np.ndarray  # (N, 3)
    n_lo_zyx: np.ndarray  # (N, 3)
    p_hi_zyx: np.ndarray  # (N, 3) surface point on the hi scan (t = 0)
    rays_lo_zyx: np.ndarray  # (N, T, 3)
    rays_hi_local_zyx: np.ndarray  # (N, T, 3) relative to origin_hi_zyx
    guard: dict[str, Any] = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return len(self.uv)


def plan_patch(
    spec: PairSpec,
    seg: SegmentPair,
    scan_map: ScanMap,
    ij: tuple[int, int],
    *,
    side: int,
    margin: float,
    offsets: np.ndarray,
    pitch_vox9: float,
    ray_mode: str = "warp",
) -> PatchPlan | None:
    """Chunk-aligned hi-res window holding vertex ``ij`` and every surface sample whose full ray fits its core."""
    if side % CHUNK != 0:
        raise ValueError(f"side {side} must be a multiple of the {CHUNK}-voxel chunk")
    centre_hi = seg.x_hi[ij[0], ij[1]][::-1]
    if not np.isfinite(centre_hi).all():
        return None
    origin = (np.floor(centre_hi / side) * side).astype(np.int64)
    s = subdivision(seg.step_um, spec.lo_um, pitch_vox9)
    reach = int(math.ceil(side * math.sqrt(3.0) * spec.hi_um / seg.step_um)) + 1
    h, w = seg.x_lo.shape[:2]
    rows = np.arange(max(0, ij[0] - reach) * s, min(h - 1, ij[0] + reach) * s + 1) / s
    cols = np.arange(max(0, ij[1] - reach) * s, min(w - 1, ij[1] + reach) * s + 1) / s
    fy, fx = (a.ravel() for a in np.meshgrid(rows, cols, indexing="ij"))

    p_hi = bilinear(seg.x_hi, fy, fx)
    local0 = p_hi[:, ::-1] - origin
    with np.errstate(invalid="ignore"):
        keep = np.isfinite(local0).all(1) & (local0 >= margin).all(1) & (local0 <= side - 1 - margin).all(1)
    fy, fx, p_hi = fy[keep], fx[keep], p_hi[keep]
    if len(fy) == 0:
        return None
    p_lo = bilinear(seg.x_lo, fy, fx)
    n_lo = bilinear(seg.n_lo, fy, fx)
    n_hi = bilinear(seg.n_hi, fy, fx)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_lo = n_lo / np.linalg.norm(n_lo, axis=1, keepdims=True)
        n_hi = n_hi / np.linalg.norm(n_hi, axis=1, keepdims=True)
    ok = np.isfinite(p_lo).all(1) & np.isfinite(n_lo).all(1) & np.isfinite(n_hi).all(1)
    fy, fx, p_hi, p_lo, n_lo, n_hi = (a[ok] for a in (fy, fx, p_hi, p_lo, n_lo, n_hi))
    if len(fy) == 0:
        return None

    rays_lo = p_lo[:, None, :] + offsets[None, :, None] * n_lo[:, None, :]
    if ray_mode == "warp":
        rays_hi = scan_map.lo_to_hi(rays_lo.reshape(-1, 3)).reshape(rays_lo.shape)
    elif ray_mode == "formula":
        rays_hi = p_hi[:, None, :] + (offsets * spec.lo_um / spec.hi_um)[None, :, None] * n_hi[:, None, :]
    else:
        raise ValueError(f"unknown ray mode {ray_mode!r}")
    local = rays_hi[..., ::-1] - origin
    core = ((local >= margin) & (local <= side - 1 - margin)).all(axis=(1, 2))
    if not core.any():
        return None
    plan = PatchPlan(
        scroll=spec.scroll,
        segment=seg.segment,
        origin_hi_zyx=tuple(int(v) for v in origin),
        side=side,
        uv=np.stack([fy, fx], axis=1)[core],
        p_lo_zyx=p_lo[core][:, ::-1].copy(),
        n_lo_zyx=n_lo[core][:, ::-1].copy(),
        p_hi_zyx=p_hi[core][:, ::-1].copy(),
        rays_lo_zyx=rays_lo[core][..., ::-1].copy(),
        rays_hi_local_zyx=local[core],
    )
    plan.guard = guard_patch(spec, plan.rays_lo_zyx, plan.origin_hi_zyx, side)
    return plan


def plan_scroll(
    spec: PairSpec,
    segments: Sequence[SegmentPair],
    scan_map: ScanMap,
    *,
    n_patches: int,
    side: int,
    margin: float,
    pitch_vox9: float,
    min_points: int,
    seed: int,
    ray_mode: str = "warp",
    max_points: int | None = None,
    hi_shape: Sequence[int] | None = None,
) -> tuple[list[PatchPlan], dict[str, int]]:
    """Seeded round-robin over segments; each accepted patch is a distinct chunk-aligned window."""
    rng = np.random.default_rng([seed, zlib.crc32(spec.scroll.encode())])
    offsets = ray_offsets()
    pools = [np.argwhere(seg.usable) for seg in segments]
    live = [k for k, p in enumerate(pools) if len(p)]
    if not live:
        raise GuardError(f"{spec.scroll}: no usable vertices in any segment")
    plans: list[PatchPlan] = []
    used: set[tuple[int, int, int]] = set()
    failed: set[tuple[int, tuple[int, int, int]]] = set()
    stats = {"attempts": 0, "duplicate_window": 0, "too_few_points": 0, "out_of_volume": 0}
    while len(plans) < n_patches and stats["attempts"] < 40 * n_patches:
        k = live[stats["attempts"] % len(live)]
        stats["attempts"] += 1
        i, j = pools[k][rng.integers(len(pools[k]))]
        seg = segments[k]
        centre_hi = seg.x_hi[int(i), int(j)][::-1]
        if not np.isfinite(centre_hi).all():
            stats["too_few_points"] += 1
            continue
        origin = tuple(int(v) for v in (np.floor(centre_hi / side) * side).astype(np.int64))
        if origin in used:
            stats["duplicate_window"] += 1
            continue
        if hi_shape is not None and any(o < 0 or o + side > n for o, n in zip(origin, hi_shape)):
            stats["out_of_volume"] += 1
            continue
        if (k, origin) in failed:
            stats["too_few_points"] += 1
            continue
        plan = plan_patch(
            spec, seg, scan_map, (int(i), int(j)), side=side, margin=margin, offsets=offsets, pitch_vox9=pitch_vox9, ray_mode=ray_mode
        )
        if plan is None or plan.n_points < min_points:
            failed.add((k, origin))
            stats["too_few_points"] += 1
            continue
        if max_points is not None and plan.n_points > max_points:
            sel = np.sort(rng.choice(plan.n_points, max_points, replace=False))
            for name in ("uv", "p_lo_zyx", "n_lo_zyx", "p_hi_zyx", "rays_lo_zyx", "rays_hi_local_zyx"):
                setattr(plan, name, getattr(plan, name)[sel])
        used.add(plan.origin_hi_zyx)
        plans.append(plan)
        if len(plans) % 1000 == 0:
            log(f"{spec.scroll}: planned {len(plans)}/{n_patches} patches (attempts={stats['attempts']}, dup={stats['duplicate_window']})")
    return plans, stats


# --------------------------------------------------------------------------------------------------
# Volumes (zarr v2, uncompressed uint8 chunks fetched as plain objects)
# --------------------------------------------------------------------------------------------------


class RawChunkVolume:
    """One pyramid level of an Open Data zarr v2 volume whose chunks are raw (``compressor: null``) uint8 blocks."""

    def __init__(
        self, url: str, cache_dir: Path | None = None, *, fetch: Callable[[str], bytes | None] | None = None, workers: int = 8, level: int = 0
    ) -> None:
        self.url = url.rstrip("/")
        self.level = int(level)
        self.cache_dir = cache_dir
        self.workers = workers
        self._fetch = fetch or (lambda u: cached_get(u, self.cache_dir, missing_ok=True))
        meta = json.loads(self._fetch(f"{self.url}/{self.level}/.zarray"))
        if (
            meta.get("zarr_format") != 2
            or meta.get("compressor") is not None
            or meta.get("filters") is not None
            or meta.get("dtype") != "|u1"
            or meta.get("order") != "C"
            or meta.get("dimension_separator") != "/"
        ):
            raise ValueError(f"{self.url}: not a raw uint8 zarr v2 array ({meta}); open it with vc_reader instead")
        self.shape = tuple(int(v) for v in meta["shape"])
        self.chunks = tuple(int(v) for v in meta["chunks"])
        self.fill = int(meta.get("fill_value") or 0)
        self.dtype = np.dtype(np.uint8)
        self.bytes_fetched = 0
        self.chunks_fetched = 0

    def _chunk(self, c: tuple[int, int, int]) -> np.ndarray:
        data = self._fetch(f"{self.url}/{self.level}/{c[0]}/{c[1]}/{c[2]}")
        n = int(np.prod(self.chunks))
        if data is None:
            return np.full(self.chunks, self.fill, dtype=np.uint8)
        if len(data) != n:
            raise ValueError(f"{self.url} chunk {c}: {len(data)} bytes, expected {n}")
        self.bytes_fetched += n
        self.chunks_fetched += 1
        return np.frombuffer(data, dtype=np.uint8).reshape(self.chunks)

    def read(self, origin: Sequence[int], shape: Sequence[int]) -> np.ndarray:
        """``shape`` voxels from ``origin`` (zyx); outside the volume reads as the fill value."""
        origin = [int(v) for v in origin]
        out = np.full(tuple(int(v) for v in shape), self.fill, dtype=np.uint8)
        lo = [max(0, o) for o in origin]
        hi = [min(n, o + s) for n, o, s in zip(self.shape, origin, shape)]
        if any(b <= a for a, b in zip(lo, hi)):
            return out
        ranges = [range(a // c, (b - 1) // c + 1) for a, b, c in zip(lo, hi, self.chunks)]
        coords = [(z, y, x) for z in ranges[0] for y in ranges[1] for x in ranges[2]]
        if len(coords) > 1 and self.workers > 1:
            with cf.ThreadPoolExecutor(min(self.workers, len(coords))) as ex:
                blocks = list(ex.map(self._chunk, coords))
        else:
            blocks = [self._chunk(c) for c in coords]
        for c, block in zip(coords, blocks):
            c0 = [ci * cs for ci, cs in zip(c, self.chunks)]
            a = [max(l, c0i) for l, c0i in zip(lo, c0)]
            b = [min(h, c0i + cs) for h, c0i, cs in zip(hi, c0, self.chunks)]
            src = tuple(slice(ai - c0i, bi - c0i) for ai, bi, c0i in zip(a, b, c0))
            dst = tuple(slice(ai - oi, bi - oi) for ai, bi, oi in zip(a, b, origin))
            out[dst] = block[src]
        return out


class CoarseOccupancy:
    """Is there any CT at a level-0 point? Read from pyramid level 3 (8^3 block means, a few MB per scroll).

    Parts of some meshes lie where the Lift9 scan is masked out (all-zero CT). A student would be fed an
    empty crop there, so those rays are dropped. A level-3 voxel is zero only when its whole 8^3 level-0
    block is (rounded) zero, which is what a scan mask looks like.
    """

    LEVEL = 3

    def __init__(self, url: str, cache_dir: Path | None = None, *, fetch: Callable[[str], bytes | None] | None = None) -> None:
        self.volume = RawChunkVolume(url, cache_dir, fetch=fetch, level=self.LEVEL, workers=1)
        self.factor = 2**self.LEVEL
        self._chunks: dict[tuple[int, int, int], np.ndarray] = {}

    def occupied(self, zyx_l0: np.ndarray) -> np.ndarray:
        pts = np.asarray(zyx_l0, dtype=np.float64)
        idx = np.floor((pts.reshape(-1, 3) + 0.5) / self.factor).astype(np.int64)
        inside = ((idx >= 0) & (idx < np.asarray(self.volume.shape))).all(1)
        out = np.zeros(len(idx), dtype=bool)
        csize = np.asarray(self.volume.chunks)
        cidx = idx // csize
        for c in np.unique(cidx[inside], axis=0):
            key = tuple(int(v) for v in c)
            if key not in self._chunks:
                self._chunks[key] = self.volume._chunk(key)
            sel = inside & (cidx == c).all(1)
            loc = idx[sel] - c * csize
            out[sel] = self._chunks[key][loc[:, 0], loc[:, 1], loc[:, 2]] != 0
        return out.reshape(pts.shape[:-1])


# --------------------------------------------------------------------------------------------------
# Teacher
# --------------------------------------------------------------------------------------------------


def tile_valid_np(raw_dhw: np.ndarray, tile: int = 8) -> np.ndarray:
    """Upstream ``tile_validity``: an in-plane 8x8 tile is valid when any of its voxels is non-zero."""
    d, h, w = raw_dhw.shape
    holds = raw_dhw.reshape(d, h // tile, tile, w // tile, tile).max(axis=(2, 4)) != 0
    return np.repeat(np.repeat(holds, tile, axis=1), tile, axis=2)


class StosTeacher:
    """Pretrained stos (EMA ``teacher`` weights) at its native scale: one window in, logits at points out."""

    def __init__(self, checkpoint: str | Path, device: str = "cuda", *, amp: bool = False, model: Any = None) -> None:
        import torch

        if str(device).startswith("mps"):
            raise ValueError("MPS is not supported for the Tier-2 teacher; use cuda or cpu")
        self.torch = torch
        self.device = torch.device(device)
        self.amp = bool(amp) and self.device.type == "cuda"
        if model is None:
            from vesuvius.ink_detection.stos.model import load_checkpoint

            model, meta = load_checkpoint(checkpoint, weights="teacher", device=self.device)
            self.update = int(meta.get("update", 0))
        else:
            self.update = 0
        self.model = model.eval()
        self.stride = int(model.config.field_stride)
        self.view_side = int(model.config.view_side)

    def predict(self, raw_bdhw: np.ndarray, local_zyx: Sequence[np.ndarray]) -> list[np.ndarray]:
        """``raw_bdhw`` uint8 windows; ``local_zyx[k]`` (Q, 3) window-local voxel coordinates -> (Q,) logits."""
        from vesuvius.ink_detection.stos.model import ink_logits, sample_field

        torch = self.torch
        raw = torch.from_numpy(np.ascontiguousarray(raw_bdhw))
        valid = torch.from_numpy(np.stack([tile_valid_np(r) for r in raw_bdhw]))
        ct = torch.where(valid, raw.float() / 255.0, torch.zeros(()))
        out = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            fields = self.model(ct.to(self.device), valid.to(self.device))
            for k, pts in enumerate(local_zyx):
                q = torch.as_tensor(np.asarray(pts, dtype=np.float32), device=self.device)
                feats = sample_field(fields[k].float(), q, self.stride)
                out.append(ink_logits(self.model.ink, feats).float().cpu().numpy())
        return out


# --------------------------------------------------------------------------------------------------
# Direct CT check of depth alignment (dry run): normal intensity profiles on both scans
# --------------------------------------------------------------------------------------------------


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


def profile_shift(hi_prof: np.ndarray, lo_prof: np.ndarray, pad: int, dt: float) -> dict[str, float]:
    """Shift of the lo profile (longer by ``pad`` samples on both sides) that best matches the hi profile.

    Returns the shift in lo voxels, its correlation, the zero-shift correlation, and the best correlation
    when the hi profile is flipped (what a wrong normal sign would look like).
    """
    n = len(hi_prof)
    cc = np.array([_ncc(hi_prof, lo_prof[k : k + n]) for k in range(2 * pad + 1)])
    cc_flip = np.array([_ncc(hi_prof[::-1], lo_prof[k : k + n]) for k in range(2 * pad + 1)])
    if not np.isfinite(cc).any():  # a flat profile (masked or empty CT) carries no depth information
        nan = float("nan")
        return {"shift_vox9": nan, "ncc_best": nan, "ncc_zero": nan, "ncc_flipped_best": nan, "at_search_edge": True}
    k = int(np.nanargmax(cc))
    frac = 0.0
    if 0 < k < 2 * pad:
        den = cc[k - 1] - 2 * cc[k] + cc[k + 1]
        if den < 0:
            frac = float(np.clip(0.5 * (cc[k - 1] - cc[k + 1]) / den, -0.5, 0.5))
    return {
        "shift_vox9": (k - pad + frac) * dt,
        "ncc_best": float(cc[k]),
        "ncc_zero": float(cc[pad]),
        "ncc_flipped_best": float(np.nanmax(cc_flip)) if np.isfinite(cc_flip).any() else float("nan"),
        "at_search_edge": bool(k in (0, 2 * pad)),
    }


def verify_patch_ct(
    spec: PairSpec,
    plan: PatchPlan,
    seg_scan_map: ScanMap,
    vol_hi: Any,
    vol_lo: Any,
    *,
    dt: float = 0.25,
    search_vox9: float = 3.0,
) -> dict[str, Any]:
    """Compare patch-mean CT profiles along the paired rays: the best-matching shift is the registration's
    depth error at this patch (lo voxels), independent of the published hold-out numbers."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    pad = int(round(search_vox9 / dt))
    t_hi = np.arange(-T_MAX_VOX9, T_MAX_VOX9 + 1e-9, dt)
    t_lo = np.arange(-T_MAX_VOX9 - pad * dt, T_MAX_VOX9 + pad * dt + 1e-9, dt)
    p_lo, n_lo = plan.p_lo_zyx[:, ::-1], plan.n_lo_zyx[:, ::-1]
    rays_hi = seg_scan_map.lo_to_hi((p_lo[:, None, :] + t_hi[None, :, None] * n_lo[:, None, :]).reshape(-1, 3))
    local_hi = rays_hi[:, ::-1] - np.asarray(plan.origin_hi_zyx)
    raw_hi = vol_hi.read(plan.origin_hi_zyx, (plan.side,) * 3).astype(np.float32)
    # bring the hi scan to roughly the lo scan's resolution before comparing profiles
    raw_hi = gaussian_filter(raw_hi, sigma=0.5 * spec.lo_um / spec.hi_um, mode="nearest")
    hi = map_coordinates(raw_hi, local_hi.T, order=1, mode="nearest").reshape(len(p_lo), len(t_hi))

    rays_lo = (p_lo[:, None, :] + t_lo[None, :, None] * n_lo[:, None, :])[..., ::-1].reshape(-1, 3)
    o_lo = np.floor(rays_lo.min(0)).astype(np.int64) - 1
    shp = (np.ceil(rays_lo.max(0)).astype(np.int64) + 2) - o_lo
    check_z_range(spec.scroll, float(o_lo[0]), float(o_lo[0] + shp[0] - 1), spec.lo_um, purpose="train")
    raw_lo = vol_lo.read(o_lo, shp).astype(np.float32)
    lo = map_coordinates(raw_lo, (rays_lo - o_lo).T, order=1, mode="nearest").reshape(len(p_lo), len(t_lo))

    hi_prof, lo_prof = hi.mean(0), lo.mean(0)
    res = profile_shift(hi_prof, lo_prof, pad, dt)
    res.update(
        {
            "segment": plan.segment,
            "origin_hi_zyx": list(plan.origin_hi_zyx),
            "points": plan.n_points,
            "shift_um": res["shift_vox9"] * spec.lo_um,
            "hi_profile_contrast": float(hi_prof.std()),
            "lo_profile_contrast": float(lo_prof.std()),
            "hi_nonzero_frac": float((raw_hi > 0).mean()),
        }
    )
    return res


# --------------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write_json(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def targets_schema(metadata: dict[str, str] | None = None):
    import pyarrow as pa

    def vec(n: int):
        return pa.list_(pa.field("element", pa.float32()), n)

    return pa.schema(
        [
            ("scroll", pa.string()),
            ("segment", pa.string()),
            ("patch_id", pa.int32()),
            ("u", pa.float32()),
            ("v", pa.float32()),
            ("p9_zyx", vec(3)),
            ("n9_zyx", vec(3)),
            ("p24_zyx", vec(3)),
            ("z_teacher_17", vec(N_OFFSETS)),
            ("n_ct_valid", pa.uint8()),
            ("voxel9_um", pa.float32()),
            ("voxel_hi_um", pa.float32()),
        ],
        metadata={k: v.encode() for k, v in (metadata or {}).items()},
    )


def rows_table(spec: PairSpec, rows: list[dict[str, np.ndarray]]):
    """One Arrow table for a scroll from per-patch row blocks."""
    import pyarrow as pa

    def cat(key: str, dtype) -> np.ndarray:
        return np.concatenate([r[key] for r in rows]).astype(dtype)

    def fsl(key: str, n: int):
        flat = pa.array(np.ascontiguousarray(cat(key, np.float32)).reshape(-1), type=pa.float32())
        return pa.FixedSizeListArray.from_arrays(flat, type=pa.list_(pa.field("element", pa.float32()), n))

    n = sum(len(r["u"]) for r in rows)
    segs = [s for r in rows for s in [r["segment"]] * len(r["u"])]
    return pa.Table.from_arrays(
        [
            pa.array([spec.scroll] * n, pa.string()),
            pa.array(segs, pa.string()),
            pa.array(cat("patch_id", np.int32), pa.int32()),
            pa.array(cat("u", np.float32), pa.float32()),
            pa.array(cat("v", np.float32), pa.float32()),
            fsl("p9_zyx", 3),
            fsl("n9_zyx", 3),
            fsl("p24_zyx", 3),
            fsl("z_teacher_17", N_OFFSETS),
            pa.array(cat("n_ct_valid", np.uint8), pa.uint8()),
            pa.array(np.full(n, spec.lo_um, np.float32), pa.float32()),
            pa.array(np.full(n, spec.hi_um, np.float32), pa.float32()),
        ],
        schema=targets_schema(),
    )


def write_targets(path: Path, tables: Sequence[Any], metadata: dict[str, str]) -> dict[str, Any]:
    import pyarrow.parquet as pq

    schema = targets_schema(metadata)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=9) as w:
        for t in tables:
            w.write_table(t.cast(schema), row_group_size=max(1, t.num_rows))
    os.replace(tmp, path)
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha256_file(path)}


def verify_targets(path: Path) -> dict[str, Any]:
    """Re-read the output and re-assert the split and provenance invariants."""
    import pyarrow.parquet as pq

    md = pq.read_schema(path).metadata or {}
    verify_guard_sha(md.get(b"guard_sha", b"").decode() or None)
    t = pq.read_table(path, columns=["scroll", "p9_zyx", "z_teacher_17", "voxel9_um"])
    scrolls = sorted(set(t["scroll"].to_pylist()))
    for s in scrolls:
        spec = pair_for(s)  # raises for anything off the allowlist
        sel = t.filter(pa_equal(t["scroll"], s))
        z = np.asarray(sel["p9_zyx"].combine_chunks().flatten()).reshape(-1, 3)[:, 0]
        check_z_range(s, float(z.min()), float(z.max()), spec.lo_um, purpose="train")
    logits = np.asarray(t["z_teacher_17"].combine_chunks().flatten())
    if not np.isfinite(logits).all():
        raise GuardError(f"{path}: non-finite teacher logits")
    return {"scrolls": scrolls, "rows": t.num_rows}


def pa_equal(column: Any, value: str) -> Any:
    import pyarrow.compute as pc

    return pc.equal(column, value)


# --------------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------------


def prepare_scroll(
    scroll: str, args: argparse.Namespace, cache_dir: Path | None, n_segments: int
) -> tuple[PairSpec, ScanMap, dict[str, Any], list[SegmentPair]]:
    """Registration gate + discovery + per-segment pairing checks for one scroll."""
    spec = pair_for(scroll)
    scan_map, reg_report = check_registration(spec, load_registration(spec, cache_dir), args.max_residual_um)
    found = discover_segments(spec)
    paired = found["paired"]
    if not paired:
        raise GuardError(f"{spec.scroll}: no segment has both meshes of the verified pair")
    rng = np.random.default_rng([args.seed, zlib.crc32(spec.scroll.encode()), 1])
    order = rng.permutation(len(paired))[: max(1, n_segments)]
    chosen = [paired[i] for i in sorted(order)]
    with cf.ThreadPoolExecutor(8) as ex:
        segs = list(ex.map(lambda sm: load_segment_pair(spec, sm[0], sm[1], cache_dir), chosen))
    seg_reports, kept = [], []
    for seg in segs:
        try:
            seg_reports.append(check_segment_pair(spec, seg, scan_map, seed=args.seed))
            kept.append(seg)
        except GuardError as exc:
            seg_reports.append({"segment": seg.segment, "rejected": str(exc)})
            log(f"REJECT {exc}")
    if not kept:
        raise GuardError(f"{spec.scroll}: every sampled segment failed the pairing check")
    report = {
        "scroll": spec.scroll,
        "lo_volume": spec.lo_volume,
        "hi_volume": spec.hi_volume,
        "lo_um": spec.lo_um,
        "hi_um": spec.hi_um,
        "voxel_ratio": spec.lo_um / spec.hi_um,
        "segments_total": found["segments_total"],
        "segments_paired": len(paired),
        "segments_checked": len(segs),
        "segments_passed": len(kept),
        "registration": reg_report,
        "segments": seg_reports,
    }
    return spec, scan_map, report, kept


def build(
    args: argparse.Namespace,
    *,
    teacher: Any = None,
    volume_opener: Callable[[str], Any] | None = None,
    lo_mask_opener: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    opener = volume_opener or (lambda url: RawChunkVolume(url, cache_dir, workers=args.io_workers))
    lo_opener = lo_mask_opener or (lambda url: CoarseOccupancy(url, cache_dir))
    offsets = ray_offsets()

    prepared = []
    for scroll in args.scrolls:
        spec, scan_map, report, segs = prepare_scroll(scroll, args, cache_dir, args.segments_per_scroll)
        vol = opener(spec.hi_url)
        plans, plan_stats = plan_scroll(
            spec, segs, scan_map, n_patches=int(math.ceil(args.patches_per_scroll * OVERPLAN)), side=args.window,
            margin=args.edge_margin, pitch_vox9=args.surface_pitch_vox9, min_points=args.min_points, seed=args.seed,
            ray_mode=args.ray_mode, max_points=args.max_points_per_patch, hi_shape=getattr(vol, "shape", None),
        )
        if not plans:
            raise GuardError(f"{spec.scroll}: no patch met --min-points {args.min_points}")
        report["plan"] = {**plan_stats, "candidate_patches": len(plans), "target_patches": args.patches_per_scroll}
        log(f"{spec.scroll}: {len(plans)} candidate patches planned over {len(segs)} segments (target {args.patches_per_scroll})")
        prepared.append((spec, report, vol, plans, lo_opener(spec.lo_url)))

    if teacher is None:
        teacher = StosTeacher(args.checkpoint, args.device, amp=args.amp)
        if args.window != teacher.view_side:
            log(f"note: --window {args.window} != checkpoint view_side {teacher.view_side}")

    tables, scroll_reports = [], []
    t_io = t_model = 0.0
    patch_id = 0
    for spec, report, vol, plans, lo_mask in prepared:
        rows: list[dict[str, np.ndarray]] = []
        dropped = {"hi_ct_masked": 0, "lo_ct_masked": 0}
        nxt = 0
        while nxt < len(plans) and len(rows) < args.patches_per_scroll:
            # spare candidates replace windows that turn out to be masked/empty CT on the hi scan
            batch = plans[nxt : nxt + min(args.batch_size, args.patches_per_scroll - len(rows))]
            nxt += len(batch)
            t0 = time.time()
            with cf.ThreadPoolExecutor(max(1, min(args.io_workers, len(batch)))) as ex:
                raws = list(ex.map(lambda p: vol.read(p.origin_hi_zyx, (p.side,) * 3), batch))
            t_io += time.time() - t0
            t0 = time.time()
            logits = teacher.predict(np.stack(raws), [p.rays_hi_local_zyx.reshape(-1, 3) for p in batch])
            t_model += time.time() - t0
            for plan, raw, z in zip(batch, raws, logits):
                z = np.asarray(z, dtype=np.float32).reshape(plan.n_points, N_OFFSETS)
                if not np.isfinite(z).all():
                    raise RuntimeError(f"{spec.scroll} patch {plan.origin_hi_zyx}: non-finite teacher logits")
                valid = tile_valid_np(raw)
                idx = np.clip(np.rint(plan.rays_hi_local_zyx).astype(np.int64), 0, plan.side - 1)
                n_valid = valid[idx[..., 0], idx[..., 1], idx[..., 2]].sum(axis=1).astype(np.uint8)
                hi_ok = n_valid >= args.min_ct_valid
                lo_ok = lo_mask.occupied(plan.rays_lo_zyx).all(axis=1)  # the student must have CT on the whole ray too
                keep = hi_ok & lo_ok
                dropped["hi_ct_masked"] += int((~hi_ok).sum())
                dropped["lo_ct_masked"] += int((hi_ok & ~lo_ok).sum())
                guard_patch(spec, plan.rays_lo_zyx, plan.origin_hi_zyx, plan.side)
                if keep.any():
                    rows.append(
                        {
                            "segment": plan.segment,
                            "patch_id": np.full(int(keep.sum()), patch_id, np.int32),
                            "u": plan.uv[keep, 0],
                            "v": plan.uv[keep, 1],
                            "p9_zyx": plan.p_lo_zyx[keep],
                            "n9_zyx": plan.n_lo_zyx[keep],
                            "p24_zyx": plan.p_hi_zyx[keep],
                            "z_teacher_17": z[keep],
                            "n_ct_valid": n_valid[keep],
                        }
                    )
                patch_id += 1
            log(f"{spec.scroll}: {len(rows)}/{args.patches_per_scroll} patches")
        if not rows:
            raise GuardError(f"{spec.scroll}: no rows survived the CT validity filters ({dropped})")
        table = rows_table(spec, rows)
        z_all = np.concatenate([r["z_teacher_17"] for r in rows])
        report["output"] = {
            "rows": table.num_rows,
            "patches_with_rows": len(rows),
            "windows_read": nxt,
            "rays_dropped": dropped,
            "teacher_logit_mean": float(z_all.mean()),
            "teacher_prob_gt_half_frac": float((z_all > 0).mean()),
            "teacher_prob_centre_gt_half_frac": float((z_all[:, N_OFFSETS // 2] > 0).mean()),
            "hi_bytes_fetched": int(getattr(vol, "bytes_fetched", 0)),
        }
        tables.append(table)
        scroll_reports.append(report)

    md = {
        "schema": SCHEMA,
        "guard_sha": guard_sha(),
        "split": "train",
        "t_offsets_vox9": json.dumps([float(t) for t in offsets]),
        "coordinate_frame": "p9_zyx/n9_zyx: level-0 voxels of the Lift9 (lo) scan; p24_zyx: level-0 voxels of the teacher (hi) scan",
        "ray_mode": args.ray_mode,
        "teacher": Path(str(args.checkpoint)).name,
    }
    out_file = write_targets(out_dir / "targets_train.parquet", tables, md)
    verified = verify_targets(Path(out_file["path"]))
    ckpt = Path(str(args.checkpoint))
    manifest = {
        "schema": SCHEMA,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "builder": "scripts/build_tier2_distill_targets.py",
        "builder_sha256": sha256_file(Path(__file__)),
        "guard_sha": guard_sha(),
        "track": "A (public scrolls only)",
        "split": "train",
        "teacher": {
            "checkpoint": ckpt.name,
            "sha256": sha256_file(ckpt) if ckpt.is_file() else None,
            "weights": "teacher",
            "update": getattr(teacher, "update", None),
            "device": str(args.device),
            "window": args.window,
            "inference": "single chunk-aligned window per patch, points restricted to the window core",
        },
        "rays": {
            "t_offsets_vox9": [float(t) for t in offsets],
            "mode": args.ray_mode,
            "formula": "P_9 = p9 + t * n9 (lo voxels); P_2.4 = W_lo->hi(P_9); z_teacher_17[k] = teacher logit at P_2.4(t_k)",
            "edge_margin_hi_vox": args.edge_margin,
            "surface_pitch_vox9": args.surface_pitch_vox9,
        },
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "targets": out_file,
        "output_verification": verified,
        "scrolls": scroll_reports,
        "timing_s": {"total": round(time.time() - t_start, 1), "hi_io": round(t_io, 1), "teacher": round(t_model, 1)},
    }
    _atomic_write_json(out_dir / "manifest.json", manifest)
    manifest["_path"] = str(out_dir / "manifest.json")
    return manifest


# --------------------------------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------------------------------


def dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """CPU-only: registration gate, mesh pairing, normal parity, patch yield, optional CT depth check."""
    t_start = time.time()
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    scrolls = []
    for scroll in args.scrolls:
        spec, scan_map, report, segs = prepare_scroll(scroll, args, cache_dir, args.dry_run_segments)
        n_probe = max(args.verify_ct, 8)
        plans, plan_stats = plan_scroll(
            spec, segs, scan_map, n_patches=n_probe, side=args.window, margin=args.edge_margin,
            pitch_vox9=args.surface_pitch_vox9, min_points=args.min_points, seed=args.seed, ray_mode=args.ray_mode,
        )
        pts = [p.n_points for p in plans]
        lo_mask = CoarseOccupancy(spec.lo_url, cache_dir)
        lo_ok = [bool(lo_mask.occupied(p.rays_lo_zyx).all()) for p in plans]
        report["plan_probe"] = {
            "patches_fully_inside_lo_ct": int(sum(lo_ok)),
            **plan_stats,
            "patches": len(plans),
            "points_per_patch_median": float(np.median(pts)) if pts else 0.0,
            "points_per_patch_min": int(min(pts)) if pts else 0,
            "points_per_patch_max": int(max(pts)) if pts else 0,
            "acceptance": len(plans) / max(1, plan_stats["attempts"]),
        }
        per_patch_bytes = (args.window // CHUNK) ** 3 * CHUNK**3
        report["estimate"] = {
            "patches": args.patches_per_scroll,
            "hi_download_bytes": args.patches_per_scroll * per_patch_bytes,
            "rows": int(args.patches_per_scroll * (np.median(pts) if pts else 0)),
        }
        if args.verify_ct > 0 and plans:
            t0 = time.time()
            vol_hi = RawChunkVolume(spec.hi_url, cache_dir, workers=args.io_workers)
            vol_lo = RawChunkVolume(spec.lo_url, cache_dir, workers=args.io_workers)
            checks = [verify_patch_ct(spec, p, scan_map, vol_hi, vol_lo) for p in plans[: args.verify_ct]]
            good = [c for c in checks if c["ncc_best"] >= 0.8 and not c["at_search_edge"] and c["hi_nonzero_frac"] > 0.5]
            shifts = np.array([abs(c["shift_um"]) for c in good])
            report["ct_depth_check"] = {
                "patches": checks,
                "usable": len(good),
                "abs_shift_um_median": float(np.median(shifts)) if len(shifts) else None,
                "abs_shift_um_max": float(shifts.max()) if len(shifts) else None,
                "sign_ok": int(sum(c["ncc_best"] > c["ncc_flipped_best"] for c in good)),
                "hi_chunks": vol_hi.chunks_fetched,
                "lo_chunks": vol_lo.chunks_fetched,
                "seconds": round(time.time() - t0, 1),
                "seconds_per_hi_chunk_incl_lo": round((time.time() - t0) / max(1, vol_hi.chunks_fetched), 2),
            }
        scrolls.append(report)
    doc = {
        "schema": SCHEMA + "/dry_run",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "guard_sha": guard_sha(),
        "max_residual_um": args.max_residual_um,
        "window": args.window,
        "scrolls": scrolls,
        "total_hi_download_gb": sum(s["estimate"]["hi_download_bytes"] for s in scrolls) / 1e9,
        "timing_s": round(time.time() - t_start, 1),
    }
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(Path(args.report), doc)
    return doc


def print_dry_run_summary(doc: dict[str, Any]) -> None:
    """Ten lines."""
    lines = [f"Tier-2 cross-scan distill dry run | guard_sha {doc['guard_sha']} | gate < {doc['max_residual_um']} um | CPU only"]
    for s in doc["scrolls"]:
        r, b = s["registration"], s["registration"]["holdout_bend"]
        ok = [g for g in s["segments"] if "rejected" not in g]
        cos = min(g["normal_cos"]["min"] for g in ok)
        warp = max(g["mesh_warp_residual_um"]["max"] for g in ok)
        dev = max(g["formula_vs_warp_at_t6_um"]["max"] for g in ok)
        lines.append(
            f"{s['scroll']:<11} {s['hi_um']}->{s['lo_um']} um  holdout med/p90/worst {b['median_um']:.2f}/{b['p90_um']:.2f}/{b['worst_um']:.2f} um "
            f"({b['worst_um'] / s['lo_um']:.2f} vox9, n={b['lines_up']})  PASS"
        )
        ct = s.get("ct_depth_check")
        ct_txt = (
            f"CT depth |shift| med/max {ct['abs_shift_um_median']:.1f}/{ct['abs_shift_um_max']:.1f} um, sign {ct['sign_ok']}/{ct['usable']}"
            if ct and ct["usable"]
            else "CT depth check n/a"
        )
        lines.append(
            f"  paired {s['segments_paired']}/{s['segments_total']} segs, checked {s['segments_passed']}/{s['segments_checked']}: "
            f"mesh=warp max {warp:.3f} um, normal cos min {cos:.4f}, formula-vs-warp max {dev:.2f} um; {ct_txt}"
        )
    est = doc["scrolls"][0]["estimate"]
    rows = sum(s["estimate"]["rows"] for s in doc["scrolls"])
    lines.append(
        f"build estimate: {est['patches']} patches/scroll x {doc['window']}^3 -> {doc['total_hi_download_gb']:.2f} GB hi-res download, ~{rows:,} rows x 17 logits"
    )
    lines.append("normal sign: det > 0 and n_9 . J n_2.4 > 0 on every checked vertex; default ray mode pushes 9 um points through the warp")
    lines.append(f"dry run finished in {doc['timing_s']} s" + (f"; report {doc['_report']}" if doc.get("_report") else ""))
    print("\n".join(lines[:10]))


def print_build_summary(man: dict[str, Any]) -> None:
    print(f"Tier-2 distill targets | guard_sha {man['guard_sha']} | {man['targets']['path']} ({man['targets']['size'] / 1e6:.1f} MB)")
    for s in man["scrolls"]:
        o, b = s["output"], s["registration"]["holdout_bend"]
        print(
            f"{s['scroll']:<11} rows {o['rows']:>8,} patches {o['patches_with_rows']:>4} hi {o['hi_bytes_fetched'] / 1e9:.2f} GB "
            f"holdout worst {b['worst_um']:.2f} um  teacher p>0.5 at t=0: {o['teacher_prob_centre_gt_half_frac']:.3f}"
        )
    print(f"timing: {man['timing_s']}")


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scrolls", nargs="+", default=list(PAIRS))
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE, help="disk cache for meshes, transforms and CT chunks ('' disables)")
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--device", default="cuda", help="cuda or cpu (never mps)")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast on CUDA (off: fp32, the teacher's reference numerics)")
    ap.add_argument("--patches-per-scroll", type=int, default=200)
    ap.add_argument("--segments-per-scroll", type=int, default=12)
    ap.add_argument("--window", type=int, default=128, help="teacher window side in hi voxels (multiple of 128)")
    ap.add_argument("--edge-margin", type=float, default=16.0, help="hi voxels kept clear at every window face")
    ap.add_argument("--surface-pitch-vox9", type=float, default=1.0, help="surface sample pitch in lo voxels; 0 = grid vertices only")
    ap.add_argument("--min-points", type=int, default=64, help="minimum surface points for a patch to be used")
    ap.add_argument("--max-points-per-patch", type=int, default=None)
    ap.add_argument("--min-ct-valid", type=int, default=N_OFFSETS, help="ray samples that must lie in unmasked CT")
    ap.add_argument("--ray-mode", choices=("warp", "formula"), default="warp")
    ap.add_argument("--max-residual-um", type=float, default=15.0, help="gate on the worst held-out registration residual")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--io-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run-metadata", action="store_true", help="CPU-only verification; no teacher, no torch")
    ap.add_argument("--dry-run-segments", type=int, default=3)
    ap.add_argument("--verify-ct", type=int, default=0, help="dry run: CT depth-alignment check on this many patches per scroll")
    ap.add_argument("--report", default=None, help="dry run: write the full JSON report here")
    args = ap.parse_args(argv)
    args.scrolls = [pair_for(s).scroll for s in args.scrolls]  # fail-closed before any request
    if args.window <= 0 or args.window % CHUNK != 0:
        ap.error("--window must be a positive multiple of 128")
    if not (4.0 <= args.edge_margin < args.window / 2):
        ap.error("--edge-margin must be in [4, window/2)")
    if str(args.device).startswith("mps"):
        ap.error("--device mps is not supported")
    args.cache_dir = args.cache_dir or None
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run_metadata:
        doc = dry_run(args)
        doc["_report"] = args.report
        print_dry_run_summary(doc)
        return 0
    print_build_summary(build(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
