"""CLI runner to lift the 70 MIT-licensed 7.91-9.362 um segments from reader-v2-labels into Lift9 v1 + stos Parquet.

Reads:
  $VESUVIUS_DATA/data/reader-v2-labels/manifest.csv
  $VESUVIUS_DATA/data/reader-v2-labels/reader-v2-labels/<obj>/<seg>/...
Fetches each segment's registered native-resolution tifxyz mesh from S3 once (cached in
$VESUVIUS_DATA/cache/meshes/), lifts 2D ink + supervision masks into 3D normal-ray bags
under strict fail-closed guard.py checks, and outputs:
  - $VESUVIUS_DATA/data/lift9/segments/<scroll>__<segment>.parquet  (Lift9 v1 bags)
  - $VESUVIUS_DATA/data/lift9/stos_scribbles/<scroll>__<segment>.parquet (stos format)
  - $VESUVIUS_DATA/data/lift9/manifest.json  (complete lineage, hashes & scroll manifest)
"""

from __future__ import annotations

import os
import argparse
import csv
import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

from linc_vesuvius.guard import canonical_scroll_id, guard_sha
from linc_vesuvius.lift import (
    LiftConfig,
    export_stos_scribbles_parquet,
    lift_segment_arrays,
    write_lift9_parquet,
)
from linc_vesuvius.umbilicus import UmbilicusCurve

S3_HTTP = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
DATA_ROOT = Path(os.environ.get("VESUVIUS_DATA", "data"))


def _download(url: str, dest: Path) -> Path:
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as fh:
        fh.write(resp.read())
    tmp.replace(dest)
    return dest


def _parse_surface_volume_info(surface_volume_s3: str) -> tuple[str, str, str, float]:
    """Parse scroll, segment_s3_dir, volume_id, voxel_um from manifest surface_volume_s3 path.

    Example:
      PHerc0139/segments/20250108000000-w025_2025010863/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr
    """
    parts = surface_volume_s3.strip().split("/")
    scroll = canonical_scroll_id(parts[0])
    seg_s3 = parts[2]
    fname = parts[-1]
    m_um = re.search(r"(\d+(?:\.\d+)?)um", fname)
    m_vol = re.search(r"volume-(\d{14})", fname)
    if not (m_um and m_vol):
        raise ValueError(f"Cannot parse voxel_um / volume_id from {surface_volume_s3!r}")
    return scroll, seg_s3, m_vol.group(1), float(m_um.group(1))


def _fetch_volume_metadata(scroll: str, volume_id: str, cache_dir: Path) -> tuple[str, tuple[int, int, int], float]:
    """Resolve full S3 volume prefix, exact [Z, Y, X] shape, and exact voxel spacing."""
    meta_cache = cache_dir / "volume_meta" / f"{scroll}_{volume_id}.json"
    if meta_cache.is_file():
        doc = json.loads(meta_cache.read_text(encoding="utf-8"))
        return doc["s3_url"], tuple(doc["shape_zyx"]), float(doc["voxel_um"])

    # List volumes prefix via aws s3 ls --no-sign-request
    cmd = ["/opt/homebrew/bin/aws", "s3", "ls", "--no-sign-request", f"s3://vesuvius-challenge-open-data/{scroll}/volumes/"]
    out = subprocess.check_output(cmd, text=True, timeout=30)
    chosen = None
    for line in out.splitlines():
        tok = line.strip().split()[-1].rstrip("/")
        if tok.startswith(volume_id) and tok.endswith("-masked.zarr") and "fast-" not in tok:
            chosen = tok
            break
    if chosen is None:
        for line in out.splitlines():
            tok = line.strip().split()[-1].rstrip("/")
            if tok.startswith(volume_id) and tok.endswith(".zarr") and "fast-" not in tok:
                chosen = tok
                break
    if chosen is None:
        raise FileNotFoundError(f"No .zarr volume matching {volume_id} under {scroll}/volumes/")

    s3_url = f"{S3_HTTP}/{scroll}/volumes/{chosen}"
    # Read OME-Zarr metadata (zarr v3 zarr.json or v2 .zarray)
    z0_path = cache_dir / "volume_meta" / f"{scroll}_{volume_id}_zarr.json"
    shape_zyx = None
    voxel_um = None
    try:
        _download(f"{s3_url}/0/zarr.json", z0_path)
        z0 = json.loads(z0_path.read_text(encoding="utf-8"))
        shape_zyx = tuple(int(v) for v in z0["shape"])
    except Exception:
        za_path = cache_dir / "volume_meta" / f"{scroll}_{volume_id}_zarray.json"
        _download(f"{s3_url}/0/.zarray", za_path)
        za = json.loads(za_path.read_text(encoding="utf-8"))
        shape_zyx = tuple(int(v) for v in za["shape"])

    m_um = re.search(r"-(\d+(?:\.\d+)?)um-", chosen)
    if m_um:
        voxel_um = float(m_um.group(1))
    else:
        raise ValueError(f"Cannot extract voxel_um from {chosen}")

    meta_cache.parent.mkdir(parents=True, exist_ok=True)
    meta_cache.write_text(
        json.dumps({"s3_url": s3_url, "shape_zyx": list(shape_zyx), "voxel_um": voxel_um}, indent=2),
        encoding="utf-8",
    )
    return s3_url, shape_zyx, voxel_um


def _fetch_registered_mesh(scroll: str, seg_s3: str, volume_id: str, cache_dir: Path) -> Path:
    """Locate and download the segment's native-resolution tifxyz mesh registered to `volume_id`."""
    out_dir = cache_dir / "meshes" / scroll / f"{seg_s3}__on__{volume_id}.tifxyz"
    if (out_dir / "meta.json").is_file() and (out_dir / "x.tif").is_file():
        return out_dir

    cmd = [
        "/opt/homebrew/bin/aws",
        "s3",
        "ls",
        "--no-sign-request",
        f"s3://vesuvius-challenge-open-data/{scroll}/segments/{seg_s3}/mesh/",
    ]
    out = subprocess.check_output(cmd, text=True, timeout=30)
    candidates = [ln.strip().split()[-1].rstrip("/") for ln in out.splitlines() if ln.strip().endswith("/")]
    # Prefer exact volume_id match WITHOUT '-t2' (full-res tifxyz) first, then fallback to '-t2'
    exact = [c for c in candidates if f"-on-{volume_id}-" in c and not c.endswith("-t2.tifxyz")]
    if not exact:
        exact = [c for c in candidates if f"-on-{volume_id}-" in c]
    if not exact:
        raise FileNotFoundError(f"No mesh on {volume_id} under {scroll}/segments/{seg_s3}/mesh/ (saw: {candidates})")
    mesh_name = sorted(exact)[0]
    for fname in ("meta.json", "x.tif", "y.tif", "z.tif"):
        _download(f"{S3_HTTP}/{scroll}/segments/{seg_s3}/mesh/{mesh_name}/{fname}", out_dir / fname)
    return out_dir


def _open_zarr_array(path: Path):
    node = zarr.open(str(path), mode="r")
    if isinstance(node, zarr.Group) and "0" in node:
        return node["0"]
    return node


def _load_2d_labels(labels_root: Path, obj: str, seg: str, label_z: int) -> tuple[np.ndarray, np.ndarray, str]:
    seg_dir = labels_root / obj / seg
    ink_z = _open_zarr_array(seg_dir / f"{seg}_inklabels.zarr")
    sup_z = _open_zarr_array(seg_dir / f"{seg}_supervision_mask.zarr")
    ink_2d = np.asarray(ink_z[label_z]) > 0
    sup_2d = np.asarray(sup_z[label_z]) > 0
    h = hashlib.sha256()
    h.update(np.packbits(ink_2d).tobytes())
    h.update(np.packbits(sup_2d).tobytes())
    return ink_2d, sup_2d, h.hexdigest()[:16]


def _resolve_umbilicus(
    scroll: str,
    volume_id: str,
    s3_url: str,
    vol_shape: tuple[int, int, int],
    voxel_um: float,
    cache_dir: Path,
) -> tuple[UmbilicusCurve, Path]:
    """Load or compute a smooth mesh-free scroll umbilicus curve in target volume coordinates."""
    umb_path = cache_dir / "umbilicus" / f"{scroll}_{volume_id}.json"
    if umb_path.is_file():
        return UmbilicusCurve.from_json(umb_path, voxel_um=voxel_um), umb_path

    # Compute smooth per-z scroll center-axis from coarse L4 OME-Zarr pyramid (zero meshes/labels).
    # Retry transiently; NEVER silently cache a straight-axis fallback on error.
    from vc_reader.reader import open_node

    last_exc: Exception | None = None
    for level in (4, 3):
        for _attempt in range(3):
            try:
                coarse = np.asarray(open_node(f"{s3_url}/{level}")[:])
                umb = UmbilicusCurve.from_coarse_volume(
                    coarse,
                    scale_factor=(1 << level),
                    voxel_um=voxel_um,
                    full_z=vol_shape[0],
                    handedness=1,
                )
                umb.to_json(umb_path, source=f"coarse_L{level}_centroid:{s3_url}")
                return umb, umb_path
            except Exception as exc:
                last_exc = exc
    raise RuntimeError(f"Failed to compute coarse umbilicus for {scroll}/{volume_id}: {last_exc}")


def run_lift_batch(
    *,
    manifest_csv: Path,
    labels_root: Path,
    out_dir: Path,
    cache_dir: Path,
    max_segments: int | None = None,
    scrolls_filter: set[str] | None = None,
    pos_stride: int = 2,
    neg_stride: int = 6,
    val_scroll: str = "PHerc0814",
) -> dict:
    """Lift segments listed in manifest.csv into Lift9 v1 + stos Parquet files."""
    from vc_reader import tifxyz

    out_seg_dir = out_dir / "segments"
    out_stos_dir = out_dir / "stos_scribbles"
    out_seg_dir.mkdir(parents=True, exist_ok=True)
    out_stos_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(manifest_csv.open("r", encoding="utf-8")))
    results = []
    per_scroll_stos: dict[str, dict] = {}
    processed = 0

    for row in rows:
        scroll, seg_s3, vol_id, _ = _parse_surface_volume_info(row["surface_volume_s3"])
        if scrolls_filter and scroll not in scrolls_filter:
            continue
        if max_segments is not None and processed >= max_segments:
            break

        seg_local = row["segment"]
        label_z = int(row["label_z"])
        split = "val" if scroll == canonical_scroll_id(val_scroll) else "train"
        key = f"{scroll}__{seg_local}"
        out_pq = out_seg_dir / f"{key}.parquet"
        out_stos_pq = out_stos_dir / f"{key}.parquet"

        try:
            s3_url, vol_shape, voxel_um = _fetch_volume_metadata(scroll, vol_id, cache_dir)
            mesh_dir = _fetch_registered_mesh(scroll, seg_s3, vol_id, cache_dir)
            surface = tifxyz.read(str(mesh_dir), mask=False)
            xyz_hw3 = np.asarray(surface.xyz, dtype=np.float64)
            valid_hw = np.asarray(surface.valid, dtype=bool)
            scale_yx = (float(surface.scale[0]), float(surface.scale[1]))

            ink_2d, sup_2d, label_sha = _load_2d_labels(labels_root, row["object"], seg_local, label_z)
            umb, umb_cache_path = _resolve_umbilicus(scroll, vol_id, s3_url, vol_shape, voxel_um, cache_dir)
            # Copy scroll umbilicus into out_dir/umbilicus/ so Lift9 directory is 100% self-contained for Colab/Studio
            umb_rel = Path("umbilicus") / umb_cache_path.name
            umb_out = out_dir / umb_rel
            if not umb_out.is_file():
                umb_out.parent.mkdir(parents=True, exist_ok=True)
                umb_out.write_bytes(umb_cache_path.read_bytes())
            cfg = LiftConfig(
                scroll=scroll,
                segment=seg_local,
                voxel_um=voxel_um,
                volume_shape_zyx=vol_shape,
                split=split,
                source_kind="rv2_dense_9um",
                pos_stride=pos_stride,
                neg_stride=neg_stride,
                label_sha=label_sha,
            )
            tbl, stats = lift_segment_arrays(xyz_hw3, valid_hw, scale_yx, ink_2d, sup_2d, umb, cfg)
            pq_sha = write_lift9_parquet(tbl, out_pq)
            n_scribbles = export_stos_scribbles_parquet(tbl, out_stos_pq)

            rec = {
                "scroll": scroll,
                "segment": seg_local,
                "split": split,
                "volume_id": vol_id,
                "s3_volume": s3_url,
                "umbilicus_json": str(umb_out),
                "umbilicus_rel": str(umb_rel),
                "voxel_um": voxel_um,
                "volume_shape_zyx": list(vol_shape),
                "parquet": str(out_pq),
                "parquet_rel": str(out_pq.relative_to(out_dir)),
                "parquet_sha256": pq_sha,
                "stos_parquet": str(out_stos_pq),
                "stos_parquet_rel": str(out_stos_pq.relative_to(out_dir)),
                "stos_scribbles": n_scribbles,
                "kept_total": stats.kept_total,
                "kept_pos": stats.kept_pos,
                "kept_neg": stats.kept_neg,
                "dropped_hole_or_nan": stats.dropped_hole_or_nan,
                "dropped_oob_bag": stats.dropped_oob_bag,
                "dropped_dedup": stats.dropped_dedup,
                "status": "ok",
            }
            if n_scribbles > 0 and out_stos_pq.is_file():
                per_scroll_stos.setdefault(
                    scroll,
                    {"name": scroll, "scroll": scroll, "volume": s3_url, "split": split, "files": []},
                )["files"].append(str(out_stos_pq))
            print(
                f"[LIFT9 OK] {key} ({split}, {voxel_um}um): "
                f"pos={stats.kept_pos:,} neg={stats.kept_neg:,} scribbles={n_scribbles:,}"
            )
        except Exception as exc:
            rec = {"scroll": scroll, "segment": seg_local, "split": split, "status": "error", "error": repr(exc)}
            print(f"[LIFT9 ERR] {key}: {exc}")

        results.append(rec)
        processed += 1

    # Merge per-scroll stos Parquet files so `stos.train --manifest` can consume them directly
    stos_manifest = []
    merged_dir = out_dir / "stos_by_scroll"
    merged_dir.mkdir(parents=True, exist_ok=True)
    for scroll, info in sorted(per_scroll_stos.items()):
        if info["split"] != "train":
            continue
        tables = [pq.read_table(f) for f in info["files"]]
        if not tables:
            continue
        merged = pa.concat_tables(tables)
        merged_path = merged_dir / f"{scroll}_9um_scribbles.parquet"
        pq.write_table(merged, merged_path, compression="zstd")
        stos_manifest.append(
            {
                "name": scroll,
                "scroll": scroll,
                "volume": info["volume"],
                "labels": str(merged_path),
                "resolution": 0,
                "weight": 1.0,
                "cache_dir": str(DATA_ROOT / "cache" / "stos_zarr" / scroll),
                "cache_max_gb": 40,
            }
        )

    stos_manifest_path = out_dir / "stos_9um_train_manifest.json"
    stos_manifest_path.write_text(json.dumps(stos_manifest, indent=2), encoding="utf-8")

    summary = {
        "schema": "lift9/v1",
        "guard_sha": guard_sha(),
        "total_processed": len(results),
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "errors": sum(1 for r in results if r["status"] != "ok"),
        "total_pos_bags": sum(r.get("kept_pos", 0) for r in results),
        "total_neg_bags": sum(r.get("kept_neg", 0) for r in results),
        "stos_train_manifest": str(stos_manifest_path),
        "segments": results,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Lift 2D 8-9 um ink labels to Lift9 v1 3D normal-ray bags + stos Parquet")
    p.add_argument("--manifest-csv", type=Path, default=DATA_ROOT / "data/reader-v2-labels/manifest.csv")
    p.add_argument("--labels-root", type=Path, default=DATA_ROOT / "data/reader-v2-labels/reader-v2-labels")
    p.add_argument("--out-dir", type=Path, default=DATA_ROOT / "data/lift9")
    p.add_argument("--cache-dir", type=Path, default=DATA_ROOT / "cache")
    p.add_argument("--max-segments", type=int, default=None)
    p.add_argument("--scrolls", type=str, default=None, help="Comma-separated scrolls e.g. PHerc0139,PHerc0814")
    p.add_argument("--pos-stride", type=int, default=2)
    p.add_argument("--neg-stride", type=int, default=6)
    args = p.parse_args()
    scrolls_filter = {canonical_scroll_id(s) for s in args.scrolls.split(",") if s.strip()} if args.scrolls else None
    summary = run_lift_batch(
        manifest_csv=args.manifest_csv,
        labels_root=args.labels_root,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        max_segments=args.max_segments,
        scrolls_filter=scrolls_filter,
        pos_stride=args.pos_stride,
        neg_stride=args.neg_stride,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "segments"}, indent=2))


if __name__ == "__main__":
    main()
