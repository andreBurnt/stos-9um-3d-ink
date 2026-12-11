"""Google Colab A100 CUDA Training Script for Lift9 (Arm S: stos + Umbilicus FiLM + Normal-Ray MIL).

Enforces Fable 5.2 + Opus 5.5 red-team guardrails:
  1. CUDA A100/L4/H100 GPU REQUIRED (asserts torch.cuda.is_available(); rejects TPU/XLA trap).
  2. Verifies guard_sha on every Lift9 Parquet file before step 0 (fail-closed on reserved z-thirds).
  3. Zero-initialized 4-channel UmbilicusFiLMAdapter with 2,000-step CT-only 9 um warmup before
     unfreezing geometry channels (pass `--no-geometry` for pure CT baseline / no-umbilicus fallback).
  4. Normal-ray MIL LSE bag loss + stride-scaled off-sheet anti-bleed + peak localization entropy.
  5. Automatic checkpointing every 20 minutes to Google Drive / `--run-dir` with step-seeded auto-resume
     and periodic held-out PHerc0814 validation saving `best.pt`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from linc_vesuvius.guard import GuardError, canonical_scroll_id, check_z_range, verify_guard_sha
from linc_vesuvius.mil_model import (
    OFFSETS_VOX9,
    PriorEMA,
    ScoreMemoryBank,
    lift9_mil_loss,
    lift9_v6_batch_loss,
    lift9_v8_mixed_batch_loss,
    sample_normal_ray_logits,
)
from linc_vesuvius.umbilicus import UmbilicusCurve, compute_geometry_channels

TIER2_SCHEMA = "tier2_distill/v1"
OPEN_DATA_BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
N_TEACHER_OFFSETS = len(OFFSETS_VOX9)


def _volume_id(url: str) -> str:
    """Scan id (leading timestamp) of an Open Data volume URL, e.g. '.../volumes/20250728140407-9.362um-...zarr'."""
    return str(url).rstrip("/").rsplit("/", 1)[-1].split("-", 1)[0]


def _check_offsets(offsets, where: str) -> None:
    arr = np.asarray(offsets, dtype=np.float64).reshape(-1)
    if arr.shape != (N_TEACHER_OFFSETS,) or not np.allclose(arr, np.asarray(OFFSETS_VOX9), rtol=0.0, atol=1e-6):
        raise GuardError(f"{where}: teacher ray offsets {arr.tolist()} != OFFSETS_VOX9 {list(OFFSETS_VOX9)}")


def load_tier2_distill_scrolls(
    distill_manifest: Path,
    lift9_manifest: dict,
    *,
    umbilicus_by_scroll: dict[str, UmbilicusCurve] | None = None,
    pos_thresh: float = 0.35,
    holdout_mod: int = 0,
    part: str = "train",
) -> list[dict]:
    """Load Tier-2 cross-scan teacher targets (``targets_train.parquet``) grouped by scroll, fail-closed.

    Verifies ``guard_sha`` on the manifest AND the parquet, the schema / split stamps, the exact 17 ray
    offsets, the parquet sha256 recorded by the builder, finite teacher logits, and ``check_z_range(...,
    purpose="train")`` on every scroll's full ray extent. A scroll that is the Lift9 held-out ``val`` scroll
    is refused. Each scroll's 9 um ``s3_volume`` is resolved from the Tier-2 manifest (``s3_volume`` /
    ``lo_url`` / ``lo_volume``) with the Lift9 manifest's train segments as fallback; when both exist they
    must name the same scan, because ``p9_zyx`` is in that scan's level-0 voxels.

    ``holdout_mod > 0`` holds out whole segments for a teacher-agreement validation set: within each scroll
    the sorted segment ids with ``index % holdout_mod == holdout_mod - 1`` form ``part="holdout"`` and are
    removed from ``part="train"``. Both parts pass the same guards (they are train-scroll data).
    """
    if part not in ("train", "holdout"):
        raise ValueError(f"part must be 'train' or 'holdout', got {part!r}")
    import hashlib

    dm = json.loads(Path(distill_manifest).read_text(encoding="utf-8"))
    verify_guard_sha(dm.get("guard_sha"))
    if dm.get("schema") != TIER2_SCHEMA:
        raise GuardError(f"{distill_manifest}: schema {dm.get('schema')!r} != {TIER2_SCHEMA!r}")
    if dm.get("split") != "train":
        raise GuardError(f"{distill_manifest}: Tier-2 targets split {dm.get('split')!r} is not 'train'")
    _check_offsets((dm.get("rays") or {}).get("t_offsets_vox9", []), str(distill_manifest))

    dbase = Path(distill_manifest).parent
    tinfo = dm.get("targets") or {}
    tpath = Path(str(tinfo.get("path", "")))
    if not tpath.is_file():
        tpath = dbase / "targets_train.parquet"
    if not tpath.is_file():
        raise FileNotFoundError(f"Tier-2 targets_train.parquet not found next to {distill_manifest}")
    if tinfo.get("sha256"):
        h = hashlib.sha256()
        with open(tpath, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 23), b""):
                h.update(block)
        if h.hexdigest() != tinfo["sha256"]:
            raise GuardError(f"{tpath}: sha256 does not match the Tier-2 manifest")
    md = pq.read_schema(tpath).metadata or {}
    verify_guard_sha(md.get(b"guard_sha", b"").decode("utf-8") or None)
    if md.get(b"split") != b"train" or md.get(b"schema") != TIER2_SCHEMA.encode():
        raise GuardError(f"{tpath}: parquet split/schema stamp is not train/{TIER2_SCHEMA}")
    if b"t_offsets_vox9" in md:
        _check_offsets(json.loads(md[b"t_offsets_vox9"].decode("utf-8")), str(tpath))

    cols = ["scroll", "p9_zyx", "n9_zyx", "z_teacher_17", "voxel9_um"]
    if int(holdout_mod) > 0:
        cols.append("segment")
    tbl = pq.read_table(tpath, columns=cols)
    n = int(tbl.num_rows)
    if n == 0:
        raise GuardError(f"{tpath}: no Tier-2 rows")
    p9 = np.asarray(tbl["p9_zyx"].combine_chunks().flatten(), dtype=np.float32).reshape(n, 3)
    n9 = np.asarray(tbl["n9_zyx"].combine_chunks().flatten(), dtype=np.float32).reshape(n, 3)
    zt = np.asarray(tbl["z_teacher_17"].combine_chunks().flatten(), dtype=np.float32).reshape(n, N_TEACHER_OFFSETS)
    v9 = np.asarray(tbl["voxel9_um"], dtype=np.float64)
    scrolls = np.asarray(tbl["scroll"].to_pylist(), dtype=object)
    seg_ids = np.asarray(tbl["segment"].to_pylist(), dtype=object) if int(holdout_mod) > 0 else None
    if not (np.isfinite(p9).all() and np.isfinite(n9).all() and np.isfinite(zt).all()):
        raise GuardError(f"{tpath}: non-finite Tier-2 coordinates or teacher logits")

    lift9_val: set[str] = set()
    lift9_train: dict[str, tuple[str, float]] = {}
    for seg in lift9_manifest.get("segments", []):
        if seg.get("status") != "ok":
            continue
        cid = canonical_scroll_id(str(seg["scroll"]))
        if seg.get("split") == "val":
            lift9_val.add(cid)
        elif seg.get("split") == "train" and seg.get("s3_volume"):
            lift9_train.setdefault(cid, (str(seg["s3_volume"]), float(seg["voxel_um"])))
    t2_scrolls = {canonical_scroll_id(str(s.get("scroll", ""))): s for s in dm.get("scrolls", []) if s.get("scroll")}
    umb_map = umbilicus_by_scroll or {}

    out: list[dict] = []
    t_max = float(max(abs(t) for t in OFFSETS_VOX9))
    for sc in sorted(set(scrolls.tolist())):
        cid = canonical_scroll_id(str(sc))
        if cid in lift9_val:
            raise GuardError(f"Leakage blocked: Tier-2 scroll {cid} is a Lift9 held-out val scroll")
        rows = np.flatnonzero(scrolls == sc)
        if seg_ids is not None:
            seg_sorted = sorted(set(seg_ids[rows].tolist()))
            held = {g for i, g in enumerate(seg_sorted) if i % int(holdout_mod) == int(holdout_mod) - 1}
            in_held = np.fromiter((g in held for g in seg_ids[rows]), dtype=bool, count=len(rows))
            rows = rows[in_held] if part == "holdout" else rows[~in_held]
            if len(rows) == 0:
                continue
        elif part == "holdout":
            continue
        v_set = np.unique(np.round(v9[rows], 6))
        if len(v_set) != 1:
            raise GuardError(f"{cid}: mixed voxel9_um values {v_set.tolist()} in Tier-2 rows")
        v_um = float(v_set[0])
        p_s, n_s, z_s = p9[rows], n9[rows], zt[rows]
        # Exact ray z-extent the builder guarded: p_z +/- t_max * |n_z|
        ext = t_max * np.abs(n_s[:, 0])
        check_z_range(cid, float((p_s[:, 0] - ext).min()), float((p_s[:, 0] + ext).max()), v_um, purpose="train")

        ent = t2_scrolls.get(cid, {})
        url_t2 = ent.get("s3_volume") or ent.get("lo_url")
        if not url_t2 and ent.get("lo_volume"):
            url_t2 = f"{OPEN_DATA_BUCKET}/{sc}/volumes/{ent['lo_volume']}"
        if url_t2 and ent.get("lo_um") is not None and abs(float(ent["lo_um"]) - v_um) > 1e-3:
            raise GuardError(f"{cid}: Tier-2 manifest lo_um {ent['lo_um']} != parquet voxel9_um {v_um}")
        l9 = lift9_train.get(cid)
        if l9 is not None:
            if abs(l9[1] - v_um) > 1e-3:
                raise GuardError(f"{cid}: Lift9 voxel_um {l9[1]} != Tier-2 voxel9_um {v_um}")
            if url_t2 and _volume_id(url_t2) != _volume_id(l9[0]):
                raise GuardError(f"{cid}: Tier-2 lo scan {url_t2} is not the Lift9 scan {l9[0]} (p9_zyx frame mismatch)")
        url = url_t2 or (l9[0] if l9 is not None else None)
        if not url:
            raise GuardError(f"{cid}: cannot resolve the 9 um s3_volume from the Tier-2 or Lift9 manifest")

        nrm = np.linalg.norm(n_s, axis=1)
        ok = nrm > 1e-6
        n_unit = (n_s[ok] / nrm[ok, None]).astype(np.float32)
        p_ok, z_ok = np.ascontiguousarray(p_s[ok]), np.ascontiguousarray(z_s[ok])
        y_soft = (1.0 / (1.0 + np.exp(-z_ok.max(axis=1).astype(np.float64)))).astype(np.float32)
        same_vol = l9 is not None and str(l9[0]).rstrip("/") == str(url).rstrip("/")
        out.append(
            {
                "scroll": cid,
                "segment": "tier2_distill",
                "s3_volume": url,
                "resolution": 0,
                "voxel_um": v_um,
                "cache_tag": f"{cid}_L0" if same_vol else f"{cid}_L0_t2_{_volume_id(url)}",
                "p0": p_ok,
                "normals": n_unit,
                "labels": y_soft,  # soft teacher ray-max probability (logging only; v8 never reads labels)
                "weights": np.ones(len(p_ok), dtype=np.float32),
                "teacher": z_ok,
                "pos_idx": np.flatnonzero(y_soft > pos_thresh),
                "neg_idx": np.flatnonzero(y_soft <= pos_thresh),
                "umbilicus": umb_map.get(cid),
                "is_distill": True,
            }
        )
    return out


def apply_octahedral_aug(
    ct: np.ndarray,
    valid_bool: np.ndarray,
    p_loc: np.ndarray,
    n_loc: np.ndarray,
    perm: tuple[int, int, int],
    flips: tuple[bool, bool, bool],
    crop_side: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 48-element octahedral symmetry (axis permutation + sign flips) applied covariantly.

    The map is affine, ``x -> A x + c`` with ``A`` a signed permutation, and moves points and directions
    consistently: ``A (p + t n) + c = (A p + c) + t (A n)``. So the ray offset ``t`` along ``n_loc`` is
    invariant and depth-indexed targets (``teacher_logits[:, k]`` at ``OFFSETS_VOX9[k]``) need no remap.
    """
    p_loc = np.array(p_loc, dtype=np.float32, copy=True)
    n_loc = np.array(n_loc, dtype=np.float32, copy=True)
    if tuple(perm) != (0, 1, 2):
        ct = np.transpose(ct, perm)
        valid_bool = np.transpose(valid_bool, perm)
        p_loc = p_loc[:, perm]
        n_loc = n_loc[:, perm]
    S = float(crop_side - 1)
    for ax, do_flip in enumerate(flips):
        if do_flip:
            ct = np.flip(ct, axis=ax)
            valid_bool = np.flip(valid_bool, axis=ax)
            p_loc[:, ax] = S - p_loc[:, ax]
            n_loc[:, ax] = -n_loc[:, ax]
    return (
        np.ascontiguousarray(ct),
        np.ascontiguousarray(valid_bool),
        np.ascontiguousarray(p_loc),
        np.ascontiguousarray(n_loc),
    )


def apply_dihedral_yx_aug(
    ct: np.ndarray,
    valid_bool: np.ndarray,
    p_loc: np.ndarray,
    n_loc: np.ndarray,
    rot_k: int,
    flip_y: bool,
    flip_x: bool,
    crop_side: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact yx-plane dihedral augmentation (rot90^k then flips), covariant like ``apply_octahedral_aug``."""
    p_loc = np.array(p_loc, dtype=np.float32, copy=True)
    n_loc = np.array(n_loc, dtype=np.float32, copy=True)
    if rot_k:
        ct = np.rot90(ct, k=rot_k, axes=(1, 2)).copy()
        valid_bool = np.rot90(valid_bool, k=rot_k, axes=(1, 2)).copy()
        S = float(crop_side - 1)
        for _ in range(rot_k):
            py_old, px_old = p_loc[:, 1].copy(), p_loc[:, 2].copy()
            p_loc[:, 1] = S - px_old
            p_loc[:, 2] = py_old
            ny_old, nx_old = n_loc[:, 1].copy(), n_loc[:, 2].copy()
            n_loc[:, 1] = -nx_old
            n_loc[:, 2] = ny_old
    if flip_y:
        ct = np.flip(ct, axis=1).copy()
        valid_bool = np.flip(valid_bool, axis=1).copy()
        p_loc[:, 1] = (crop_side - 1.0) - p_loc[:, 1]
        n_loc[:, 1] = -n_loc[:, 1]
    if flip_x:
        ct = np.flip(ct, axis=2).copy()
        valid_bool = np.flip(valid_bool, axis=2).copy()
        p_loc[:, 2] = (crop_side - 1.0) - p_loc[:, 2]
        n_loc[:, 2] = -n_loc[:, 2]
    return ct, valid_bool, p_loc, n_loc


def assert_cuda_gpu() -> tuple[torch.device, torch.dtype, bool]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for Lift9 training (Colab A100/L4/H100/T4). "
            "Do NOT run 3D convnet training on TPU/XLA or CPU."
        )
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    # Use native bf16 on Ampere/Ada/Hopper (sm_80+: A100, L4, H100); use fp16 + GradScaler on Turing (T4)
    use_bf16 = props.major >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = not use_bf16
    print(
        f"[GPU OK] {name} (sm_{props.major}{props.minor}, {vram_gb:.1f} GB VRAM, "
        f"amp={'bf16' if use_bf16 else 'fp16+scaler'})"
    )
    return torch.device("cuda"), amp_dtype, use_scaler


class Lift9CropDataset(IterableDataset):
    """Streams random 192^3 CT crops + umbilicus geometry + normal-ray MIL bags from Lift9 Parquet."""

    def __init__(
        self,
        manifest_path: Path,
        *,
        crop_side: int = 192,
        bags_per_crop: int = 128,
        split: str = "train",
        cache_dir: Path | None = None,
        total_cache_gb: int = 80,
        seed: int = 42,
        start_step: int = 0,
        augment: bool = True,
        aug_3d: bool = False,
        compute_geom: bool = True,
        pos_anchor_prob: float = 0.65,
        scroll_weights: dict[str, float] | None = None,
        replay_manifest: Path | None = None,
        replay_frac: float = 0.0,
        distill_manifest: Path | None = None,
        distill_frac: float = 0.0,
        distill_pos_thresh: float = 0.35,
        distill_holdout_mod: int = 0,
        distill_eval: bool = False,
        distill_eval_part: str = "holdout",
        replay_scroll_sampling: str = "uniform",
    ) -> None:
        super().__init__()
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify_guard_sha(self.manifest.get("guard_sha"))
        self.crop_side = int(crop_side)
        self.bags_per_crop = int(bags_per_crop)
        self.split = str(split)
        self.cache_dir = cache_dir
        self.total_cache_gb = int(total_cache_gb)
        self.seed = int(seed)
        self.start_step = int(start_step)
        self.augment = bool(augment)
        self.aug_3d = bool(aug_3d)
        self.compute_geom = bool(compute_geom)
        self.pos_anchor_prob = float(pos_anchor_prob)
        self.scroll_weights = dict(scroll_weights) if scroll_weights else None
        self.replay_frac = float(replay_frac) if (replay_manifest is not None and split == "train") else 0.0
        self.replay_scrolls: list[dict] = []
        self.replay_probs: np.ndarray | None = None
        self.distill_eval = bool(distill_eval)
        self.replay_blur_range = (0.479, 0.890)
        self.replay_noise_range = (0.00179, 0.00332)

        self.segments = []
        base_dir = manifest_path.parent
        for seg in self.manifest["segments"]:
            if seg.get("status") != "ok" or seg.get("split") != split:
                continue
            pq_path = Path(seg["parquet"])
            if not pq_path.is_file() and seg.get("parquet_rel"):
                pq_path = base_dir / seg["parquet_rel"]
            if not pq_path.is_file():
                continue
            schema_meta = pq.read_schema(pq_path).metadata or {}
            verify_guard_sha(schema_meta.get(b"guard_sha", b"").decode("utf-8"))
            tbl = pq.read_table(
                pq_path,
                columns=["p0_z", "p0_y", "p0_x", "n_z", "n_y", "n_x", "label", "mask"],
            )
            if tbl.num_rows < 32:
                continue
            p0 = np.stack(
                [tbl["p0_z"].to_numpy(), tbl["p0_y"].to_numpy(), tbl["p0_x"].to_numpy()], axis=-1
            ).astype(np.float32)
            normals = np.stack(
                [tbl["n_z"].to_numpy(), tbl["n_y"].to_numpy(), tbl["n_x"].to_numpy()], axis=-1
            ).astype(np.float32)
            labels = tbl["label"].to_numpy().astype(np.float32)
            weights = tbl["mask"].to_numpy().astype(np.float32)

            # Second-line runtime guard check at load time
            check_z_range(
                seg["scroll"],
                float(p0[:, 0].min()),
                float(p0[:, 0].max()),
                float(seg["voxel_um"]),
                purpose=split,
            )
            vol_shape = tuple(int(v) for v in seg["volume_shape_zyx"])
            umb_path = Path(seg["umbilicus_json"]) if seg.get("umbilicus_json") else None
            if (umb_path is None or not umb_path.is_file()) and seg.get("umbilicus_rel"):
                umb_path = base_dir / seg["umbilicus_rel"]
            if umb_path is not None and umb_path.is_file():
                umb = UmbilicusCurve.from_json(umb_path, voxel_um=float(seg["voxel_um"]))
            else:
                umb = UmbilicusCurve.straight_axis(
                    z_max=float(vol_shape[0]),
                    cy=vol_shape[1] / 2.0,
                    cx=vol_shape[2] / 2.0,
                    voxel_um=float(seg["voxel_um"]),
                    handedness=1,
                )
            self.segments.append(
                {
                    "scroll": seg["scroll"],
                    "segment": seg["segment"],
                    "s3_volume": seg["s3_volume"],
                    "voxel_um": float(seg["voxel_um"]),
                    "vol_shape": vol_shape,
                    "p0": p0,
                    "normals": normals,
                    "labels": labels,
                    "weights": weights,
                    "pos_idx": np.flatnonzero(labels >= 0.5),
                    "neg_idx": np.flatnonzero(labels < 0.5),
                    "umbilicus": umb,
                }
            )
        if not self.segments:
            raise RuntimeError(f"No valid {split!r} segments found in {manifest_path}")

        # Optional Tier-1 human 3D scribble replay (OME-Zarr Level 2 ~9.6 um, exact voxel supervision)
        if replay_manifest is not None and split == "train" and self.replay_frac > 0.0:
            rm = json.loads(replay_manifest.read_text(encoding="utf-8"))
            verify_guard_sha(rm.get("guard_sha"))
            rbase = replay_manifest.parent
            psd_p = rbase / "psd_calibration.json"
            if psd_p.is_file():
                psd = json.loads(psd_p.read_text(encoding="utf-8"))
                aug_cfg = psd.get("augmentation", {})
                br = aug_cfg.get("blur_sigma_draw_range_l2_vox")
                nr = aug_cfg.get("noise_std_draw_range_normalized")
                if br and len(br) == 2:
                    self.replay_blur_range = (float(br[0]), float(br[1]))
                if nr and len(nr) == 2:
                    self.replay_noise_range = (float(nr[0]), float(nr[1]))
            lpq = Path(rm["labels_train"]["path"])
            if not lpq.is_file():
                lpq = rbase / "labels_L2_train.parquet"
            rmeta = pq.read_schema(lpq).metadata or {}
            verify_guard_sha(rmeta.get(b"guard_sha", b"").decode("utf-8"))
            rtbl = pq.read_table(lpq, columns=["scroll", "split", "label", "points_zyx"])
            scroll_vol_map = {
                s["scroll"]: (
                    s.get("s3_volume") or s.get("volume"),
                    int(s.get("resolution", 2)),
                    float(s.get("voxel_um_l2") or s.get("l2_voxel_um") or s.get("l2_pitch_um") or 9.596),
                    float(s.get("weight") or 0.0),
                )
                for s in rm.get("scrolls", [])
                if s.get("split") == "train"
            }
            by_scroll: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {}
            s_col = rtbl["scroll"].to_pylist()
            sp_col = rtbl["split"].to_pylist()
            lb_col = rtbl["label"].to_pylist()
            pt_col = rtbl["points_zyx"].to_pylist()
            for sc, sp, lb, pts_list in zip(s_col, sp_col, lb_col, pt_col, strict=True):
                if sp != "train" or sc not in scroll_vol_map or not pts_list:
                    continue
                arr = np.asarray(pts_list, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
                    continue
                is_ink = 1.0 if lb == "ink" else 0.0
                # Upweight verso/verso_fibre hard negatives slightly to enforce single-sheet localization
                wt_val = 1.5 if lb in ("verso", "verso_fibre") else 1.0
                p_list, l_list, w_list = by_scroll.setdefault(sc, ([], [], []))
                p_list.append(arr)
                l_list.append(np.full(len(arr), is_ink, dtype=np.float32))
                w_list.append(np.full(len(arr), wt_val, dtype=np.float32))
            for sc, (p_l, l_l, w_l) in sorted(by_scroll.items()):
                vol_url, res_lvl, v_um, sc_weight = scroll_vol_map[sc]
                p0_r = np.concatenate(p_l, axis=0)
                lbl_r = np.concatenate(l_l, axis=0)
                wt_r = np.concatenate(w_l, axis=0)
                check_z_range(sc, float(p0_r[:, 0].min()), float(p0_r[:, 0].max()), v_um, purpose="train")
                nrm_r = np.zeros_like(p0_r)
                nrm_r[:, 1] = 1.0
                self.replay_scrolls.append(
                    {
                        "scroll": sc,
                        "segment": f"tier1_L{res_lvl}",
                        "s3_volume": vol_url,
                        "resolution": res_lvl,
                        "voxel_um": v_um,
                        "p0": p0_r,
                        "normals": nrm_r,
                        "labels": lbl_r,
                        "weights": wt_r,
                        "pos_idx": np.flatnonzero(lbl_r >= 0.5),
                        "neg_idx": np.flatnonzero(lbl_r < 0.5),
                        "umbilicus": None,
                        "is_replay": True,
                        "sample_weight": sc_weight,
                    }
                )
            if replay_scroll_sampling == "manifest":
                # Upstream stos scroll weights (PHerc1667 0.46 / PHerc0139 0.42 / ...), not 1/5 each
                rw = np.array([max(0.0, s["sample_weight"]) for s in self.replay_scrolls], dtype=np.float64)
                if len(rw) == 0 or rw.sum() <= 0.0:
                    raise ValueError("replay_scroll_sampling='manifest' needs positive scroll 'weight' entries")
                self.replay_probs = rw / rw.sum()
            elif replay_scroll_sampling != "uniform":
                raise ValueError(f"replay_scroll_sampling must be 'uniform' or 'manifest', got {replay_scroll_sampling!r}")
            print(
                f"[REPLAY] Loaded {len(self.replay_scrolls)} Tier-1 L2 scrolls "
                f"({sum(len(s['p0']) for s in self.replay_scrolls):,} exact 3D points, "
                f"frac={self.replay_frac:.2f}, blur={self.replay_blur_range}, noise={self.replay_noise_range})",
                flush=True,
            )

        # Optional Tier-2 cross-scan 2.4 um -> 9 um depth-resolved teacher distillation targets (v8)
        self.distill_scrolls: list[dict] = []
        self.distill_frac = 0.0
        self._distill_cond_p = 0.0
        if distill_manifest is not None and self.distill_eval:
            # Held-out Tier-2 segments, un-augmented, for teacher-agreement validation (never trained on)
            self.distill_scrolls = load_tier2_distill_scrolls(
                Path(distill_manifest), self.manifest, pos_thresh=float(distill_pos_thresh),
                holdout_mod=int(distill_holdout_mod), part=str(distill_eval_part),
            )
            if not self.distill_scrolls:
                raise RuntimeError(f"distill_eval=True but the Tier-2 {distill_eval_part} part is empty (check --distill-holdout-mod)")
        elif distill_manifest is not None and split == "train" and float(distill_frac) > 0.0:
            replay_eff = self.replay_frac if self.replay_scrolls else 0.0
            if not (0.0 < float(distill_frac) <= 1.0) or replay_eff + float(distill_frac) > 1.0 + 1e-9:
                raise ValueError(
                    f"distill_frac={distill_frac} must be in (0, 1] and replay_frac + distill_frac <= 1 "
                    f"(replay_frac={replay_eff})"
                )
            umb_by_scroll: dict[str, UmbilicusCurve] = {}
            for s in self.segments:
                umb_by_scroll.setdefault(canonical_scroll_id(s["scroll"]), s["umbilicus"])
            self.distill_scrolls = load_tier2_distill_scrolls(
                Path(distill_manifest),
                self.manifest,
                umbilicus_by_scroll=umb_by_scroll,
                pos_thresh=float(distill_pos_thresh),
                holdout_mod=int(distill_holdout_mod),
                part="train",
            )
            self.distill_frac = float(distill_frac)
            # Sequential draw after the replay draw: P(distill) = (1 - replay_frac) * cond = distill_frac
            self._distill_cond_p = min(1.0, self.distill_frac / max(1e-9, 1.0 - replay_eff))
            print(
                f"[DISTILL] Loaded {len(self.distill_scrolls)} Tier-2 scrolls "
                f"({sum(len(s['p0']) for s in self.distill_scrolls):,} teacher rays x {N_TEACHER_OFFSETS} depths, "
                f"pos_rays={sum(len(s['pos_idx']) for s in self.distill_scrolls):,}, frac={self.distill_frac:.2f})",
                flush=True,
            )

        # Build per-segment sampling probabilities matching optional scroll weights
        if self.scroll_weights:
            counts_by_scroll: dict[str, int] = {}
            for s in self.segments:
                counts_by_scroll[s["scroll"]] = counts_by_scroll.get(s["scroll"], 0) + 1
            raw_p = np.array(
                [self.scroll_weights.get(s["scroll"], 0.05) / float(counts_by_scroll[s["scroll"]]) for s in self.segments],
                dtype=np.float64,
            )
            self.seg_probs = raw_p / raw_p.sum()
        else:
            self.seg_probs = None

    def __iter__(self):
        from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker else 0
        # Advance RNG deterministically with start_step so Colab reconnects never replay identical crops
        rng = np.random.default_rng(self.seed + 1009 * self.start_step + worker_id)
        opened_vols = {}
        n_scrolls = max(1, len({s["scroll"] for s in self.segments}))
        per_scroll_gb = max(4, self.total_cache_gb // n_scrolls)
        half = self.crop_side // 2
        val_cursor = 0

        while True:
            is_replay = False
            is_distill = False
            if self.distill_eval:
                # Deterministic round-robin over held-out Tier-2 scrolls (fixed seed -> identical crops every eval)
                seg = self.distill_scrolls[val_cursor % len(self.distill_scrolls)]
                val_cursor += 1
                is_distill = True
            elif self.augment and self.replay_scrolls and rng.random() < self.replay_frac:
                if self.replay_probs is not None:
                    seg = self.replay_scrolls[int(rng.choice(len(self.replay_scrolls), p=self.replay_probs))]
                else:
                    seg = self.replay_scrolls[int(rng.integers(0, len(self.replay_scrolls)))]
                is_replay = True
            elif self.augment and self.distill_scrolls and rng.random() < self._distill_cond_p:
                # No RNG draw happens here unless Tier-2 distillation is enabled (v3-v7 crop streams unchanged)
                seg = self.distill_scrolls[int(rng.integers(0, len(self.distill_scrolls)))]
                is_distill = True
            elif not self.augment:
                # Deterministic round-robin across all val segments (E1 balanced 8-segment coverage)
                seg = self.segments[val_cursor % len(self.segments)]
                val_cursor += 1
            elif self.seg_probs is not None:
                seg = self.segments[int(rng.choice(len(self.segments), p=self.seg_probs))]
            else:
                seg = self.segments[int(rng.integers(0, len(self.segments)))]
            use_pos = (rng.random() < self.pos_anchor_prob) and (len(seg["pos_idx"]) > 0)
            pool = seg["pos_idx"] if use_pos else seg["neg_idx"]
            if len(pool) == 0:
                continue
            anchor = seg["p0"][int(pool[int(rng.integers(0, len(pool)))])]
            jitter = rng.integers(-half // 3, half // 3 + 1, size=3) if self.augment else np.zeros(3, dtype=np.int64)
            z0 = int(round(anchor[0])) - half + int(jitter[0])
            y0 = int(round(anchor[1])) - half + int(jitter[1])
            x0 = int(round(anchor[2])) - half + int(jitter[2])
            z1, y1, x1 = z0 + self.crop_side, y0 + self.crop_side, x0 + self.crop_side

            # Third-line guard check on inclusive crop extent [z0, z1 - 1]; skip crop if edge jitter nears reserved-z
            try:
                check_z_range(
                    seg["scroll"], z0, z1 - 1, seg["voxel_um"],
                    purpose="train" if is_distill else self.split, margin_voxels=2,
                )
            except GuardError:
                continue

            # Gather all bags inside the crop (with margin for normal ray sampling)
            p0 = seg["p0"]
            # Tier-2 rays reach +/-6 native voxels: 16 keeps the whole ray >= 1 stride-4 field cell inside
            pad_in = 8 if is_replay else (16 if is_distill else (12 if self.crop_side <= 128 else 16))
            inside = (
                (p0[:, 0] >= z0 + pad_in) & (p0[:, 0] < z1 - pad_in)
                & (p0[:, 1] >= y0 + pad_in) & (p0[:, 1] < y1 - pad_in)
                & (p0[:, 2] >= x0 + pad_in) & (p0[:, 2] < x1 - pad_in)
            )
            idx = np.flatnonzero(inside)
            if len(idx) < 8:
                continue
            if len(idx) > self.bags_per_crop:
                idx = rng.choice(idx, size=self.bags_per_crop, replace=False)

            res_lvl = int(seg.get("resolution", 0))
            vol_key = (seg["s3_volume"], res_lvl)
            if vol_key not in opened_vols:
                cache_tag = seg.get("cache_tag") or f"{seg['scroll']}_L{res_lvl}"
                cdir = str(self.cache_dir / cache_tag) if self.cache_dir else None
                opened_vols[vol_key] = open_volume(seg["s3_volume"], res_lvl, cache_dir=cdir, cache_max_gb=per_scroll_gb)
            ct_raw, dest = read_bbox_with_padding(opened_vols[vol_key], (z0, y0, x0, z1, y1, x1))
            valid_bool = np.zeros(ct_raw.shape, dtype=bool)
            if dest is not None:
                # Match upstream stos tile_validity (MASK_TILE=8): dark air pores inside scanned tiles stay valid
                sub = ct_raw[dest]
                D, H, W = sub.shape
                tile = 8
                if H % tile == 0 and W % tile == 0:
                    holds = sub.reshape(D, H // tile, tile, W // tile, tile).max(axis=(2, 4)) != 0
                    valid_bool[dest] = np.repeat(np.repeat(holds, tile, axis=1), tile, axis=2)
                else:
                    valid_bool[dest] = sub != 0
            denom = 65535.0 if ct_raw.dtype == np.uint16 else 255.0
            ct = (ct_raw.astype(np.float32) / denom).copy()

            # Tier-1 L2 physics matching (PHerc0139 closed-loop PSD blur + noise before photometric jitter)
            if is_replay and self.augment:
                sig_l2 = float(rng.uniform(self.replay_blur_range[0], self.replay_blur_range[1]))
                n_l2 = float(rng.uniform(self.replay_noise_range[0], self.replay_noise_range[1]))
                ct = ndimage.gaussian_filter(ct, sigma=sig_l2).astype(np.float32)
                if n_l2 > 0.0:
                    ct = np.clip(ct + rng.normal(0.0, n_l2, size=ct.shape).astype(np.float32), 0.0, 1.0)

            # Scroll-agnostic photometric/MTF jitter (Council rec: prevent scroll-ID shortcuts across 7.91-9.36um)
            if self.augment:
                gamma = float(rng.uniform(0.85, 1.18))
                gain = float(rng.uniform(0.90, 1.10))
                bias = float(rng.uniform(-0.04, 0.04))
                noise_std = float(rng.uniform(0.0, 0.02))
                ct = np.clip(np.power(np.clip(ct, 1e-5, 1.0), gamma) * gain + bias, 0.0, 1.0)
                if (not is_replay) and self.aug_3d and rng.random() < 0.25:
                    # Slight isotropic PSF blur bridges 7.91um <-> 9.366um beamline sharpness differences
                    ct = ndimage.gaussian_filter(ct, sigma=float(rng.uniform(0.35, 0.85))).astype(np.float32)
                if noise_std > 0.0:
                    ct = np.clip(ct + rng.normal(0.0, noise_std, size=ct.shape).astype(np.float32), 0.0, 1.0)
                ct = np.where(valid_bool, ct, 0.0).astype(np.float32)

            p_loc = p0[idx] - np.array([z0, y0, x0], dtype=np.float32)
            n_loc = seg["normals"][idx].copy()

            # Teacher depth profiles (Tier-2) are indexed by the ray offset t, which both augmentations leave
            # invariant (p + t n transforms covariantly), so `teacher` rows are carried through untouched.
            if self.augment and self.aug_3d and not self.compute_geom:
                # Full exact 48-element 3D octahedral symmetry (6 axis perms x 8 sign flips, zero interpolation blur)
                perm = tuple(int(a) for a in rng.permutation(3))
                flips = tuple(bool(rng.integers(0, 2)) for _ in range(3))
                ct, valid_bool, p_loc, n_loc = apply_octahedral_aug(
                    ct, valid_bool, p_loc, n_loc, perm, flips, self.crop_side
                )
                rot_k, flip_y, flip_x = 0, False, False
            else:
                # Random exact dihedral augmentation in yx plane (disabled during val)
                if self.augment:
                    rot_k = int(rng.integers(0, 4))
                    flip_y = bool(rng.integers(0, 2))
                    flip_x = bool(rng.integers(0, 2))
                else:
                    rot_k, flip_y, flip_x = 0, False, False
                ct, valid_bool, p_loc, n_loc = apply_dihedral_yx_aug(
                    ct, valid_bool, p_loc, n_loc, rot_k, flip_y, flip_x, self.crop_side
                )

            if self.compute_geom and not is_replay and seg.get("umbilicus") is not None:
                geom = compute_geometry_channels(
                    (z0, y0, x0),
                    (self.crop_side, self.crop_side, self.crop_side),
                    seg["umbilicus"],
                    seg["voxel_um"],
                    rot90_k=rot_k,
                    flip_y=flip_y,
                    flip_x=flip_x,
                )
            elif self.compute_geom and is_distill:
                # Tier-2 scroll without a Lift9 umbilicus: full-shape zeros keep batch collation valid
                geom = np.zeros((4, self.crop_side, self.crop_side, self.crop_side), dtype=np.float32)
            else:
                geom = np.zeros((1,), dtype=np.float32)

            # Pad bags to fixed bags_per_crop with mask=0 for clean DataLoader collation
            K = self.bags_per_crop
            p_pad = np.full((K, 3), self.crop_side / 2.0, dtype=np.float32)
            n_pad = np.zeros((K, 3), dtype=np.float32)
            n_pad[:, 1] = 1.0
            y_pad = np.zeros(K, dtype=np.float32)
            w_pad = np.zeros(K, dtype=np.float32)
            m = len(idx)
            p_pad[:m] = p_loc
            n_pad[:m] = n_loc
            y_pad[:m] = seg["labels"][idx]
            w_pad[:m] = seg["weights"][idx]
            t_pad = np.zeros((K, N_TEACHER_OFFSETS), dtype=np.float32)
            if is_distill:
                t_pad[:m] = seg["teacher"][idx]

            yield {
                "ct": torch.from_numpy(ct),
                "valid": torch.from_numpy(valid_bool),
                "geom": torch.from_numpy(geom),
                "p0_local": torch.from_numpy(p_pad),
                "normal": torch.from_numpy(n_pad),
                "label": torch.from_numpy(y_pad),
                "weight": torch.from_numpy(w_pad),
                "point_exact": torch.tensor(is_replay, dtype=torch.bool),
                "is_distill": torch.tensor(is_distill, dtype=torch.bool),
                "teacher_logits": torch.from_numpy(t_pad),
            }


def build_arm_s_model(
    stos_checkpoint: Path,
    device: torch.device,
    *,
    use_geometry: bool = True,
    use_stride2_refiner: bool = False,
    input_upsample: int = 1,
):
    """Load stos-25.57m-linear-fs4.pt and optionally wrap with FiLM, Stride-2 refiner, or Kx input upsampling."""
    from vesuvius.ink_detection.stos.model import load_checkpoint
    from linc_vesuvius.mil_model import Stride2SkipRefiner, UmbilicusFiLMAdapter

    base, ckpt = load_checkpoint(str(stos_checkpoint), device=device)

    class Lift9ArmS(nn.Module):
        def __init__(self, stos_net: nn.Module, enable_geom: bool, enable_s2: bool, upsample: int) -> None:
            super().__init__()
            self.stos = stos_net
            self.enable_geom = enable_geom
            self.enable_s2 = enable_s2
            self.input_upsample = max(1, int(upsample))
            self.base_stride = 2 if enable_s2 else int(stos_net.field_stride)
            self.output_stride = max(1, self.base_stride // self.input_upsample)
            if enable_geom:
                self.film = UmbilicusFiLMAdapter(feature_channels=stos_net.config.field_width, geom_channels=4)
            if enable_s2:
                stem0_ch = int(stos_net.config.widths[0])
                self.refiner = Stride2SkipRefiner(
                    field_channels=int(stos_net.config.field_width),
                    stem_channels=stem0_ch,
                    hidden=int(stos_net.config.field_width),
                )

        def map_native_points(self, p_native: torch.Tensor) -> torch.Tensor:
            """Map native crop voxel coords to field grid indices (exact align_corners=False upsample shift)."""
            k = float(self.input_upsample)
            return (k * p_native + 0.5 * (k - 1.0)) / float(self.base_stride)

        def native_offset_scale(self) -> float:
            """Scale factor converting native voxel normal offsets to field grid index offsets."""
            return float(self.input_upsample) / float(self.base_stride)

        def forward_field(
            self, ct_bdhw: torch.Tensor, valid_bdhw: torch.Tensor, geom_b4dhw: torch.Tensor | None = None
        ) -> torch.Tensor:
            if self.input_upsample > 1:
                ct_in = F.interpolate(
                    ct_bdhw[:, None].float(),
                    scale_factor=float(self.input_upsample),
                    mode="trilinear",
                    align_corners=False,
                )[:, 0].to(ct_bdhw.dtype)
                val_in = (
                    F.interpolate(
                        valid_bdhw[:, None].float(),
                        scale_factor=float(self.input_upsample),
                        mode="nearest",
                    )[:, 0]
                    > 0.5
                )
            else:
                ct_in, val_in = ct_bdhw, valid_bdhw
            if not self.enable_s2:
                field = self.stos(ct_in, val_in)  # (B, C, K*D/4, K*H/4, K*W/4)
            else:
                # Hook-free, deepcopy-safe forward tapping stem[0] at stride=2 (exact parity with stos.forward)
                from vesuvius.ink_detection.stos.model import cell_encoding, shown_ct

                V = ct_in.shape[0]
                spacing = torch.ones(
                    V,
                    dtype=torch.float32 if ct_in.device.type == "mps" else torch.float64,
                    device=ct_in.device,
                )
                shown = shown_ct(ct_in, val_in, self.stos.encoder.standardization)
                x = torch.stack([shown, val_in.to(ct_in.dtype)], dim=1)
                stem0 = self.stos.encoder.stem[0](x, spacing)
                x = stem0
                for layer in self.stos.encoder.stem[1:]:
                    x = layer(x, spacing)
                maps = []
                for stage in self.stos.encoder.stages:
                    for layer in stage:
                        x = layer(x, spacing)
                    maps.append(x)
                if len(self.stos.attention) > 0:
                    deep = maps[-1]
                    _, C_deep, *deep_sides = deep.shape
                    x_vnc = deep.flatten(2).transpose(1, 2)
                    enc_nc = cell_encoding(tuple(deep_sides), C_deep, deep.device, x_vnc.dtype)
                    for block in self.stos.attention:
                        x_vnc = block(x_vnc, enc_nc)
                    maps[-1] = x_vnc.transpose(1, 2).reshape(V, C_deep, *deep_sides)
                field_s4 = self.stos.decoder(maps, spacing)
                field = self.refiner(field_s4, stem0)  # (B, C, K*D/2, K*H/2, K*W/2)
            if self.enable_geom and geom_b4dhw is not None:
                field = self.film(field, geom_b4dhw)
            return field

        def forward(
            self, ct_bdhw: torch.Tensor, valid_bdhw: torch.Tensor, geom_b4dhw: torch.Tensor | None = None
        ) -> torch.Tensor:
            field = self.forward_field(ct_bdhw, valid_bdhw, geom_b4dhw)
            B, C, D, H, W = field.shape
            flat = field.permute(0, 2, 3, 4, 1).reshape(-1, C)
            logits = self.stos.ink(flat).view(B, 1, D, H, W)
            return logits

    return Lift9ArmS(base, use_geometry, use_stride2_refiner, input_upsample).to(device), ckpt


def _exact_roc_auc(scores: np.ndarray, y: np.ndarray) -> float:
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _exact_pr_auc(scores: np.ndarray, y: np.ndarray) -> float:
    n_pos = int((y == 1).sum())
    if n_pos == 0 or len(scores) == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(prec[y_sorted == 1].sum() / n_pos)


def _run_val_eval(
    model: nn.Module,
    val_ds: Lift9CropDataset,
    device: torch.device,
    *,
    stride: int,
    use_geometry: bool,
    lambda_bleed: float,
    band_half_vox: float = 4.0,
    band_steps: int = 17,
    center_anchor: float = 0.0,
    loss_mode: str = "pu_bce",
    class_prior: float = 0.05,
    target_prior: float = 0.30,
    lambda_air: float = 0.25,
    num_crops: int = 24,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """Evaluate held-out PHerc0814 pooled + within-crop ROC-AUC, PR-AUC, calibration & loss."""
    model.eval()
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=0)
    losses: list[float] = []
    all_scores: list[np.ndarray] = []
    all_pt_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    within_num = 0.0
    within_den = 0.0
    off_scale = model.native_offset_scale() if hasattr(model, "native_offset_scale") else 1.0 / float(stride)
    offsets_bag = torch.linspace(-float(band_half_vox) * off_scale, float(band_half_vox) * off_scale, band_steps, device=device)
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= num_crops:
                break
            ct = batch["ct"].to(device)
            valid = batch["valid"].to(device)
            geom = batch["geom"].to(device) if use_geometry else None
            with torch.amp.autocast(device.type, dtype=amp_dtype) if device.type in ("cuda", "mps") else torch.no_grad():
                logits_b = model(ct, valid, geom)
                p_raw = batch["p0_local"][0].to(device)
                p_scaled = model.map_native_points(p_raw) if hasattr(model, "map_native_points") else (p_raw / float(stride))
                n_vec = batch["normal"][0].to(device)
                lbl = batch["label"][0].to(device)
                wt = batch["weight"][0].to(device)
                if loss_mode == "v6":
                    res = lift9_v6_batch_loss(
                        logits_b,
                        ct,
                        valid,
                        p_scaled.unsqueeze(0),
                        n_vec.unsqueeze(0),
                        lbl.unsqueeze(0),
                        wt.unsqueeze(0),
                        score_bank=None,
                        band_steps=band_steps,
                        band_half=float(band_half_vox) * off_scale,
                        center_anchor=center_anchor,
                        target_prior=target_prior,
                        class_prior_trim=class_prior,
                        lambda_pair=0.0,
                        lambda_air=lambda_air,
                    )
                else:
                    res = lift9_mil_loss(
                        logits_b,
                        p_scaled,
                        n_vec,
                        lbl,
                        wt,
                        lambda_bleed=lambda_bleed,
                        band_steps=band_steps,
                        band_half=float(band_half_vox) * off_scale,
                        off_scale=off_scale,
                        center_anchor=center_anchor,
                        loss_mode=loss_mode,
                        class_prior=class_prior,
                    )
                z_bag, v_bag = sample_normal_ray_logits(logits_b, p_scaled, n_vec, offsets_bag)
                p_bag = torch.softmax(z_bag / 0.5, dim=-1)
                s_bag = (p_bag * z_bag).sum(dim=-1)
                z_pt = z_bag[:, band_steps // 2]
                keep = (wt * v_bag.float()) > 0.5
                if keep.any():
                    s_np = s_bag[keep].float().cpu().numpy()
                    p_np = z_pt[keep].float().cpu().numpy()
                    y_np = (lbl[keep] > 0.5).cpu().numpy().astype(np.int32)
                    all_scores.append(s_np)
                    all_pt_scores.append(p_np)
                    all_labels.append(y_np)
                    np_c = int((y_np == 1).sum())
                    nn_c = int((y_np == 0).sum())
                    if np_c > 0 and nn_c > 0:
                        w_c = float(np_c * nn_c)
                        within_num += w_c * _exact_roc_auc(s_np, y_np)
                        within_den += w_c
            losses.append(float(res["loss"]))
    model.train()
    if not all_scores:
        return {"val_loss": float("inf"), "val_roc_auc": 0.5, "val_within_auc": 0.5, "val_point_auc": 0.5, "val_pr_auc": 0.0, "val_pos_prob": 0.0, "val_neg_prob": 0.0, "val_pos_logit": 0.0, "val_neg_logit": 0.0}
    S = np.concatenate(all_scores)
    P = np.concatenate(all_pt_scores)
    Y = np.concatenate(all_labels)
    pos = Y == 1
    neg = Y == 0
    probs = 1.0 / (1.0 + np.exp(-np.clip(S, -40.0, 40.0)))
    return {
        "val_loss": float(np.mean(losses)),
        "val_roc_auc": _exact_roc_auc(S, Y),
        "val_within_auc": float(within_num / within_den) if within_den > 0.0 else float("nan"),
        "val_point_auc": _exact_roc_auc(P, Y),
        "val_pr_auc": _exact_pr_auc(S, Y),
        "val_pos_prob": float(probs[pos].mean()) if pos.any() else 0.0,
        "val_neg_prob": float(probs[neg].mean()) if neg.any() else 0.0,
        "val_pos_logit": float(S[pos].mean()) if pos.any() else 0.0,
        "val_neg_logit": float(S[neg].mean()) if neg.any() else 0.0,
    }


def _run_distill_val(
    model: nn.Module,
    t2_val_ds: Lift9CropDataset,
    device: torch.device,
    *,
    num_crops: int = 16,
    amp_dtype: torch.dtype = torch.bfloat16,
    prefix: str = "t2",
    n_boot: int = 200,
) -> dict[str, float]:
    """Teacher-agreement metrics on held-out Tier-2 segments (the only in-domain depth-resolved validation).

    ``t2_auc_max``: student ray-max logit vs teacher ``max_t p > 0.5``; ``t2_auc_center``: t=0 logit vs teacher
    ``p(t=0) > 0.5``; ``t2_kd_kl``: mean per-element KL(teacher || student) at T=1; ``t2_cal_shift``:
    logit(mean student p) - logit(mean teacher p); ``t2_depth_agree``: fraction of teacher-positive rays whose
    student depth argmax is within 2 offset steps (1.5 lo voxels) of the teacher's.

    v9 (forensic postmortem): pooled AUC over a few crops is dominated by per-crop logit offsets (16 crops gave a
    crop-bootstrap SD of 0.09-0.14). Also reported: ``*_within_max`` / ``*_within_ctr`` (pair-weighted within-crop
    AUC, the ray-level signal), ``*_between_max`` (AUC of the crop-mean score), ``*_const_kl`` (KL of the best
    constant predictor; ``*_kd_kl`` at or above it means no ray-level information), and ``*_auc_max_sd`` /
    ``*_within_ctr_sd`` (crop-bootstrap standard deviations). ``prefix`` renames the keys (``t2tr`` = train segments).
    """
    model.eval()
    off_field = torch.tensor(OFFSETS_VOX9, dtype=torch.float32, device=device) * float(model.native_offset_scale())
    zs_all: list[torch.Tensor] = []
    zt_all: list[torch.Tensor] = []
    cid_all: list[torch.Tensor] = []
    with torch.no_grad():
        for i, item in enumerate(t2_val_ds):
            if i >= num_crops:
                break
            ct = item["ct"][None].to(device)
            valid = item["valid"][None].to(device)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(ct, valid, None)
            p_field = model.map_native_points(item["p0_local"].to(device))
            z_s, ok = sample_normal_ray_logits(logits, p_field, item["normal"].to(device), off_field)
            keep = ok & (item["weight"].to(device) > 0.0)
            if keep.any():
                zs_all.append(z_s[keep].float().cpu())
                zt_all.append(item["teacher_logits"][keep.cpu()].float())
                cid_all.append(torch.full((int(keep.sum()),), i, dtype=torch.long))
    model.train()
    if not zs_all:
        return {}
    z_s = torch.cat(zs_all).double()
    z_t = torch.cat(zt_all).double()
    q = torch.sigmoid(z_t)
    ce = F.binary_cross_entropy_with_logits(z_s, q, reduction="none")
    ent = F.binary_cross_entropy_with_logits(z_t, q, reduction="none")
    ps_bar = torch.sigmoid(z_s).mean().clamp(1e-6, 1.0 - 1e-6)
    pt_bar = q.mean().clamp(1e-6, 1.0 - 1e-6)
    y_max = (q.amax(dim=-1) > 0.5).numpy().astype(np.int32)
    c = z_t.shape[1] // 2
    y_ctr = (q[:, c] > 0.5).numpy().astype(np.int32)
    pos = torch.from_numpy(y_max == 1)
    agree = (
        float(((z_s[pos].argmax(dim=-1) - z_t[pos].argmax(dim=-1)).abs() <= 2).double().mean()) if pos.any() else float("nan")
    )
    s_max = z_s.amax(dim=-1).numpy()
    s_ctr = z_s[:, c].numpy()
    cid = torch.cat(cid_all).numpy()
    crops = [np.flatnonzero(cid == k) for k in np.unique(cid)]

    def _within(score: np.ndarray, y: np.ndarray, groups: list[np.ndarray]) -> float:
        num = den = 0.0
        for g in groups:
            w = float(int((y[g] == 1).sum()) * int((y[g] == 0).sum()))
            if w > 0.0:
                num += w * _exact_roc_auc(score[g], y[g])
                den += w
        return num / den if den > 0.0 else float("nan")

    crop_mean = np.zeros_like(s_max)
    for g in crops:
        crop_mean[g] = s_max[g].mean()
    q_bar = q.mean().clamp(1e-6, 1.0 - 1e-6)
    const_kl = float(-(q_bar * torch.log(q_bar) + (1.0 - q_bar) * torch.log1p(-q_bar)) - ent.mean())
    boot_auc: list[float] = []
    boot_within: list[float] = []
    if int(n_boot) > 0 and len(crops) >= 4:
        rng_b = np.random.default_rng(0)
        for _ in range(int(n_boot)):
            pick = [crops[int(k)] for k in rng_b.integers(0, len(crops), len(crops))]
            idx = np.concatenate(pick)
            boot_auc.append(_exact_roc_auc(s_max[idx], y_max[idx]))
            boot_within.append(_within(s_ctr, y_ctr, pick))
    out = {
        "auc_max": _exact_roc_auc(s_max, y_max),
        "auc_center": _exact_roc_auc(s_ctr, y_ctr),
        "within_max": _within(s_max, y_max, crops),
        "within_ctr": _within(s_ctr, y_ctr, crops),
        "between_max": _exact_roc_auc(crop_mean, y_max),
        "kd_kl": float((ce - ent).mean()),
        "const_kl": const_kl,
        "cal_shift": float(torch.logit(ps_bar) - torch.logit(pt_bar)),
        "depth_agree": agree,
        "z_std": float(z_s.std()),
        "auc_max_sd": float(np.nanstd(boot_auc)) if boot_auc else float("nan"),
        "within_ctr_sd": float(np.nanstd(boot_within)) if boot_within else float("nan"),
        "crops": float(len(crops)),
        "rays": float(z_s.shape[0]),
        "pos_frac": float(y_max.mean()),
    }
    return {f"{prefix}_{k}": v for k, v in out.items()}


def train(args: argparse.Namespace) -> None:
    distill_on = bool(getattr(args, "distill_manifest", ""))
    if distill_on and args.loss_mode != "v6":
        raise ValueError("--distill-manifest (Tier-2 v8 distillation) requires --loss-mode v6")
    device, amp_dtype, use_scaler = assert_cuda_gpu()
    grad_accum = max(1, int(args.grad_accum))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "gpu": torch.cuda.get_device_name(0),
                "amp_dtype": str(amp_dtype),
                "grad_accum": grad_accum,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    model, _ = build_arm_s_model(
        Path(args.stos_ckpt),
        device,
        use_geometry=not args.no_geometry,
        use_stride2_refiner=bool(args.stride2_refiner),
        input_upsample=int(args.input_upsample),
    )

    # Anti-forgetting differential LR: keep pretrained 2.4um encoder stable while decoder/ink head adapts to 9um
    enc_params, head_params = [], []
    enc_anchor: list[tuple[nn.Parameter, torch.Tensor, float]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("stos.encoder."):
            enc_params.append(p)
            if args.l2sp_lambda > 0.0:
                p0_det = p.detach().clone()
                norm_sq = float(p0_det.float().square().sum().item())
                enc_anchor.append((p, p0_det, max(norm_sq, 1e-6)))
        else:
            head_params.append(p)
    enc_lr = args.lr * float(args.encoder_lr_mult)
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": enc_lr, "weight_decay": 1e-4},
            {"params": head_params, "lr": args.lr, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.99),
    )
    warmup_steps = max(0, int(args.warmup_steps))
    if warmup_steps > 0:
        def _lr_mult(cur_step: int) -> float:
            if cur_step < warmup_steps:
                return 0.05 + 0.95 * (cur_step / float(warmup_steps))
            prog = min(1.0, (cur_step - warmup_steps) / float(max(1, args.steps - warmup_steps)))
            return 0.05 + 0.475 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Smooth EMA teacher copy (mirrors upstream stos/train.py momentum=0.994 for cross-scroll stability)
    ema_decay = float(args.ema_decay)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False) if ema_decay > 0.0 else None
    print(
        f"[OPT] enc_params={len(enc_params)} (lr={enc_lr:.2e}, l2sp={args.l2sp_lambda:.1e}/{args.l2sp_mode}) "
        f"head_params={len(head_params)} (lr={args.lr:.2e}) warmup={warmup_steps} ema={ema_decay} "
        f"upsample={args.input_upsample} loss={args.loss_mode}",
        flush=True,
    )

    start_step = 0
    best_auc = -1.0
    latest_ckpt = run_dir / "latest.pt"
    if latest_ckpt.is_file():
        saved = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        if ema_model is not None and "ema_model" in saved:
            ema_model.load_state_dict(saved["ema_model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        if use_scaler and "scaler" in saved:
            scaler.load_state_dict(saved["scaler"])
        start_step = int(saved["step"])
        best_auc = float(saved.get("best_auc", -1.0))
        print(f"[RESUME] Resumed from {latest_ckpt} at step {start_step} (best_auc={best_auc:.4f})")

    scroll_weights: dict[str, float] | None = None
    if args.scroll_weights:
        scroll_weights = {}
        for tok in str(args.scroll_weights).split(","):
            if "=" in tok:
                k_s, v_s = tok.split("=", 1)
                scroll_weights[k_s.strip()] = float(v_s.strip())

    ds = Lift9CropDataset(
        Path(args.manifest),
        crop_side=args.crop_side,
        bags_per_crop=args.bags_per_crop,
        split="train",
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        total_cache_gb=args.cache_gb,
        seed=args.seed,
        start_step=start_step,
        augment=True,
        aug_3d=bool(args.aug_3d),
        compute_geom=not args.no_geometry,
        pos_anchor_prob=float(args.pos_anchor_prob),
        scroll_weights=scroll_weights,
        replay_manifest=Path(args.replay_manifest) if args.replay_manifest else None,
        replay_frac=float(args.replay_frac),
        distill_manifest=Path(args.distill_manifest) if distill_on else None,
        distill_frac=float(args.distill_frac) if distill_on else 0.0,
        distill_holdout_mod=int(args.distill_holdout_mod) if distill_on else 0,
        replay_scroll_sampling=str(args.replay_scroll_sampling),
    )
    t2_val_ds: Lift9CropDataset | None = None
    if distill_on and int(args.distill_holdout_mod) > 0:
        if not args.no_geometry:
            raise ValueError("--distill-holdout-mod (Tier-2 teacher-agreement val) requires --no-geometry")
        t2_val_ds = Lift9CropDataset(
            Path(args.manifest),
            crop_side=args.crop_side,
            bags_per_crop=args.bags_per_crop,
            split="val",
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            total_cache_gb=max(8, args.cache_gb // 4),
            seed=args.seed + 4242,
            start_step=0,
            augment=False,
            compute_geom=False,
            pos_anchor_prob=0.50,
            distill_manifest=Path(args.distill_manifest),
            distill_holdout_mod=int(args.distill_holdout_mod),
            distill_eval=True,
        )
        print(
            f"[DISTILL-VAL] {sum(len(s['p0']) for s in t2_val_ds.distill_scrolls):,} held-out teacher rays in "
            f"{len(t2_val_ds.distill_scrolls)} scrolls (segment index % {int(args.distill_holdout_mod)})",
            flush=True,
        )
    t2_train_ds: Lift9CropDataset | None = None
    if t2_val_ds is not None and int(args.distill_train_val_crops) > 0:
        # Same un-augmented protocol on TRAIN segments: t2tr_* far above t2_* = memorisation, not learning
        t2_train_ds = Lift9CropDataset(
            Path(args.manifest),
            crop_side=args.crop_side,
            bags_per_crop=args.bags_per_crop,
            split="val",
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            total_cache_gb=max(8, args.cache_gb // 4),
            seed=args.seed + 9191,
            start_step=0,
            augment=False,
            compute_geom=False,
            pos_anchor_prob=0.50,
            distill_manifest=Path(args.distill_manifest),
            distill_holdout_mod=int(args.distill_holdout_mod),
            distill_eval=True,
            distill_eval_part="train",
        )
    if args.select_metric != "val_roc_auc" and t2_val_ds is None:
        raise ValueError(f"--select-metric {args.select_metric} requires --distill-manifest and --distill-holdout-mod > 0")
    try:
        val_ds: Lift9CropDataset | None = Lift9CropDataset(
            Path(args.manifest),
            crop_side=args.crop_side,
            bags_per_crop=args.bags_per_crop,
            split="val",
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            total_cache_gb=max(8, args.cache_gb // 4),
            seed=args.seed + 777,
            start_step=0,
            augment=False,
            compute_geom=not args.no_geometry,
            pos_anchor_prob=0.50,
        )
    except RuntimeError:
        val_ds = None
    import os as _os
    eff_workers = min(int(args.workers), max(1, _os.cpu_count() or 2))
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=eff_workers, pin_memory=True)

    model.train()
    last_save = time.monotonic()
    t_log = time.monotonic()
    stride = int(model.output_stride)
    off_scale = model.native_offset_scale()
    band_half_vox = float(args.band_half)
    band_steps = max(5, int(round(band_half_vox * 4)) + 1)
    if band_steps % 2 == 0:
        band_steps += 1
    score_bank = ScoreMemoryBank(capacity=int(args.pair_bank_size)) if args.loss_mode == "v6" else None
    v6_kw = dict(
        band_steps=band_steps,
        band_half=band_half_vox * off_scale,
        center_anchor=float(args.center_anchor),
        target_prior=float(args.target_prior),
        class_prior_trim=float(args.class_prior),
        lambda_pair=float(args.lambda_pair),
        lambda_air=float(args.lambda_air),
        bce_prior_mode=str(args.bce_prior_mode),
        prior_ema=PriorEMA(0.99) if args.bce_prior_mode == "ema" else None,
        mil_bce_weight=float(args.mil_bce_weight),
        score_bank_exact=(
            ScoreMemoryBank(capacity=int(args.pair_bank_size)) if (args.split_pair_banks and args.loss_mode == "v6") else None
        ),
    )
    v8_kw = dict(
        off_scale=off_scale,  # OFFSETS_VOX9 are native lo-scan voxels -> field grid offsets
        temp=float(getattr(args, "distill_temp", 1.0)),
        pos_boost=float(getattr(args, "distill_pos_boost", 2.0)),
        lambda_rank=float(getattr(args, "distill_lambda_rank", 0.25)),
        lambda_air=float(args.lambda_air),
    )

    # Step-0 baseline evaluation on held-out PHerc0814 before any gradient update
    if val_ds is not None and start_step == 0:
        v0 = _run_val_eval(
            ema_model if ema_model is not None else model,
            val_ds,
            device,
            stride=stride,
            use_geometry=False,
            lambda_bleed=0.0,
            band_half_vox=band_half_vox,
            band_steps=band_steps,
            center_anchor=float(args.center_anchor),
            loss_mode=args.loss_mode,
            class_prior=args.class_prior,
            target_prior=float(args.target_prior),
            lambda_air=float(args.lambda_air),
            num_crops=args.val_crops,
            amp_dtype=amp_dtype,
        )
        if t2_val_ds is not None:
            v0.update(_run_distill_val(ema_model if ema_model is not None else model, t2_val_ds, device, num_crops=int(args.distill_val_crops), amp_dtype=amp_dtype))
            if t2_train_ds is not None:
                v0.update(_run_distill_val(ema_model if ema_model is not None else model, t2_train_ds, device, num_crops=int(args.distill_train_val_crops), amp_dtype=amp_dtype, prefix="t2tr", n_boot=0))
            print("[T2VAL] step=000000 " + " ".join(f"{k}={v0[k]:.4f}" for k in sorted(v0) if k.startswith("t2")), flush=True)
        best_auc = v0.get(args.select_metric, v0["val_roc_auc"])
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step": 0, **{k: round(v, 5) for k, v in v0.items()}, "best_auc": round(best_auc, 5)}) + "\n")
        print(
            f"[VAL] step=000000 roc_auc={v0['val_roc_auc']:.4f} within={v0['val_within_auc']:.4f} pt_auc={v0['val_point_auc']:.4f} pr_auc={v0['val_pr_auc']:.4f} "
            f"pos_p={v0['val_pos_prob']:.3f} neg_p={v0['val_neg_prob']:.3f} "
            f"pos_z={v0['val_pos_logit']:.2f} neg_z={v0['val_neg_logit']:.2f} loss={v0['val_loss']:.4f}",
            flush=True,
        )

    opt.zero_grad(set_to_none=True)
    step = start_step
    accum_idx = 0
    accum_loss = 0.0
    accum_mil = 0.0
    accum_aux = 0.0
    accum_xkd = 0.0
    accum_cal = 0.0

    for batch in loader:
        ct = batch["ct"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        geom = batch["geom"].to(device, non_blocking=True) if not args.no_geometry else None
        next_step = step + 1
        use_geom = None if (args.no_geometry or next_step <= args.geom_warmup_steps) else geom
        lambda_bleed = min(1.0, next_step / 3000.0) * args.lambda_bleed

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits_b = model(ct, valid, use_geom)
            if args.loss_mode == "v6":
                p_field_b = model.map_native_points(batch["p0_local"].to(device, non_blocking=True))
                pt_exact_b = batch.get("point_exact")
                if pt_exact_b is not None:
                    pt_exact_b = pt_exact_b.to(device, non_blocking=True)
                if distill_on:
                    # Mixed batch: is_distill=False -> v6 (Lift9 + Tier-1 replay), True -> v8 Tier-2 distill
                    res = lift9_v8_mixed_batch_loss(
                        logits_b,
                        ct,
                        valid,
                        p_field_b,
                        batch["normal"].to(device, non_blocking=True),
                        batch["label"].to(device, non_blocking=True),
                        batch["weight"].to(device, non_blocking=True),
                        batch["teacher_logits"].to(device, non_blocking=True),
                        batch["is_distill"].to(device, non_blocking=True),
                        point_exact_mask=pt_exact_b,
                        score_bank=score_bank,
                        distill_weight=float(args.distill_weight),
                        v6_kwargs=v6_kw,
                        v8_kwargs=v8_kw,
                    )
                    stats_xkd = float(res["l_xkd_kl"])
                    stats_cal = float(res["kd_cal_shift"])
                else:
                    res = lift9_v6_batch_loss(
                        logits_b,
                        ct,
                        valid,
                        p_field_b,
                        batch["normal"].to(device, non_blocking=True),
                        batch["label"].to(device, non_blocking=True),
                        batch["weight"].to(device, non_blocking=True),
                        point_exact_mask=pt_exact_b,
                        score_bank=score_bank,
                        **v6_kw,
                    )
                    stats_xkd = 0.0
                    stats_cal = 0.0
                total_loss = res["loss"]
                stats_mil = float(res["l_mil"])
                stats_aux = float(res["l_pair"])
            else:
                total_loss = torch.zeros((), device=device)
                stats_mil, stats_aux, stats_xkd, stats_cal = 0.0, 0.0, 0.0, 0.0
                for b in range(ct.shape[0]):
                    p_scaled = model.map_native_points(batch["p0_local"][b].to(device))
                    n_vec = batch["normal"][b].to(device)
                    res = lift9_mil_loss(
                        logits_b[b : b + 1],
                        p_scaled,
                        n_vec,
                        batch["label"][b].to(device),
                        batch["weight"][b].to(device),
                        lambda_bleed=lambda_bleed,
                        band_steps=band_steps,
                        band_half=band_half_vox * off_scale,
                        off_scale=off_scale,
                        center_anchor=float(args.center_anchor),
                        loss_mode=args.loss_mode,
                        class_prior=args.class_prior,
                    )
                    total_loss = total_loss + res["loss"] / ct.shape[0]
                    stats_mil += float(res["l_mil"]) / ct.shape[0]
                    stats_aux += float(res["l_bleed"]) / ct.shape[0]

            if enc_anchor:
                if args.l2sp_mode == "relative":
                    l2sp = sum((p - p0).float().square().sum() / norm_sq for p, p0, norm_sq in enc_anchor) / float(len(enc_anchor))
                else:
                    l2sp = sum((p - p0).float().square().mean() for p, p0, _ in enc_anchor) / float(len(enc_anchor))
                total_loss = total_loss + float(args.l2sp_lambda) * l2sp

        scaler.scale(total_loss / float(grad_accum)).backward()
        accum_loss += float(total_loss.item()) / float(grad_accum)
        accum_mil += stats_mil / float(grad_accum)
        accum_aux += stats_aux / float(grad_accum)
        accum_xkd += stats_xkd / float(grad_accum)
        accum_cal += stats_cal / float(grad_accum)
        accum_idx += 1

        if accum_idx < grad_accum:
            continue

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if ema_model is not None:
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

        step += 1
        step_loss, step_mil, step_aux, step_xkd, step_cal = accum_loss, accum_mil, accum_aux, accum_xkd, accum_cal
        accum_idx = 0
        accum_loss = accum_mil = accum_aux = accum_xkd = accum_cal = 0.0

        if step == start_step + 1 or step % 50 == 0:
            dt_win = max(time.monotonic() - t_log, 1e-3)
            steps_s = (1.0 if step == start_step + 1 else 50.0) / dt_win
            t_log = time.monotonic()
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            aux_key = "pair" if args.loss_mode == "v6" else "bleed"
            rec = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "step": step,
                "loss": round(step_loss, 5),
                "mil": round(step_mil, 5),
                aux_key: round(step_aux, 5),
                "lr": float(sched.get_last_lr()[-1]),
                "steps_per_sec": round(steps_s, 3),
                "gpu_mem_gb": round(mem_gb, 2),
            }
            if distill_on:
                rec["xkd_kl"] = round(step_xkd, 5)
                rec["kd_cal_shift"] = round(step_cal, 4)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"step={step:06d}/{args.steps} loss={rec['loss']:.4f} "
                f"mil={step_mil:.4f} {aux_key}={step_aux:.4f} "
                + (f"xkd_kl={step_xkd:.4f} cal={step_cal:+.2f} " if distill_on else "")
                + f"lr={rec['lr']:.2e} {steps_s:.2f} it/s mem={mem_gb:.1f}GB",
                flush=True,
            )

        # Periodic validation on held-out PHerc0814 saving best.pt by highest ROC-AUC (evaluating EMA teacher if enabled)
        if val_ds is not None and (step % args.val_every == 0 or step >= args.steps):
            eval_net = ema_model if ema_model is not None else model
            vm = _run_val_eval(
                eval_net,
                val_ds,
                device,
                stride=stride,
                use_geometry=(not args.no_geometry and step > args.geom_warmup_steps),
                lambda_bleed=lambda_bleed,
                band_half_vox=band_half_vox,
                band_steps=band_steps,
                center_anchor=float(args.center_anchor),
                loss_mode=args.loss_mode,
                class_prior=args.class_prior,
                target_prior=float(args.target_prior),
                lambda_air=float(args.lambda_air),
                num_crops=args.val_crops,
                amp_dtype=amp_dtype,
            )
            if t2_val_ds is not None:
                vm.update(_run_distill_val(eval_net, t2_val_ds, device, num_crops=int(args.distill_val_crops), amp_dtype=amp_dtype))
                if t2_train_ds is not None:
                    vm.update(_run_distill_val(eval_net, t2_train_ds, device, num_crops=int(args.distill_train_val_crops), amp_dtype=amp_dtype, prefix="t2tr", n_boot=0))
                print(f"[T2VAL] step={step:06d} " + " ".join(f"{k}={vm[k]:.4f}" for k in sorted(vm) if k.startswith("t2")), flush=True)
            auc = vm.get(args.select_metric, vm["val_roc_auc"])
            new_best = max(best_auc, auc) if math.isfinite(auc) else best_auc
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step": step, **{k: round(v, 5) for k, v in vm.items()}, "best_auc": round(new_best, 5)}) + "\n")
            print(
                f"[VAL] step={step:06d} roc_auc={vm['val_roc_auc']:.4f} within={vm['val_within_auc']:.4f} pt_auc={vm['val_point_auc']:.4f} (best={best_auc:.4f}) "
                f"pr_auc={vm['val_pr_auc']:.4f} pos_p={vm['val_pos_prob']:.3f} neg_p={vm['val_neg_prob']:.3f} "
                f"pos_z={vm['val_pos_logit']:.2f} neg_z={vm['val_neg_logit']:.2f} loss={vm['val_loss']:.4f}",
                flush=True,
            )
            if vm["val_pos_prob"] < 0.02 or (math.isfinite(vm["val_roc_auc"]) and vm["val_roc_auc"] < 0.52):
                print(f"[WARN] Potential collapse detected at step {step}: pos_p={vm['val_pos_prob']:.4f} roc_auc={vm['val_roc_auc']:.4f}", flush=True)
            if math.isfinite(auc) and auc > best_auc:
                best_auc = auc
                tmp_best = run_dir / "best.pt.tmp"
                torch.save(
                    {
                        "step": step,
                        "val_roc_auc": vm["val_roc_auc"],
                        "select_metric": args.select_metric,
                        "select_value": best_auc,
                        "val_metrics": vm,
                        "output_stride": stride,
                        "input_upsample": int(args.input_upsample),
                        "use_stride2_refiner": bool(args.stride2_refiner),
                        "use_geometry": not args.no_geometry,
                        "model": eval_net.state_dict(),
                    },
                    tmp_best,
                )
                tmp_best.replace(run_dir / "best.pt")
                print(f"[BEST] Saved {run_dir / 'best.pt'} ({args.select_metric}={best_auc:.4f}, within={vm['val_within_auc']:.4f}, pt_auc={vm['val_point_auc']:.4f})", flush=True)

        # Checkpoint every 15 minutes or every 1000 steps
        if (time.monotonic() - last_save >= 900.0) or (step % 1000 == 0) or (step >= args.steps):
            tmp = run_dir / "latest.pt.tmp"
            ckpt_payload = {
                "step": step,
                "best_auc": best_auc,
                "output_stride": stride,
                "input_upsample": int(args.input_upsample),
                "use_stride2_refiner": bool(args.stride2_refiner),
                "use_geometry": not args.no_geometry,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
            }
            if ema_model is not None:
                ckpt_payload["ema_model"] = ema_model.state_dict()
            if use_scaler:
                ckpt_payload["scaler"] = scaler.state_dict()
            torch.save(ckpt_payload, tmp)
            tmp.replace(latest_ckpt)
            last_save = time.monotonic()
            print(f"[CKPT] Saved {latest_ckpt} at step {step}", flush=True)

        if step >= args.steps:
            break


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab A100 Lift9 + Umbilicus 3D Ink Trainer")
    p.add_argument("--manifest", required=True, help="Path to Lift9 manifest.json")
    p.add_argument("--stos-ckpt", required=True, help="Path to stos-25.57m-linear-fs4.pt")
    p.add_argument("--run-dir", required=True, help="Output checkpoint directory (e.g. Google Drive)")
    p.add_argument("--cache-dir", default="/content/vc_cache")
    p.add_argument("--cache-gb", type=int, default=80, help="Total disk cache budget across all scrolls (GB)")
    p.add_argument("--crop-side", type=int, default=192)
    p.add_argument("--bags-per-crop", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (keeps effective batch=4 across L4/T4/A100)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-crops", type=int, default=24)
    p.add_argument("--geom-warmup-steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--encoder-lr-mult", type=float, default=0.1, help="Lower LR multiplier on pretrained stos encoder to prevent catastrophic forgetting")
    p.add_argument("--l2sp-lambda", type=float, default=1e-3, help="L2-SP weight anchor toward pretrained stos encoder weights")
    p.add_argument("--l2sp-mode", choices=("mean", "relative"), default="mean", help="'relative' uses Fable v6 scale-free ||dW||^2/||W0||^2 anchor")
    p.add_argument("--warmup-steps", type=int, default=0, help="Linear LR warmup steps before cosine decay (v6 recommends 500)")
    p.add_argument("--ema-decay", type=float, default=0.995, help="EMA teacher decay (0 disables EMA)")
    p.add_argument("--band-half", type=float, default=2.0, help="Normal-ray MIL half-width in native voxels (4.0 for v6)")
    p.add_argument("--center-anchor", type=float, default=0.35, help="Blend weight on exact t=0 sheet logit (aligns point_auc with band_max_auc)")
    p.add_argument("--lambda-bleed", type=float, default=0.25)
    p.add_argument("--loss-mode", choices=("bce", "pu_bce", "nnpu", "v6"), default="pu_bce", help="Bag objective: v6 (batch-pooled prior-matched + pair bank + air gate), pu_bce, or bce")
    p.add_argument("--class-prior", type=float, default=0.05, help="Top negative trim fraction (protects unlabeled faint ink)")
    p.add_argument("--target-prior", type=float, default=0.30, help="Target ink prior pi for v6 batch-pooled BCE")
    p.add_argument("--lambda-pair", type=float, default=0.5, help="Weight on v6 cross-crop pairwise logistic AUC loss")
    p.add_argument("--lambda-air", type=float, default=0.25, help="Weight on v6 label-free air-gated localization loss")
    p.add_argument("--pair-bank-size", type=int, default=16384, help="Per-class FIFO score bank capacity for v6 pairwise AUC loss")
    p.add_argument("--pos-anchor-prob", type=float, default=0.65, help="Fraction of crops anchored on positive bags (0.40 for v6)")
    p.add_argument("--scroll-weights", default="", help="Optional comma-separated scroll sampling weights (e.g. PHerc0139=0.4,PHerc0500P2=0.2)")
    p.add_argument("--replay-manifest", default="", help="Optional Tier-1 L2 human 3D scribble replay manifest.json (v7)")
    p.add_argument("--replay-frac", type=float, default=0.30, help="Fraction of train crops sampled from Tier-1 replay when --replay-manifest is set")
    p.add_argument("--distill-manifest", default="", help="Optional Tier-2 cross-scan teacher distillation manifest.json (v8, e.g. /content/tier2_distill/manifest.json); requires --loss-mode v6")
    p.add_argument("--distill-frac", type=float, default=0.40, help="Fraction of train crops sampled from Tier-2 distillation targets when --distill-manifest is set")
    p.add_argument("--distill-temp", type=float, default=1.0, help="Distillation temperature T (Hinton form: fixed point stays z_student = z_teacher for any T)")
    p.add_argument("--distill-weight", type=float, default=1.0, help="Weight on the v8 distillation loss for is_distill crops")
    p.add_argument("--distill-pos-boost", type=float, default=2.0, help="Per-ray weight multiplier for teacher-positive rays (max sigmoid(z_T) > 0.35)")
    p.add_argument("--distill-lambda-rank", type=float, default=0.25, help="Weight on v8 cross-crop ray-max RankNet consistency (0 disables)")
    p.add_argument("--distill-holdout-mod", type=int, default=0, help="Hold out every Nth Tier-2 segment per scroll for teacher-agreement validation (0 disables; 6 recommended)")
    p.add_argument("--distill-val-crops", type=int, default=16, help="Held-out Tier-2 crops per validation pass")
    p.add_argument("--distill-train-val-crops", type=int, default=0, help="Also score this many un-augmented TRAIN-segment Tier-2 crops per validation pass (t2tr_*; memorisation gap). 0 disables")
    p.add_argument("--select-metric", choices=("val_roc_auc", "t2_auc_max", "t2_auc_center", "t2_within_ctr", "t2_within_max"), default="val_roc_auc", help="Metric that selects best.pt (t2_* need --distill-holdout-mod; v9 recommends t2_within_ctr with --distill-val-crops >= 128)")
    p.add_argument("--bce-prior-mode", choices=("batch", "ema", "none"), default="batch", help="v6 BCE class weighting: batch = legacy per-call pi_hat (per-crop normalisation at batch 1), ema = running pi_hat, none = plain BCE")
    p.add_argument("--mil-bce-weight", type=float, default=1.0, help="BCE weight of Lift9 MIL bags (0 = Lift9 contributes ranking only, no calibration force)")
    p.add_argument("--split-pair-banks", action="store_true", help="Rank exact Tier-1 point scores and MIL-pooled Lift9 scores in separate memory banks")
    p.add_argument("--replay-scroll-sampling", choices=("uniform", "manifest"), default="uniform", help="Tier-1 replay scroll sampling: uniform (legacy 1/5 each) or the manifest's upstream stos weights")
    p.add_argument("--no-geometry", action="store_true")
    p.add_argument("--stride2-refiner", action="store_true", help="Enable zero-init Stride-2 (18.7 um) 3D skip-upsampling refiner head")
    p.add_argument("--input-upsample", type=int, default=1, choices=(1, 2), help="Trilinearly upsample native input crop by K before stos (K=2 for v6a up2)")
    p.add_argument("--aug-3d", action="store_true", help="Enable 48-element 3D octahedral symmetry + PSF blur jitter (recommended with --no-geometry)")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    train(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
