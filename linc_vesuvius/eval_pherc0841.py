"""Official-parity surface-sparse PHerc0841 (9.366 um) 3D Ink benchmark evaluator.

Reuses the exact evaluation points, tile mask, surface normals, normal-ray offsets (-4..+4),
and Mann-Whitney ROC-AUC from upstream `vesuvius.ink_detection.stos.surface_benchmark`.

Supports:
  - `--mode blend` (default): exact official step-(side/2) overlapping windows blended with a
    Gaussian window (sigma = side/8), eliminating single-window InstanceNorm phase noise
    (reproduces official `outputs/bench0841_stos_9um.json` to <= 0.002).
  - `--mode core`: fast single-window evaluation for quick debugging.
  - Native `stos` (stride=4), `Lift9ArmS` `Stride2SkipRefiner` (stride=2), `v6a up2`
    (`input_upsample=2`), and `v6b ctx256` (`--crop-side 256`, 2.40 mm <= 2.5 mm prize limit).
  - Exact zero-shift 3D Test-Time Augmentation (`--tta none|d4yx|rot24|oct48`) via query-space
    coordinate transforms (`linc_vesuvius.tta`).
  - Within-core vs between-core AUC decomposition on every segment.
  - Upstream's scan-mask gate: a window scores a normal-ray query only when the voxel nearest it is inside the
    scan mask (not an all-zero 8x8 tile), so points whose ray reaches masked voxels are dropped exactly as in
    `stos.infer.infer_surface`.
  - `--save-preds`: per-segment point / band-max logits, labels, mesh indices and core 3D block ids of every
    scored point, written to `.npz` for `scripts/bootstrap_compare.py` (nothing is collected when omitted).
"""

from __future__ import annotations

import os
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from linc_vesuvius.guard import CLEAN_TRAINING_SCROLLS, GuardError, canonical_scroll_id, check_infer_crop_edge
from linc_vesuvius.tta import TTA_GROUPS, apply_crop, forward_points
from vesuvius.ink_detection.stos.data import MASK_TILE, normalize_raw_ct, tile_validity
from vesuvius.ink_detection.stos.model import ink_logits, load_checkpoint, sample_field
from vesuvius.ink_detection.stos.surface_benchmark import (
    DEFAULT_TILES,
    OFFSETS,
    SCANS,
    SEGMENTS,
    _open,
    _sha256,
    normals,
    roc_auc,
    segment_points,
    tile_mask,
)
from vesuvius.ink_detection.volume_io import read_bboxes_with_padding


def _read_windows_aligned(volume, origins_zyx: list[tuple[int, int, int]], side: int, device: torch.device):
    bboxes = []
    offsets = []
    for sz, sy, sx in origins_zyx:
        ty0 = (sy // MASK_TILE) * MASK_TILE
        tx0 = (sx // MASK_TILE) * MASK_TILE
        ty1 = -(-(sy + side) // MASK_TILE) * MASK_TILE
        tx1 = -(-(sx + side) // MASK_TILE) * MASK_TILE
        bboxes.append((sz, ty0, tx0, sz + side, ty1, tx1))
        offsets.append((sy - ty0, sx - tx0))
    reads = read_bboxes_with_padding(volume, bboxes, fill_value=0)
    raw_list, valid_list = [], []
    for (arr_dhw, _), (oy, ox) in zip(reads, offsets, strict=True):
        full = torch.from_numpy(arr_dhw)
        v_full = tile_validity(full, MASK_TILE)
        raw_list.append(full[:, oy : oy + side, ox : ox + side])
        valid_list.append(v_full[:, oy : oy + side, ox : ox + side])
    raw_b = torch.stack(raw_list, dim=0).to(device)
    valid_b = torch.stack(valid_list, dim=0).to(device)
    ct_b = torch.where(valid_b, normalize_raw_ct(raw_b), 0.0)
    return ct_b, valid_b


def _within_group_auc(scores: np.ndarray, ink: np.ndarray, grp: np.ndarray) -> float:
    num = den = 0.0
    for g in np.unique(grp):
        m = grp == g
        p = scores[m & ink]
        n = scores[m & ~ink]
        if len(p) > 0 and len(n) > 0:
            w = float(len(p) * len(n))
            num += w * roc_auc(p, n)
            den += w
    return float(num / den) if den > 0.0 else float("nan")


def _field_reach_phys(side: int, field_stride: int, up_k: int) -> float:
    """Last crop-local voxel (physical units) that sample_field can read without zero padding.

    Field index k sits at model-input voxel s*k; with align_corners=False input upsampling by up_k,
    model-input voxel u <-> physical voxel (u - 0.5*(up_k-1))/up_k. up_k=1 -> side - s (124 for 128/s4).
    """
    return (up_k * side - field_stride - 0.5 * (up_k - 1)) / up_k


def _frozen_member_weights(names: list[str], weights: list[float] | None, logit_scale_json: Path | None) -> np.ndarray:
    """Per-member logit weights w_m / sigma_m (sum 1), frozen BEFORE touching PHerc0841.

    For a rank metric a per-model offset mu_m cannot change AUC (sum_m w_m (l_m - mu_m)/sigma_m = sum_m (w_m/sigma_m) l_m
    - const), so z-scoring == weighting by 1/sigma_m. sigma_m must come from Track A clean-training val scrolls.
    """
    w = np.asarray(weights if weights else [1.0] * len(names), dtype=np.float64)
    if w.shape != (len(names),) or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError(f"--weights must be {len(names)} non-negative finite numbers, got {weights}")
    if logit_scale_json is not None:
        doc = json.loads(Path(logit_scale_json).read_text(encoding="utf-8"))
        cal = [canonical_scroll_id(s) for s in doc.get("_meta", {}).get("calibration_scrolls", [])]
        if not cal or any(s not in CLEAN_TRAINING_SCROLLS for s in cal):
            raise GuardError(f"logit scales must come from Track A clean-training val scrolls only, got {cal}")
        missing = [n for n in names if n not in doc]
        if missing:
            raise ValueError(f"{logit_scale_json} has no sigma for {missing}")
        w = w / np.asarray([float(doc[n]["sigma"]) for n in names], dtype=np.float64)
    return w / w.sum()


PREDS_FORMAT = "linc_vesuvius.eval_pherc0841.preds/v1"
PREDS_ARRAYS = ("point_logits", "band_max_logits", "labels", "block_ids", "mesh_yx")


def write_preds_npz(path: Path, per_segment: dict[str, dict[str, np.ndarray]], meta: dict) -> Path:
    """Write `--save-preds` arrays (pickle-free, atomic). Keys: `segments`, `meta` (JSON), `<segment>/<array>`.

    Per segment, aligned over its N scored points: point_logits (N,) f8 at offset 0, band_max_logits (N,) f8,
    labels (N,) bool, block_ids (N,) i8 (the core 3D block each point's within/between-core AUC uses),
    mesh_yx (N, 2) i8 mesh-grid index; plus block_zyx (B, 3) i8, the block lattice coordinate of each id.
    """
    arrays: dict[str, np.ndarray] = {
        "segments": np.asarray(list(per_segment), dtype=np.str_),
        "meta": np.asarray(json.dumps({**meta, "format": PREDS_FORMAT}, sort_keys=True)),
    }
    for seg, arrs in per_segment.items():
        n = {len(arrs[k]) for k in PREDS_ARRAYS}
        if len(n) != 1:
            raise ValueError(f"{seg}: per-point arrays disagree on length {sorted(n)}")
        arrays.update({f"{seg}/{k}": v for k, v in arrs.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)
    return path


def preds_paths(save_preds: Path | None, runs: list[Path | list[Path]]) -> list[Path | None]:
    """One `.npz` per evaluated run: `save_preds` itself for a single run, else `<dir>/<checkpoint stem>.npz`."""
    if save_preds is None:
        return [None] * len(runs)
    save_preds = Path(save_preds)
    if save_preds.suffix == ".npz":
        if len(runs) != 1:
            raise ValueError(f"--save-preds {save_preds}: {len(runs)} runs are evaluated, pass a directory")
        return [save_preds]
    if save_preds.exists() and not save_preds.is_dir():
        raise ValueError(f"--save-preds {save_preds}: exists and is not a directory")
    groups = [[Path(c) for c in r] if isinstance(r, (list, tuple)) else [Path(r)] for r in runs]
    stems = ["+".join(c.stem for c in g) for g in groups]
    if len(set(stems)) != len(stems):  # e.g. runs/a/best.pt and runs/b/best.pt
        stems = ["+".join(f"{c.parent.name}_{c.stem}" for c in g) for g in groups]
    if len(set(stems)) != len(stems):
        raise ValueError(f"--save-preds: checkpoint names collide {stems}; evaluate them with separate .npz paths")
    return [save_preds / f"{s}.npz" for s in stems]


def _load_eval_model(
    checkpoint: Path,
    *,
    device: torch.device,
    base_stos_ckpt: Path | None = None,
    input_upsample_override: int | None = None,
):
    """Load either a native `stos` checkpoint (`teacher`) or a `Lift9ArmS` checkpoint."""
    raw_ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = raw_ckpt.get("ema_model") or raw_ckpt.get("model")
    is_lift9 = ("teacher" not in raw_ckpt) and (state_dict is not None)
    if not is_lift9:
        model, ckpt_meta = load_checkpoint(checkpoint, weights="teacher", device=device)
        model.eval()
        up_k = max(1, int(input_upsample_override or raw_ckpt.get("input_upsample", 1)))
        base_stride = int(model.config.field_stride)

        def _fwd_native(ct: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
            if up_k > 1:
                ct_in = torch.nn.functional.interpolate(
                    ct[:, None].float(), scale_factor=float(up_k), mode="trilinear", align_corners=False
                )[:, 0].to(ct.dtype)
                val_in = torch.nn.functional.interpolate(
                    val[:, None].float(), scale_factor=float(up_k), mode="nearest"
                )[:, 0] > 0.5
                return model(ct_in, val_in)
            return model(ct, val)

        return (
            model,
            model.ink,
            int(model.config.view_side),
            base_stride,
            up_k,
            int(ckpt_meta.get("update", 0)),
            _fwd_native,
        )

    from linc_vesuvius.colab_train_lift9 import build_arm_s_model

    use_s2 = bool(raw_ckpt.get("use_stride2_refiner", False)) or any(
        k.startswith("refiner.") for k in state_dict
    )
    use_geom = bool(raw_ckpt.get("use_geometry", False)) and any(
        k.startswith("film.") for k in state_dict
    )
    up_k = max(1, int(input_upsample_override or raw_ckpt.get("input_upsample", 1)))
    base_path = base_stos_ckpt or Path(os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "models/stos/stos-25.57m-linear-fs4.pt"))
    if not base_path.is_file():
        raise FileNotFoundError(f"Base stos checkpoint required to instantiate Lift9ArmS: {base_path}")
    arm_model, _ = build_arm_s_model(
        base_path,
        device=device,
        use_geometry=use_geom,
        use_stride2_refiner=use_s2,
        input_upsample=up_k,
    )
    arm_model.load_state_dict(state_dict, strict=True)
    arm_model.eval()
    return (
        arm_model,
        arm_model.stos.ink,
        int(arm_model.stos.config.view_side),
        int(arm_model.base_stride),
        up_k,
        int(raw_ckpt.get("step", raw_ckpt.get("update", 0))),
        lambda ct, val: arm_model.forward_field(ct, val, None),
    )


def evaluate_checkpoint_pherc0841_9um(
    checkpoint: Path | list[Path],
    *,
    cache_dir: Path,
    volume_cache_dir: str,
    volume_cache_max_gb: float = 12.0,
    device_str: str = "mps",
    batch_size: int = 4,
    core_side: int | None = None,
    crop_side: int | None = None,
    mode: str = "blend",
    tta_group: str = "none",
    use_autocast: bool = True,
    base_stos_ckpt: Path | None = None,
    input_upsample_override: int | None = None,
    weights: list[float] | None = None,
    logit_scale_json: Path | None = None,
    save_preds: Path | None = None,
) -> dict:
    """One checkpoint, or a frozen-weight logit-mean ensemble of several (every member reads the SAME crop).

    With `save_preds`, also writes the per-point arrays behind every reported AUC (`write_preds_npz`).
    """
    device = torch.device(device_str)
    ckpts = [Path(checkpoint)] if isinstance(checkpoint, (str, Path)) else [Path(c) for c in checkpoint]
    models = []
    for ck in ckpts:
        _, head_m, side_m, stride_m, up_m, step_m, fwd_m = _load_eval_model(
            ck,
            device=device,
            base_stos_ckpt=base_stos_ckpt,
            input_upsample_override=input_upsample_override,
        )
        models.append({"name": ck.name, "head": head_m, "side": side_m, "stride": stride_m, "up_k": up_m,
                       "step": step_m, "fwd": fwd_m})
    names = [m["name"] for m in models]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate checkpoint basenames: {names}")
    default_sides = {m["side"] for m in models}
    if crop_side is None and len(default_sides) != 1:
        raise ValueError(f"ensemble members disagree on view_side {sorted(default_sides)}; pass --crop-side")
    w_model = _frozen_member_weights(names, weights, logit_scale_json)
    side = int(crop_side or default_sides.pop())
    scan = "9.366um"
    voxel_um = 9.366
    # Prize-compliance runtime assertion (physical edge <= 2.5 mm)
    check_infer_crop_edge((side, side, side), voxel_um)
    step = int(core_side or (side // 2))
    margin = (side - step) // 2
    sigma = float(side) / 8.0
    center = (side - 1) / 2.0
    syms = TTA_GROUPS[tta_group]()
    reach = min(_field_reach_phys(side, m["stride"], m["up_k"]) for m in models)
    # A flipped branch reads T(q) = (side-1) - q, so q must also be >= (side-1) - reach (= s-1 at up_k=1).
    lo = (side - 1) - reach if any(any(g.flip) for g in syms) else 0.0

    offsets = OFFSETS[scan]  # (-4, -3, -2, -1, 0, 1, 2, 3, 4)
    off_arr = np.asarray(offsets, dtype=np.float32)
    vol = _open(SCANS[scan][1], volume_cache_dir, volume_cache_max_gb)

    seg_rows: dict[str, dict[str, float | int]] = {}
    seg_preds: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.perf_counter()
    for seg in SEGMENTS:
        pts = segment_points(seg, cache_dir)
        tiles = [tuple(t) for t in DEFAULT_TILES.get(seg, [])]
        mask = pts.strict & tile_mask(pts.strict.shape, tiles)
        xyz_hw3 = pts.xyz[scan]
        nrm_hw3 = normals(xyz_hw3)
        ok = mask & np.isfinite(xyz_hw3).all(-1) & np.isfinite(nrm_hw3).all(-1)

        ys, xs = np.nonzero(ok)
        zyx_pts = xyz_hw3[ys, xs][:, [2, 1, 0]]  # (N, 3)
        nrm_zyx = nrm_hw3[ys, xs][:, [2, 1, 0]]  # (N, 3)
        ink_pts = pts.ink[ys, xs]
        n_pts = len(ys)
        q_all = zyx_pts[None] + off_arr[:, None, None] * nrm_zyx[None]  # (O, N, 3)
        q32_all = q_all.astype(np.float32)  # upstream's float32 tifxyz round trip, read by its scan-mask gate

        if mode == "blend":
            # Official step-(side/2) overlapping grid; blend every covering window with 3D Gaussian
            cells: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
            for o in range(len(offsets)):
                q = q_all[o]
                c = np.floor(q / float(step)).astype(np.int64)
                rem = q - step * c
                for dz in (-1, 0):
                    for dy in (-1, 0):
                        for dx in (-1, 0):
                            d = np.array([dz, dy, dx])
                            okp = (rem <= reach + step * d).all(axis=1) & (rem >= step * d + lo).all(axis=1)
                            for idx in np.flatnonzero(okp):
                                key = (int(c[idx, 0] + dz), int(c[idx, 1] + dy), int(c[idx, 2] + dx))
                                cells.setdefault(key, []).append((o, int(idx)))
            origins = [(step * kz, step * ky, step * kx) for kz, ky, kx in cells]
            members = [(None, np.asarray(v, dtype=np.int64)) for v in cells.values()]
            block_size = 64
            blocks, grp = np.unique(np.floor(zyx_pts / float(block_size)).astype(np.int64), axis=0, return_inverse=True)
            grp = grp.ravel()
        elif mode == "core":
            bins = np.floor(zyx_pts / float(step)).astype(np.int64)
            uniq_bins, inv = np.unique(bins, axis=0, return_inverse=True)
            inv = inv.ravel()
            origins = [
                (int(bz * step - margin), int(by * step - margin), int(bx * step - margin))
                for bz, by, bx in uniq_bins
            ]
            members = [(np.flatnonzero(inv == w), None) for w in range(len(uniq_bins))]
            block_size, blocks, grp = step, uniq_bins, inv
        else:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'blend' or 'core'")

        n_win = len(origins)
        tot_scores = np.zeros((len(offsets), n_pts), dtype=np.float64)
        tot_weights = np.zeros((len(offsets), n_pts), dtype=np.float64)

        with torch.no_grad():
            for b0 in range(0, n_win, batch_size):
                b1 = min(n_win, b0 + batch_size)
                batch_origins = origins[b0:b1]
                ct_b, valid_b = _read_windows_aligned(vol, batch_origins, side, device)

                # Accumulate (member x zero-shift TTA branch) logits; weight w_m / |G| folded in
                branch_logits = [None] * (b1 - b0)
                for mi, mdl in enumerate(models):
                    w_branch = float(w_model[mi]) / float(len(syms))
                    for sym in syms:
                        ct_g = apply_crop(ct_b, sym)
                        val_g = apply_crop(valid_b, sym)
                        with torch.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=(use_autocast and device.type in ("cuda", "mps")),
                        ):
                            field_g = mdl["fwd"](ct_g, val_g)
                        for local_k in range(b1 - b0):
                            pid, pairs = members[b0 + local_k]
                            if pairs is None:
                                if len(pid) == 0:
                                    continue
                                oo = np.repeat(np.arange(len(offsets)), len(pid))
                                ii = np.tile(pid, len(offsets))
                            else:
                                oo, ii = pairs[:, 0], pairs[:, 1]
                            loc_np = q_all[oo, ii] - np.array(batch_origins[local_k], dtype=np.float64)
                            q_t_np = forward_points(loc_np, sym, (side, side, side))
                            if mdl["up_k"] > 1:
                                q_t_np = float(mdl["up_k"]) * q_t_np + 0.5 * (float(mdl["up_k"]) - 1.0)
                            q_flat = torch.from_numpy(q_t_np.astype(np.float32)).to(device)
                            feats = sample_field(field_g[local_k].float(), q_flat, mdl["stride"])
                            lg = w_branch * ink_logits(mdl["head"], feats).float().cpu().numpy().astype(np.float64)
                            if branch_logits[local_k] is None:
                                branch_logits[local_k] = lg
                            else:
                                branch_logits[local_k] += lg

                valid_np = valid_b.cpu().numpy()  # un-transformed crop: the gate is the same for every TTA branch
                for local_k in range(b1 - b0):
                    lg_avg = branch_logits[local_k]
                    if lg_avg is None:
                        continue
                    pid, pairs = members[b0 + local_k]
                    if pairs is None:
                        oo = np.repeat(np.arange(len(offsets)), len(pid))
                        ii = np.tile(pid, len(offsets))
                        w_g = np.ones(len(lg_avg), dtype=np.float64)
                    else:
                        oo, ii = pairs[:, 0], pairs[:, 1]
                        loc_np = q_all[oo, ii] - np.array(batch_origins[local_k], dtype=np.float64)
                        w_g = np.exp(-((loc_np - center) ** 2) / (2.0 * sigma * sigma)).prod(axis=-1)
                    # Upstream infer_surface gate: drop the query unless the voxel nearest it is inside the scan mask
                    vox32 = (q32_all[oo, ii] - np.array(batch_origins[local_k], dtype=np.float64)).astype(np.float32)
                    near = np.clip(np.floor(vox32 + np.float32(0.5)), 0, side - 1).astype(np.int64)
                    seen = valid_np[local_k, near[:, 0], near[:, 1], near[:, 2]]
                    np.add.at(tot_scores, (oo[seen], ii[seen]), w_g[seen] * lg_avg[seen])
                    np.add.at(tot_weights, (oo[seen], ii[seen]), w_g[seen])

        valid_all = (tot_weights > 0).all(axis=0)
        band_scores = tot_scores[:, valid_all] / np.maximum(tot_weights[:, valid_all], 1e-30)
        ink_v = ink_pts[valid_all]
        grp_v = grp[valid_all]
        center_idx = offsets.index(0)
        pt_scores = band_scores[center_idx]
        band_max = band_scores.max(axis=0)
        bm_prob = 1.0 / (1.0 + np.exp(-np.clip(band_max, -40.0, 40.0)))

        # Between-core AUC (ranks each 64^3 block's mean score)
        n_grp = int(grp_v.max()) + 1 if len(grp_v) else 1
        g_sum = np.zeros(n_grp, dtype=np.float64)
        g_cnt = np.bincount(grp_v, minlength=n_grp)
        np.add.at(g_sum, grp_v, band_max)
        g_mean = (g_sum / np.maximum(g_cnt, 1))[grp_v]

        seg_rows[seg] = {
            "points": int(valid_all.sum()),
            "windows": int(n_win),
            "ink_fraction": round(float(ink_v.mean()), 4),
            "point_auc": round(roc_auc(pt_scores[ink_v], pt_scores[~ink_v]), 4),
            "band_max_auc": round(roc_auc(band_max[ink_v], band_max[~ink_v]), 4),
            "within_core_band_auc": round(_within_group_auc(band_max, ink_v, grp_v), 4),
            "between_core_band_auc": round(roc_auc(g_mean[ink_v], g_mean[~ink_v]), 4),
            "pos_prob_mean": round(float(bm_prob[ink_v].mean()), 4),
            "neg_prob_mean": round(float(bm_prob[~ink_v].mean()), 4),
        }
        if save_preds is not None:  # references to arrays computed above: no extra work when omitted
            seg_preds[seg] = {
                "point_logits": pt_scores,
                "band_max_logits": band_max,
                "labels": ink_v.astype(bool),
                "block_ids": grp_v.astype(np.int64),
                "mesh_yx": np.stack([ys[valid_all], xs[valid_all]], axis=1).astype(np.int64),
                "block_zyx": np.asarray(blocks, dtype=np.int64),
            }
        print(f"  [{'+'.join(names)}] {seg[:14]} ({n_win} wins, {mode}/{tta_group}): {seg_rows[seg]}", flush=True)

    mean_row = {
        k: round(float(np.mean([r[k] for r in seg_rows.values()])), 4)
        for k in ("point_auc", "band_max_auc", "within_core_band_auc", "between_core_band_auc", "pos_prob_mean", "neg_prob_mean")
    }
    single = len(models) == 1
    result = {
        "checkpoint": "+".join(str(c) for c in ckpts),
        "checkpoints": [str(c) for c in ckpts],
        "weights": [round(float(x), 6) for x in w_model],
        "update": int(models[0]["step"]) if single else [int(m["step"]) for m in models],
        "crop_side": int(side),
        "base_stride": int(models[0]["stride"]) if single else [int(m["stride"]) for m in models],
        "input_upsample": int(models[0]["up_k"]) if single else [int(m["up_k"]) for m in models],
        "mode": mode,
        "tta": tta_group,
        "scan": scan,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "segments": seg_rows,
        "mean_over_segments": mean_row,
    }
    if save_preds is not None:
        meta = {
            **result,
            "checkpoint_sha256": [_sha256(c) if c.is_file() else None for c in ckpts],
            "offsets": list(offsets),
            "block_size": int(block_size),
        }
        result["save_preds"] = str(write_preds_npz(Path(save_preds), seg_preds, meta))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Official-parity surface-sparse PHerc0841 9.366um 3D ink benchmark")
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    p.add_argument(
        "--base-stos",
        type=Path,
        default=Path(os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "models/stos/stos-25.57m-linear-fs4.pt")),
        help="Base stos checkpoint used to instantiate Lift9ArmS checkpoints",
    )
    p.add_argument("--cache-dir", type=Path, default=Path(os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "runs/lift9_eval/bench_cache")))
    p.add_argument("--volume-cache-dir", default=os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "cache/PHerc0841"))
    p.add_argument("--device", default="mps")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--crop-side", type=int, default=None, help="Override window size (e.g. 256 for ctx256; must be <= 2.5mm)")
    p.add_argument("--input-upsample", type=int, default=None, choices=(1, 2), help="Override input upsample factor")
    p.add_argument("--mode", choices=("blend", "core"), default="blend", help="'blend' matches official Gaussian-blended step-(side/2) grid")
    p.add_argument("--tta", choices=tuple(TTA_GROUPS.keys()), default="none", help="Zero-shift 3D TTA symmetry group")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ensemble", action="store_true", help="Score ONE frozen-weight logit-mean ensemble of all --checkpoints")
    p.add_argument("--weights", nargs="+", type=float, default=None, help="Frozen per-member weights (with --ensemble)")
    p.add_argument("--logit-scale-json", type=Path, default=None, help="Frozen per-member sigma from Track A val (--ensemble)")
    p.add_argument(
        "--save-preds",
        type=Path,
        default=None,
        help="Save per-segment point/band-max logits, labels and core block ids for scripts/bootstrap_compare.py: "
        "a .npz path for one run, else a directory (one <checkpoint stem>.npz per run)",
    )
    args = p.parse_args()

    runs = [args.checkpoints] if args.ensemble else args.checkpoints
    try:
        pred_paths = preds_paths(args.save_preds, runs)  # resolved before any model runs: fail fast
    except ValueError as e:
        p.error(str(e))
    results = []
    for ckpt, pred_path in zip(runs, pred_paths, strict=True):
        label = "+".join(c.name for c in ckpt) if args.ensemble else ckpt.name
        print(f"=== Evaluating {label} (mode={args.mode}, tta={args.tta}) ===", flush=True)
        res = evaluate_checkpoint_pherc0841_9um(
            ckpt,
            cache_dir=args.cache_dir,
            volume_cache_dir=args.volume_cache_dir,
            device_str=args.device,
            batch_size=args.batch_size,
            crop_side=args.crop_side,
            mode=args.mode,
            tta_group=args.tta,
            base_stos_ckpt=args.base_stos,
            input_upsample_override=args.input_upsample,
            weights=args.weights if args.ensemble else None,
            logit_scale_json=args.logit_scale_json if args.ensemble else None,
            save_preds=pred_path,
        )
        results.append(res)
        print("  MEAN:", res["mean_over_segments"], f"({res['elapsed_s']}s)", flush=True)
        if pred_path is not None:
            print(f"  preds -> {res['save_preds']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    if len(results) >= 2:
        b = results[0]["mean_over_segments"]
        for r in results[1:]:
            m = r["mean_over_segments"]
            print(
                f"\nDELTA ({Path(r['checkpoint']).name} vs {Path(results[0]['checkpoint']).name}): "
                f"point_auc={m['point_auc'] - b['point_auc']:+.4f}  "
                f"band_max_auc={m['band_max_auc'] - b['band_max_auc']:+.4f}  "
                f"within={m['within_core_band_auc'] - b['within_core_band_auc']:+.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
