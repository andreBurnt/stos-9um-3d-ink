#!/usr/bin/env python3
"""Paired spatial-block bootstrap of two PHerc0841 evaluations: is the candidate really better than the baseline?

Inputs are two `python -m linc_vesuvius.eval_pherc0841 --save-preds` files, e.g. v8a and the base `stos`. Both
models scored the same points, so the comparison is paired. Each bootstrap replicate draws, independently in each
segment, as many core 3D spatial blocks as the segment has (with replacement), and scores BOTH models on that same
resample. Whole blocks are drawn because neighbouring points along a stroke are correlated: resampling single
points treats them as independent and gives confidence intervals that are too narrow.

Fail-closed: both files must list the same segments in the same order, with the same points (mesh indices), point
counts, labels and block ids. Each file's arrays must also reproduce the AUCs its evaluator reported.

Metrics are per segment and the macro mean over segments (3 for PHerc0841). On the full sample they equal
eval_pherc0841's numbers before its 4-decimal rounding:
  point_auc, band_max_auc   Mann-Whitney AUC (ties count 1/2) of the offset-0 / band-max logit
  within_core_band_auc      band-max AUC inside each block, pooled with weight n_pos * n_neg
  between_core_band_auc     AUC of each point's block-mean band-max logit
A replicate is the pooled data set of the drawn blocks. A block drawn twice counts as two blocks.

The report gives full-sample base / cand values, delta = cand - base, the 95 % percentile bootstrap CI of the delta
[lo, hi], and the one-sided bootstrap p-value P*(delta <= 0): the fraction of replicates where the candidate is not
better. Each replicate is exact: for block multiplicities m, AUC = m^T C m / ((m . n_pos)(m . n_neg)), where
C[a, b] counts the (positive in block a, negative in block b) pairs the positive wins, ties counting 1/2.

    python scripts/bootstrap_compare.py --baseline preds/base.npz --candidate preds/v8a.npz \\
        [--n-boot 2000] [--seed 0] [--json results/v8a_vs_base_bootstrap.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PREDS_FORMAT = "linc_vesuvius.eval_pherc0841.preds/v1"  # written by linc_vesuvius.eval_pherc0841.write_preds_npz
REPORT_FORMAT = "linc_vesuvius.bootstrap_compare/v1"
METRICS = ("point_auc", "band_max_auc", "within_core_band_auc", "between_core_band_auc")
CI_LEVEL = 0.95
REPORTED_TOL = 5e-5 + 1e-9  # eval_pherc0841 rounds every AUC to 4 decimals


class CompareError(ValueError):
    """The prediction files are malformed or not comparable (fail-closed)."""


@dataclass(frozen=True)
class Segment:
    name: str
    point_logits: np.ndarray  # (N,) float64
    band_max_logits: np.ndarray  # (N,) float64
    labels: np.ndarray  # (N,) bool
    block_ids: np.ndarray  # (N,) int64
    mesh_yx: np.ndarray | None  # (N, 2) int64
    block_zyx: np.ndarray | None  # (B, 3) int64


@dataclass(frozen=True)
class Preds:
    path: Path
    meta: dict
    segments: dict[str, Segment]  # file order


# --------------------------------------------------------------------------------------------- loading


def _int_array(path: Path, key: str, a: np.ndarray, ndim: int, cols: int | None = None) -> np.ndarray:
    if not np.issubdtype(a.dtype, np.integer) or a.ndim != ndim or (cols is not None and a.shape[1] != cols):
        raise CompareError(f"{path}: {key} must be an integer array of {ndim} dims, got {a.dtype} {a.shape}")
    return a.astype(np.int64)


def load_preds(path: Path) -> Preds:
    """Load and validate one `--save-preds` file. Never unpickles."""
    path = Path(path)
    try:
        z = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as e:
        raise CompareError(f"{path}: not a readable .npz ({e})") from e
    if not isinstance(z, np.lib.npyio.NpzFile):
        raise CompareError(f"{path}: not an .npz archive")
    try:
        with z:
            meta, segs = _parse(path, z)
    except CompareError:
        raise
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:  # e.g. an object array (needs pickle)
        raise CompareError(f"{path}: unreadable array ({e})") from e
    return Preds(path=path, meta=meta, segments=segs)


def _parse(path: Path, z: np.lib.npyio.NpzFile) -> tuple[dict, dict[str, Segment]]:
    files = set(z.files)
    for key in ("segments", "meta"):
        if key not in files:
            raise CompareError(f"{path}: no '{key}' array (not an eval_pherc0841 --save-preds file)")
    try:
        meta = json.loads(z["meta"].item())
    except (TypeError, ValueError, AttributeError) as e:
        raise CompareError(f"{path}: 'meta' is not a JSON string ({e})") from e
    if not isinstance(meta, dict) or meta.get("format") != PREDS_FORMAT:
        got = meta.get("format") if isinstance(meta, dict) else type(meta).__name__
        raise CompareError(f"{path}: format {got!r}, expected {PREDS_FORMAT!r}")
    names = [str(s) for s in np.atleast_1d(z["segments"]).tolist()]
    if not names or len(set(names)) != len(names):
        raise CompareError(f"{path}: segment list {names} is empty or has duplicates")
    segs: dict[str, Segment] = {}
    for name in names:
        need = [f"{name}/{k}" for k in ("point_logits", "band_max_logits", "labels", "block_ids")]
        missing = [k for k in need if k not in files]
        if missing:
            raise CompareError(f"{path}: missing {missing}")
        pl, bm, lab, blk = (z[k] for k in need)
        binary = lab.dtype == bool or (np.issubdtype(lab.dtype, np.integer) and np.isin(lab, (0, 1)).all())
        if lab.ndim != 1 or not binary:
            raise CompareError(f"{path}: {name}/labels must be 1-D bool (or 0/1), got {lab.dtype} {lab.shape}")
        n = len(lab)
        lab = lab.astype(bool)
        for key, a in (("point_logits", pl), ("band_max_logits", bm)):
            if a.shape != (n,) or not np.issubdtype(a.dtype, np.floating) or not np.isfinite(a).all():
                raise CompareError(f"{path}: {name}/{key} must be {n} finite floats, got {a.dtype} {a.shape}")
        blk = _int_array(path, f"{name}/block_ids", blk, 1)
        if blk.shape != (n,) or (n and blk.min() < 0):
            raise CompareError(f"{path}: {name}/block_ids must be {n} non-negative ids")
        if n == 0 or lab.all() or not lab.any():
            raise CompareError(f"{path}: {name} has {int(lab.sum())} ink of {n} points; AUC needs both classes")
        yx = zyx = None
        if f"{name}/mesh_yx" in files:
            yx = _int_array(path, f"{name}/mesh_yx", z[f"{name}/mesh_yx"], 2, 2)
            if len(yx) != n:
                raise CompareError(f"{path}: {name}/mesh_yx has {len(yx)} rows for {n} points")
            if len(np.unique(yx, axis=0)) != n:
                raise CompareError(f"{path}: {name}/mesh_yx lists a point twice")
        if f"{name}/block_zyx" in files:
            zyx = _int_array(path, f"{name}/block_zyx", z[f"{name}/block_zyx"], 2, 3)
            if blk.max() >= len(zyx):
                raise CompareError(f"{path}: {name}/block_ids exceed the {len(zyx)} rows of block_zyx")
        segs[name] = Segment(name, pl.astype(np.float64), bm.astype(np.float64), lab, blk, yx, zyx)
    return meta, segs


def check_paired(base: Preds, cand: Preds) -> None:
    """Fail closed unless both files score the same points with the same labels and blocks."""
    if list(base.segments) != list(cand.segments):
        raise CompareError(f"segments differ: baseline {list(base.segments)} vs candidate {list(cand.segments)}")
    for key in ("scan", "offsets", "block_size"):
        if key in base.meta and key in cand.meta and base.meta[key] != cand.meta[key]:
            raise CompareError(f"meta {key!r} differs: baseline {base.meta[key]!r} vs candidate {cand.meta[key]!r}")
    for name, b in base.segments.items():
        c = cand.segments[name]
        if len(b.labels) != len(c.labels):
            raise CompareError(f"{name}: point counts differ (baseline {len(b.labels)}, candidate {len(c.labels)})")
        for field in ("mesh_yx", "labels", "block_ids", "block_zyx"):
            bv, cv = getattr(b, field), getattr(c, field)
            if (bv is None) != (cv is None):
                raise CompareError(f"{name}: {field} is in only one of the two files")
            if bv is not None and not np.array_equal(bv, cv):
                n_bad = int((bv != cv).reshape(len(bv), -1).any(axis=1).sum()) if bv.shape == cv.shape else "all"
                raise CompareError(f"{name}: {field} differ ({n_bad} of {len(bv)} rows)")


# --------------------------------------------------------------------------------------------- block statistics


def _pair_counts(scores: np.ndarray, labels: np.ndarray, blk: np.ndarray, n_blocks: int) -> np.ndarray:
    """C[a, b] = #{pos i in block a, neg j in block b: s_i > s_j} + 1/2 #{... s_i == s_j} (exact half-integers)."""
    c = np.zeros((n_blocks, n_blocks), dtype=np.float64)
    sp, bp = scores[labels], blk[labels]
    sn, bn = scores[~labels], blk[~labels]
    order = np.lexsort((sn, bn))  # negatives sorted by block, then score
    sn, bn = sn[order], bn[order]
    bounds = np.searchsorted(bn, np.arange(n_blocks + 1))
    for b in range(n_blocks):
        neg = sn[bounds[b] : bounds[b + 1]]
        if len(neg):
            wins2 = np.searchsorted(neg, sp, side="left") + np.searchsorted(neg, sp, side="right")
            c[:, b] = 0.5 * np.bincount(bp, weights=wins2, minlength=n_blocks)
    return c


@dataclass(frozen=True)
class _BlockStats:
    n_pos: np.ndarray  # (B,)
    n_neg: np.ndarray  # (B,)
    pooled: dict[str, np.ndarray]  # metric -> (B, B) pair counts
    within: np.ndarray  # (B,) band-max pair counts inside each block

    def aucs(self, metric: str, mult: np.ndarray) -> np.ndarray:
        """AUC of `metric` for each row of block multiplicities `mult` (R, B); NaN if a class is missing."""
        if metric == "within_core_band_auc":
            num, den = mult @ self.within, mult @ (self.n_pos * self.n_neg)
        else:
            num = np.einsum("ra,ab,rb->r", mult, self.pooled[metric], mult, optimize=True)
            den = (mult @ self.n_pos) * (mult @ self.n_neg)
        out = np.full(len(mult), np.nan)
        np.divide(num, den, out=out, where=den > 0)
        return out


def block_stats(seg: Segment, blk: np.ndarray, n_blocks: int) -> _BlockStats:
    lab, bm = seg.labels, seg.band_max_logits
    count = np.bincount(blk, minlength=n_blocks)
    block_mean = np.bincount(blk, weights=bm, minlength=n_blocks) / np.maximum(count, 1)
    c_bm = _pair_counts(bm, lab, blk, n_blocks)
    return _BlockStats(
        n_pos=np.bincount(blk[lab], minlength=n_blocks).astype(np.float64),
        n_neg=np.bincount(blk[~lab], minlength=n_blocks).astype(np.float64),
        pooled={
            "point_auc": _pair_counts(seg.point_logits, lab, blk, n_blocks),
            "band_max_auc": c_bm,
            "between_core_band_auc": _pair_counts(block_mean[blk], lab, blk, n_blocks),
        },
        within=np.diag(c_bm).copy(),
    )


def _multiplicities(rng: np.random.Generator, n_boot: int, n_blocks: int) -> np.ndarray:
    """(n_boot, n_blocks) counts of each block in n_blocks draws with replacement."""
    draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks)) + n_blocks * np.arange(n_boot)[:, None]
    return np.bincount(draws.ravel(), minlength=n_boot * n_blocks).reshape(n_boot, n_blocks).astype(np.float64)


# --------------------------------------------------------------------------------------------- bootstrap


def _summary(base_est: float, cand_est: float, base_boot: np.ndarray, cand_boot: np.ndarray) -> dict:
    q = [50.0 * (1.0 - CI_LEVEL), 50.0 * (1.0 + CI_LEVEL)]
    delta = cand_boot - base_boot
    ok = np.isfinite(delta)
    d = delta[ok]
    out = {"base": base_est, "cand": cand_est, "delta": cand_est - base_est, "n_valid": int(ok.sum())}
    if len(d) == 0:
        return {**out, "ci_lo": math.nan, "ci_hi": math.nan, "p_delta_le_0": math.nan, "se": math.nan,
                "base_ci": [math.nan, math.nan], "cand_ci": [math.nan, math.nan]}
    lo, hi = np.percentile(d, q)
    return {
        **out,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_delta_le_0": float(np.mean(d <= 0.0)),
        "se": float(np.std(d, ddof=1)) if len(d) > 1 else math.nan,
        "base_ci": [float(v) for v in np.percentile(base_boot[ok], q)],
        "cand_ci": [float(v) for v in np.percentile(cand_boot[ok], q)],
    }


def _check_reported(p: Preds, name: str, est: dict[str, float]) -> None:
    row = p.meta.get("segments", {}).get(name) if isinstance(p.meta.get("segments"), dict) else None
    if not isinstance(row, dict):
        return  # hand-built file without evaluator rows: nothing to cross-check
    n = len(p.segments[name].labels)
    if "points" in row and int(row["points"]) != n:
        raise CompareError(f"{p.path}: {name} has {n} points but its evaluator reported {row['points']}")
    for m in METRICS:
        if m in row and not abs(est[m] - float(row[m])) <= REPORTED_TOL:
            raise CompareError(f"{p.path}: {name} {m} = {est[m]:.6f} from the arrays, evaluator reported {row[m]}")


def _describe(p: Preds) -> dict:
    ckpts = p.meta.get("checkpoints") or ([p.meta["checkpoint"]] if "checkpoint" in p.meta else [])
    return {
        "file": p.path.name,  # basenames + sha256 only: no machine paths in reports
        "file_sha256": hashlib.sha256(p.path.read_bytes()).hexdigest(),
        "checkpoints": [Path(str(c)).name for c in ckpts],
        "checkpoint_sha256": p.meta.get("checkpoint_sha256"),
        **{k: p.meta[k] for k in ("mode", "tta", "crop_side", "weights", "scan") if k in p.meta},
    }


def compare(base: Preds, cand: Preds, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired spatial-block bootstrap of cand - base; returns the JSON-ready report."""
    if n_boot < 1:
        raise CompareError(f"--n-boot must be >= 1, got {n_boot}")
    check_paired(base, cand)
    rng = np.random.default_rng(seed)
    names = list(base.segments)
    est = {who: {m: np.empty(len(names)) for m in METRICS} for who in ("base", "cand")}
    boot = {who: {m: np.empty((len(names), n_boot)) for m in METRICS} for who in ("base", "cand")}
    seg_out: dict[str, dict] = {}
    for s, name in enumerate(names):
        segs = {"base": base.segments[name], "cand": cand.segments[name]}
        _, blk = np.unique(segs["base"].block_ids, return_inverse=True)
        blk = blk.ravel()
        n_blocks = int(blk.max()) + 1
        if n_blocks < 2:
            raise CompareError(f"{name}: all points are in one block; the block bootstrap needs at least 2")
        mult = _multiplicities(rng, n_boot, n_blocks)  # shared by both models: the pairing
        ones = np.ones((1, n_blocks))
        for who, preds in (("base", base), ("cand", cand)):
            stats = block_stats(segs[who], blk, n_blocks)
            for m in METRICS:
                est[who][m][s] = stats.aucs(m, ones)[0]
                boot[who][m][s] = stats.aucs(m, mult)
            _check_reported(preds, name, {m: est[who][m][s] for m in METRICS})
        lab = segs["base"].labels
        seg_out[name] = {
            "points": int(len(lab)),
            "blocks": n_blocks,
            "ink_fraction": float(lab.mean()),
            "metrics": {
                m: _summary(float(est["base"][m][s]), float(est["cand"][m][s]), boot["base"][m][s], boot["cand"][m][s])
                for m in METRICS
            },
        }
    macro = {
        m: _summary(
            float(est["base"][m].mean()), float(est["cand"][m].mean()), boot["base"][m].mean(0), boot["cand"][m].mean(0)
        )
        for m in METRICS
    }
    return {
        "format": REPORT_FORMAT,
        "baseline": _describe(base),
        "candidate": _describe(cand),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "ci_level": CI_LEVEL,
        "resampling": "paired; whole core 3D blocks drawn with replacement, independently within each segment",
        "segments": seg_out,
        "macro_mean": {"segments": len(names), "metrics": macro},
    }


# --------------------------------------------------------------------------------------------- reporting


def _fmt_p(p: float, n_valid: int) -> str:
    if not math.isfinite(p):
        return "n/a"
    return f"< {1.0 / n_valid:.4f}" if p == 0.0 else f"{p:.4f}"


def _fmt_row(scope: str, metric: str, r: dict) -> str:
    def f(v: float, sign: str = "") -> str:
        return f"{v:{sign}.4f}" if math.isfinite(v) else "n/a"

    ci = f"[{f(r['ci_lo'], '+')}, {f(r['ci_hi'], '+')}]"
    return (f"| {scope} | {metric} | {f(r['base'])} | {f(r['cand'])} | {f(r['delta'], '+')} | {ci} | "
            f"{_fmt_p(r['p_delta_le_0'], r['n_valid'])} |")


def to_markdown(report: dict) -> str:
    base, cand = report["baseline"], report["candidate"]
    segs = report["segments"]
    n_seg = report["macro_mean"]["segments"]
    pct = f"{100 * report['ci_level']:g}%"
    lines = [
        f"### Paired spatial-block bootstrap: candidate − baseline ({n_seg} segments)",
        "",
        f"- baseline: `{'+'.join(base['checkpoints']) or '?'}` ({base['file']})",
        f"- candidate: `{'+'.join(cand['checkpoints']) or '?'}` ({cand['file']})",
        f"- {sum(s['points'] for s in segs.values()):,} points in {sum(s['blocks'] for s in segs.values()):,} "
        f"core 3D blocks; n_boot {report['n_boot']}, seed {report['seed']}; blocks resampled with replacement "
        "within each segment, both models on the same resample",
        "",
        f"| scope | metric | base | cand | Δ (cand − base) | {pct} CI of Δ | p(Δ ≤ 0) |",
        "|---|---|---:|---:|---:|:---:|---:|",
    ]
    lines += [_fmt_row(f"**macro ({n_seg} seg)**", m, report["macro_mean"]["metrics"][m]) for m in METRICS]
    for name, s in segs.items():
        lines += [_fmt_row(f"{name} ({s['points']} pts, {s['blocks']} blocks)", m, s["metrics"][m]) for m in METRICS]
    dropped = {r["n_valid"] for s in [*segs.values(), report["macro_mean"]] for r in s["metrics"].values()}
    if dropped != {report["n_boot"]}:
        lines += ["", f"Note: replicates missing a class were dropped (valid replicates: {sorted(dropped)})."]
    return "\n".join(lines)


def _json_safe(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--baseline", type=Path, required=True, help="eval_pherc0841 --save-preds .npz of the baseline")
    ap.add_argument("--candidate", type=Path, required=True, help="eval_pherc0841 --save-preds .npz of the candidate")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap replicates (default 2000)")
    ap.add_argument("--seed", type=int, default=0, help="numpy Generator seed (default 0)")
    ap.add_argument("--json", type=Path, default=None, help="also write the full report as JSON")
    a = ap.parse_args(argv)
    try:
        report = compare(load_preds(a.baseline), load_preds(a.candidate), n_boot=a.n_boot, seed=a.seed)
    except CompareError as e:
        print(f"bootstrap_compare: FAIL: {e}", file=sys.stderr)
        return 2
    print(to_markdown(report))
    if a.json is not None:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
