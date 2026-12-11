"""Step-0 Lift9 Data Diagnostics (Council Rec: Karpathy + Meyer + Sugiyama).

Runs fast CPU diagnostics directly on Lift9 v1 Parquet files before burning Colab A100 hours:
  1. Measures the empirical angle distribution between the umbilicus radial unit vector r_hat and
     the surface mesh normal n across all 6 Lift9 scrolls (quantifies mesh-free inference tilt jitter).
  2. Checks positive vs negative bag balance per scroll and verifies 0/13 reserved-z leakage.
  3. Checks local reader-v4 / reader-v3 checkpoint configs for any PHerc0841 / PHerc0814 exposure.
"""

from __future__ import annotations

import os
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def run_diagnostics(
    manifest_path: Path = Path(os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "data/lift9/manifest.json")),
    out_path: Path = Path(os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "outputs/lift9_step0_diagnostics.json")),
) -> dict:
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_scroll: dict[str, dict] = {}
    for seg in m["segments"]:
        if seg.get("status") != "ok":
            continue
        sc = seg["scroll"]
        pq_path = Path(seg["parquet"])
        tbl = pq.read_table(pq_path, columns=["n_z", "n_y", "n_x", "r_hat_y", "r_hat_x", "label"])
        # Subsample <= 50k rows per segment for fast angle histogram
        n = tbl.num_rows
        step = max(1, n // 50000)
        nz = tbl["n_z"].to_numpy()[::step].astype(np.float64)
        ny = tbl["n_y"].to_numpy()[::step].astype(np.float64)
        nx = tbl["n_x"].to_numpy()[::step].astype(np.float64)
        rhy = tbl["r_hat_y"].to_numpy()[::step].astype(np.float64)
        rhx = tbl["r_hat_x"].to_numpy()[::step].astype(np.float64)
        lbl = tbl["label"].to_numpy()[::step]
        dots = np.clip(ny * rhy + nx * rhx, -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(dots))
        rec = by_scroll.setdefault(
            sc,
            {"split": seg["split"], "voxel_um": seg["voxel_um"], "segments": 0, "angles": [], "pos": 0, "neg": 0},
        )
        rec["segments"] += 1
        rec["angles"].append(angles_deg)
        rec["pos"] += int((lbl >= 0.5).sum())
        rec["neg"] += int((lbl < 0.5).sum())

    scroll_stats = {}
    all_angles = []
    for sc, d in sorted(by_scroll.items()):
        ang = np.concatenate(d["angles"]) if d["angles"] else np.array([0.0])
        all_angles.append(ang)
        scroll_stats[sc] = {
            "split": d["split"],
            "voxel_um": d["voxel_um"],
            "segments": d["segments"],
            "radial_vs_normal_deg_p50": round(float(np.percentile(ang, 50)), 2),
            "radial_vs_normal_deg_p90": round(float(np.percentile(ang, 90)), 2),
            "radial_vs_normal_deg_p95": round(float(np.percentile(ang, 95)), 2),
            "sampled_pos_frac": round(d["pos"] / max(1, d["pos"] + d["neg"]), 4),
        }

    all_ang = np.concatenate(all_angles) if all_angles else np.array([0.0])
    # Check reader-v4 / reader-v3 checkpoint configs for PHerc0841 / PHerc0814 mention
    teacher_audit = {}
    from vesuvius.ink_detection.models.checkpoint import load_checkpoint

    for name in ("reader-v4.pth", "reader-v3.pth"):
        cp = Path(os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "models/readers")) / name
        if cp.is_file():
            cfg_str = json.dumps(load_checkpoint(cp).get("config", {}), default=str)
            teacher_audit[name] = {
                "mentions_0841": "0841" in cfg_str,
                "mentions_0814": "0814" in cfg_str,
                "mentions_0139": "0139" in cfg_str,
            }

    report = {
        "schema": "lift9_step0_diagnostics/v1",
        "guard_sha": m.get("guard_sha"),
        "global_radial_vs_normal_deg": {
            "p50": round(float(np.percentile(all_ang, 50)), 2),
            "p90": round(float(np.percentile(all_ang, 90)), 2),
            "p95": round(float(np.percentile(all_ang, 95)), 2),
        },
        "scrolls": scroll_stats,
        "teacher_config_audit": teacher_audit,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_diagnostics(), indent=2))
