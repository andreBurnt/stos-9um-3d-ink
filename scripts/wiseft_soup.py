#!/usr/bin/env python3
"""Create WiSE-FT weight-space soups (alpha * fine_tuned + (1 - alpha) * base_stos)
as single 25.57M official `stos` checkpoints and optionally benchmark on PHerc0841 (9.366 um).

Example:
  PYTHONPATH=.:$VILLA/vesuvius/src \
    python scripts/wiseft_soup.py \
      --base $VESUVIUS_DATA/models/stos/stos-25.57m-linear-fs4.pt \
      --ft $VESUVIUS_DATA/runs/lift9_eval/best_v4.pt \
      --alphas 0.35 0.50 0.65 \
      --out-dir $VESUVIUS_DATA/runs/lift9_eval/v4_soups \
      --eval
"""
from __future__ import annotations

import os
import argparse
import json
from pathlib import Path

import torch


def extract_stos_state(ckpt: dict) -> tuple[dict[str, torch.Tensor], int]:
    """Support both Lift9ArmS checkpoints (`model` with `stos.` prefix) and native stos checkpoints (`teacher`)."""
    if "teacher" in ckpt:
        return {k.removeprefix("_orig_mod."): v for k, v in ckpt["teacher"].items()}, int(ckpt.get("update", 0))
    raw = ckpt.get("ema_model") or ckpt.get("model")
    if raw is None:
        raise ValueError(f"Unsupported checkpoint keys: {list(ckpt.keys())}")
    sd = {k.removeprefix("stos."): v for k, v in raw.items() if k.startswith("stos.")}
    return sd, int(ckpt.get("step", 0))


def main() -> None:
    p = argparse.ArgumentParser(description="Build & evaluate WiSE-FT weight-space soups for Lift9 + stos")
    p.add_argument("--base", type=Path, required=True, help="Pretrained stos-25.57m-linear-fs4.pt")
    p.add_argument("--ft", type=Path, required=True, help="Fine-tuned Lift9 best.pt / latest.pt")
    p.add_argument("--alphas", nargs="+", type=float, default=[0.35, 0.50, 0.65])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--eval", action="store_true", help="Run official PHerc0841 9.366um benchmark on every soup")
    p.add_argument("--mode", choices=("blend", "core"), default="blend")
    p.add_argument("--tta", default="none")
    p.add_argument("--crop-side", type=int, default=None)
    p.add_argument("--device", default="mps")
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()

    base_ckpt = torch.load(args.base, map_location="cpu", weights_only=False)
    ft_ckpt = torch.load(args.ft, map_location="cpu", weights_only=False)
    base_sd, _ = extract_stos_state(base_ckpt)
    ft_sd, ft_step = extract_stos_state(ft_ckpt)
    if set(base_sd.keys()) != set(ft_sd.keys()):
        raise ValueError(f"State-dict key mismatch: {len(set(base_sd) ^ set(ft_sd))} differing keys")

    raw_ft = ft_ckpt.get("ema_model") or ft_ckpt.get("model") or {}
    refiner_sd = {k: v for k, v in raw_ft.items() if k.startswith("refiner.")}
    has_refiner = bool(refiner_sd)
    up_k = max(1, int(ft_ckpt.get("input_upsample", 1)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    soup_paths: list[Path] = []
    for alpha in args.alphas:
        sd = {
            k: ((1.0 - alpha) * base_sd[k].float() + alpha * ft_sd[k].float()).to(base_sd[k].dtype)
            for k in base_sd
        }
        if has_refiner:
            # Preserve trained internal refiner features/GroupNorm and linearly scale zero-init residual proj by alpha
            full_sd = {f"stos.{k}": v for k, v in sd.items()}
            for rk, rv in refiner_sd.items():
                if rk in ("refiner.proj.weight", "refiner.proj.bias"):
                    full_sd[rk] = (alpha * rv.float()).to(rv.dtype)
                else:
                    full_sd[rk] = rv.clone()
            tag = f"wiseft_a{int(round(alpha * 100)):02d}_step{ft_step}_s2refiner.pt"
            out_p = args.out_dir / tag
            torch.save(
                {
                    "model": full_sd,
                    "step": ft_step,
                    "output_stride": 2,
                    "input_upsample": up_k,
                    "use_stride2_refiner": True,
                    "use_geometry": False,
                    "settings": base_ckpt["settings"],
                },
                out_p,
            )
        else:
            suffix = f"_up{up_k}_stos.pt" if up_k > 1 else "_stos.pt"
            tag = f"wiseft_a{int(round(alpha * 100)):02d}_step{ft_step}{suffix}"
            out_p = args.out_dir / tag
            torch.save(
                {"teacher": sd, "update": ft_step, "input_upsample": up_k, "settings": base_ckpt["settings"]},
                out_p,
            )
        print(f"Wrote {out_p} (alpha={alpha:.2f}, step={ft_step}, stride2={has_refiner}, up={up_k})", flush=True)
        soup_paths.append(out_p)

    if args.eval:
        from linc_vesuvius.eval_pherc0841 import evaluate_checkpoint_pherc0841_9um

        results = []
        for sp in soup_paths:
            print(f"\n=== Evaluating {sp.name} on PHerc0841 9.366um ({args.mode}/{args.tta}) ===", flush=True)
            res = evaluate_checkpoint_pherc0841_9um(
                sp,
                cache_dir=Path(os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "runs/lift9_eval/bench_cache")),
                volume_cache_dir=os.path.join(os.environ.get("VESUVIUS_DATA", "data"), "cache/PHerc0841"),
                device_str=args.device,
                batch_size=args.batch_size,
                crop_side=args.crop_side,
                mode=args.mode,
                tta_group=args.tta,
            )
            results.append(res)
            print("  MEAN:", res["mean_over_segments"], f"({res['elapsed_s']}s)", flush=True)
        summary_p = args.out_dir / "pherc0841_soups_summary.json"
        summary_p.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark summary -> {summary_p}", flush=True)


if __name__ == "__main__":
    main()
