# Vendored upstream file: `surface_benchmark.py`

| field | value |
|---|---|
| upstream repository | <https://github.com/ScrollPrize/villa> |
| upstream path | `vesuvius/src/vesuvius/ink_detection/stos/surface_benchmark.py` |
| source | pull request [#2877](https://github.com/ScrollPrize/villa/pull/2877) ("ink-detection: add a held-out PHerc0841 surface benchmark for stos"), head commit `50f8c08abb7d54591c480c5f530b42198c31b09a` |
| sha256 | `0c4c0d8ad0cc96c62c5ac90625bd81306925c6956a54292ef80c003829bbffdc` |
| license | MIT, Copyright (c) 2024 Vesuvius Challenge (see [`LICENSE.villa`](../../LICENSE.villa)) |
| modifications | **none**: byte-identical to the upstream file; check with `sha256sum` |

## Why it is vendored

`linc_vesuvius.eval_pherc0841` imports the official evaluation points, tile mask, normals, normal-ray offsets
and Mann-Whitney AUC from `vesuvius.ink_detection.stos.surface_benchmark`. That module is added by PR #2877.
The PR is open, so the module is **not** in the villa commit this release pins
(`7b71d1392ce4a107cc6fe25268beae66f2ba6b33`).

Every stos module that `surface_benchmark.py` imports has the same git blob at the PR head and at the pin:
`stos/infer.py`, `stos/data.py`, `stos/model.py`, `stos/__init__.py` and `volume_io.py`. Dropping this file
into the pinned checkout therefore gives exactly the code that PR #2877 evaluates with.

## Installing it into the pinned villa checkout

The `Dockerfile` does this automatically. For a local install:

```bash
STOS="$VILLA/vesuvius/src/vesuvius/ink_detection/stos"
echo "0c4c0d8ad0cc96c62c5ac90625bd81306925c6956a54292ef80c003829bbffdc  third_party/villa/surface_benchmark.py" | sha256sum -c -
cp third_party/villa/surface_benchmark.py "$STOS/surface_benchmark.py"
```

When PR #2877 is merged, bump the villa pin to the merge commit and delete `surface_benchmark.py` here.

## `mps_float64.patch` (optional, Apple silicon only)

At the pinned commit, `stos/model.py` builds its positional encoding and default voxel spacing in float64 on
the model's device, and MPS does not support float64. This 6-line patch computes the encoding on the CPU and
moves the result to the device, and uses float32 spacing on MPS only. CPU and CUDA code paths are unchanged,
so the Docker image does not apply it. It applies cleanly to the pinned commit:

```bash
git -C "$VILLA" apply "$PWD/third_party/villa/mps_float64.patch"
```
