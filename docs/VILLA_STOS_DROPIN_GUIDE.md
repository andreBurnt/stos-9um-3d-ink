# Drop-in 9 µm `stos` checkpoints for upstream ScrollPrize/villa

`stos_9um_v8b_ema.pt` (the primary Track A release model) and `stos_9um_v11a_ema.pt` (the alternative,
statistically tied with v8b) hold the EMA weights of our Lift9 fine-tunes of the official
`stos-25.57m-linear-fs4.pt` for ~9.4 µm CT. They are saved in the official upstream checkpoint format, so the
unmodified `vesuvius.ink_detection.stos` package loads and runs them as they are: no wrapper code, no patch and no
extra flag.

## 1. Get the files and check them

| File | Bytes | Fine-tuning updates | Exported from (sha256) |
|---|---|---|---|
| `stos_9um_v8b_ema.pt` | 102,391,873 | 3000 | `lift9_v8b_ema_release.pt` (`9b9bcec8…caf2`) |
| `stos_9um_v11a_ema.pt` | 102,391,873 | 3000 | `lift9_v11a_ema_release.pt` (`e703d85b…6ba2`) |

```text
962646990a5e993e5aa9d5e4d36f7034e1dd20b272853f6accb42a931daf1093  stos_9um_v8b_ema.pt
e6b551656d56799362a3b44fc0a6d0b6aa2c86adcca5c8fce86e5b1fc0e4153c  stos_9um_v11a_ema.pt
```

```bash
shasum -a 256 -c stos_9um_v8b_ema.pt.sha256      # Linux: sha256sum -c stos_9um_v8b_ema.pt.sha256
```

Each file contains exactly four entries:

- `teacher`: 319 float32 tensors (25,572,369 parameters). `teacher[k]` is byte-identical to `ema_model["stos." + k]`
  of the release asset.
- `update`: 3000.
- `settings`: the architecture of `stos-25.57m-linear-fs4.pt`, copied unchanged (residual net, widths 16–160,
  strided stem, field stride 4, linear ink head, view side 128).
- `provenance`: file names and sha256 digests of the source asset and the base checkpoint.

There is no optimizer, no student and no local path. The file loads with `torch.load(path, weights_only=True)`.

## 2. Run it (copy and paste)

Run these from the `vesuvius/` directory of a `ScrollPrize/villa` checkout, as in the upstream `stos` README.

**3D probability box.** This example uses the public PHerc0841 scan, whose level 0 has 9.366 µm voxels:

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.infer \
  --checkpoint stos_9um_v8b_ema.pt \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr \
  --resolution 0 \
  --bbox Z0 Y0 X0 Z1 Y1 X1 \
  --cache-dir /tmp/vc_cache/PHerc0841 \
  --out pred.ome.zarr
```

- `--out pred.npz` writes float32 `prob_DHW` instead of a uint8 OME-Zarr pyramid.
- `--output-stride 4` writes directly on the model's native stride-4 grid.

**Surface.** This samples the probabilities at the vertices of a `.tifxyz` traced on the same volume:

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.infer \
  --checkpoint stos_9um_v8b_ema.pt \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr \
  --resolution 0 \
  --tifxyz /path/to/segment.tifxyz \
  --scale 1.0 \
  --out pred.tif
```

**Large boxes within a RAM budget.** This needs ScrollPrize/villa PR #2887 ("stos: tiled inference for large boxes
within a RAM budget (--max-ram-gb)"), which was open, not merged, on 2026-12-10. Run the 3D box command with a
directory output, for example `--max-ram-gb 8 --out pred.zarr`. On a volume whose name contains `9.366um`, that branch
prints `stos: warning: the checkpoint was trained on ~2.4 um CT; ... (use the level closest to 2.4 um)`. The warning
assumes the official 2.4 µm checkpoint, so ignore it for these 9 µm checkpoints and keep `--resolution` at the ~9 µm
level.

To use `stos_9um_v11a_ema.pt` instead, change only `--checkpoint`.

## 3. Flags: what to pass and what not to

| Flag | Value | Why |
|---|---|---|
| spacing | none: `stos.infer` has no such flag | See section 4. Nothing to set. |
| `--volume` / `--resolution` | the level with ~9.4 µm voxels (level 0 of a 9.366 µm scan) | The model was fine-tuned on ~9.4–9.6 µm CT (native 9.36 µm scans, plus level-2 crops of 2.4 µm scans blurred to look like native 9 µm scans). It was benchmarked on level 0 of the 9.366 µm PHerc0841 scan. For ~2.4 µm data, use the official `stos-25.57m-linear-fs4.pt`. |
| `--scale` | the factor from tifxyz coordinates to `--resolution` voxels | Use `1.0` for a tifxyz traced on the same level, and `0.5**r` for a level-0 tifxyz read at level `r`. |
| `--weights` | `teacher` (the default) | The file has no `student`, so `--weights student` stops with an error. |
| `--precision` | default `bfloat16` on CUDA; `float32` to match the bit-exact checks | Upstream applies autocast on CUDA only. CPU always runs in fp32, and parity was proven in fp32. |
| `--step` | the default, 64 (half the view side) | Our evaluator blends with the same step and the same Gaussian window (σ = 16). |
| `--batch-size` | any (default 8) | On our CPU, batch sizes 8 and 2 gave bit-identical probabilities. |
| `--device` | `cuda` or `cpu` | Only CPU was tested here. Upstream `main` builds a float64 tensor in `stos.forward`, which Apple MPS does not support. |

Preprocessing needs no flags either. `stos.infer` and our evaluator compute the same thing:

- `valid = tile_validity(raw, 8)`: an 8×8 y/x tile counts as scanned when any of its voxels is non-zero.
- `ct = where(valid, normalize_raw_ct(raw), 0)`: uint8 / 255, uint16 / 65535.

## 4. Why there is no spacing flag

Every `stos` norm layer has a FiLM MLP that reads `log2(spacing_V)`. Spacing makes no difference here, for two
reasons.

1. Nobody passes a spacing. `stos.infer` (like `stos.train`) calls `model(ct, valid)`, so `stos.forward` uses ones,
   and every FiLM input is `log2(1) = 0`. Lift9 training and our evaluator call the same forward the same way.
2. The FiLM is constant. In both checkpoints, and in the official base, all 52 `film.2.weight` tensors are exactly
   zero. They start at zero upstream and never receive a gradient: with a zero input and the zero-initialised
   `film.0.bias`, the hidden layer is `GELU(0) = 0`. Each FiLM output is therefore the constant `film.2.bias`.
   Calling the model from Python with any positive finite `spacing_V` gives bit-identical outputs (tested: 2.399,
   3.904 and 9.366). A spacing of 0, a negative spacing or infinity gives NaN, so never pass one.

The manifest records this as `"spacing_film": {"mlps": 52, "film2_weight_all_zero": true}`.

## 5. What was verified (CPU, fp32)

We tested against unmodified upstream: `ScrollPrize/villa` `main` at `7b71d13` (2026-12-08). Every upstream module we
used matches that commit (for example, `stos/model.py` has git blob `b4ceee3e`).

The reference is our scoreboard loader (`eval_pherc0841._load_eval_model`, which runs `Lift9ArmS.forward_field` and
the `stos.ink` head) on the release assets. Against it, both files give **max |diff| = 0.0** for:

- the field, the dense logits, `Lift9ArmS.forward` and 4096 sampled point logits, on a 128³ cube with masked tiles;
- upstream `infer_bbox` (output stride 1 and 4) and `infer_surface`;
- the unmodified CLI `python -m vesuvius.ink_detection.stos.infer`:
  - `--bbox` at output stride 1 and 4, and `--tifxyz`;
  - default flags on a raw zarr, and a compressed OME-Zarr input read through `vc_reader` (the path remote volumes take);
  - OME-Zarr output: 0 uint8 voxels differ;
- PR #2887 (head `c59912f8`) with `--max-ram-gb`: 0 uint8 voxels differ at output stride 1 and 4.

Not tested here: CUDA (bf16 or fp32), voxel sizes other than ~9.4 µm, and real scroll data through `stos.infer`.
The checks above used synthetic CT. The PHerc0841 benchmark numbers come from our evaluator (`eval_pherc0841`, run on
Apple MPS in bf16). These checks prove that the evaluator runs the identical network with identical preprocessing.
They do not re-run the benchmark through `stos.infer`.

## 6. From Python

```python
from vesuvius.ink_detection.stos.model import load_checkpoint

model, ckpt = load_checkpoint("stos_9um_v8b_ema.pt")  # weights="teacher", strict state-dict load
model.eval()
field = model(ct, valid)  # ct: float (V, D, H, W), sides multiples of 32; valid: bool, same shape
```

`stos.grow --checkpoint` and `stos.train --init-from` load checkpoints through the same `load_checkpoint`. We did not
run them separately.

For maintainers: `scripts/export_villa_stos_checkpoint.py --verify stos_9um_v8b_ema.pt` re-checks the file against its
manifest and sidecar, loads it through upstream and runs a forward pass. `--cli-check` adds the upstream CLI. Adding
`--src lift9_v8b_ema_release.pt --base-stos stos-25.57m-linear-fs4.pt` re-runs the full parity gate.
