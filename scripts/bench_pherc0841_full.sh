#!/usr/bin/env bash
set -euo pipefail

# Mac Studio (M5 Ultra / high-RAM Apple Silicon) Handoff Script for Track A & Track C
# Runs full-resolution PHerc0841 PR #2877 evaluation (9.366um + 2.403um, --tiles all)
# or high-batch stos / Lift9 evaluation using checkpoints trained on Colab A100.

PY="${VESUVIUS_PY:-python}"
DATA_ROOT="${VESUVIUS_DATA:-data}"
CKPT="${1:-${DATA_ROOT}/models/stos/stos-25.57m-linear-fs4.pt}"
OUT_JSON="${2:-${DATA_ROOT}/outputs/studio_bench0841_full.json}"
BATCH_SIZE="${BATCH_SIZE:-4}"

export PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.8"
export PYTORCH_MPS_LOW_WATERMARK_RATIO="0.6"

echo "=== Mac Studio Full PHerc0841 Benchmark ==="
echo "  Checkpoint: ${CKPT}"
echo "  Output:     ${OUT_JSON}"
echo "  Batch size: ${BATCH_SIZE}"

"${PY}" -m vesuvius.ink_detection.stos.surface_benchmark \
  --checkpoint "${CKPT}" \
  --scans 9.366um 2.403um \
  --tiles all \
  --batch-size "${BATCH_SIZE}" \
  --precision bfloat16 \
  --device mps \
  --cache-dir "${DATA_ROOT}/cache/bench0841" \
  --volume-cache-dir "${DATA_ROOT}/cache/vol0841" \
  --volume-cache-max-gb 80 \
  --out "${OUT_JSON}"

cat "${OUT_JSON}"
