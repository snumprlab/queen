#!/usr/bin/env bash
# One benchmark / method / budget on a single GPU.
#   bash scripts/experiments/run_one.sh aime25 queen 2048 7
set -euo pipefail
BENCH=${1:-aime25}; METHOD=${2:-queen}; BUDGET=${3:-2048}; GPU=${4:-0}
cd "$(dirname "$0")/../.."
CUDA_VISIBLE_DEVICES="$GPU" python scripts/run.py \
    --benchmark "$BENCH" --method "$METHOD" --target_size "$BUDGET" --device cuda:0
