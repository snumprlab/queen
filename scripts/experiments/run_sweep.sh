#!/usr/bin/env bash
# Accuracy-vs-budget curve for one benchmark, over its grid in configs/shared/budgets.yaml.
#   bash scripts/experiments/run_sweep.sh aime25 "4,5,6,7"
set -euo pipefail
BENCH=${1:-aime25}; GPUS=${2:-0}
cd "$(dirname "$0")/../.."
BUDGETS=$(python -c "
import yaml, sys
grid = yaml.safe_load(open('queen/configs/shared/budgets.yaml'))['budgets']['$BENCH']
print(' '.join(str(b) for b in grid))")
for B in $BUDGETS; do
  echo "=== $BENCH / queen / budget $B ==="
  python scripts/dispatch.py --benchmark "$BENCH" --method queen --gpus "$GPUS" --target_size "$B"
done
