#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "${BASH_SOURCE[0]}")/../lib/train.sh" \
  --config-name train_robocasa100 \
  model=denoise \
  "$@"
