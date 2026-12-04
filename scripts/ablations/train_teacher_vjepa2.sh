#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "${BASH_SOURCE[0]}")/../lib/train.sh" \
  --config-name train_robocasa100 \
  framework.vision_teacher.family=vjepa2 \
  framework.vision_teacher.checkpoint=/path/to/weights/vjepa2-vitl-fpc64-256 \
  ++framework.vision_teacher.separate_forward=true \
  "$@"
