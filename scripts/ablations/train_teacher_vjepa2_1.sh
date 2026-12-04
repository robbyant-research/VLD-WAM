#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "${BASH_SOURCE[0]}")/../lib/train.sh" \
  --config-name train_robocasa100 \
  framework.vision_teacher.family=vjepa2_1 \
  framework.vision_teacher.checkpoint=/path/to/weights/vjepa2_1_vitl_dist_vitG_384 \
  ++framework.vision_teacher.separate_forward=true \
  "$@"
