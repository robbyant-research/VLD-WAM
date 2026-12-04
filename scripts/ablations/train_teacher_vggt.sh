#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "${BASH_SOURCE[0]}")/../lib/train.sh" \
  --config-name train_robocasa100 \
  framework.vision_teacher.family=vggt \
  framework.vision_teacher.checkpoint=/path/to/weights/VGGT-Omega \
  ++framework.vision_teacher.separate_forward=false \
  "$@"
