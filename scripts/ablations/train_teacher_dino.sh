#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "${BASH_SOURCE[0]}")/../lib/train.sh" \
  --config-name train_robocasa100 \
  framework.vision_teacher.family=dino \
  framework.vision_teacher.checkpoint=/path/to/weights/dinov3-vitl16-pretrain-lvd1689m \
  "$@"
