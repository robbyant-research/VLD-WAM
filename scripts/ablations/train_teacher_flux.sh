#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "${BASH_SOURCE[0]}")/../lib/train.sh" \
  --config-name train_robocasa100 \
  framework.vision_teacher.family=flux \
  framework.vision_teacher.checkpoint=/path/to/weights/FLUX.2-klein-base-4B \
  "$@"
