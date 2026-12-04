#!/usr/bin/env bash
set -euo pipefail

# Shared launcher invoked by scripts/train/ and scripts/ablations/.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export FFMPEG_THREADS=${FFMPEG_THREADS:-1}
export USE_TF=0
export WANDB_MODE=${WANDB_MODE:-online}

num_machines=${NODE_SIZE:-1}
gpus_per_node=${GPUS_PER_NODE:-8}
machine_rank=${NODE_RANK:-0}
master_port=${MASTER_PORT:-29500}

exec "${PYTHON:-python}" -m accelerate.commands.launch \
  --config_file configs/runtime/accelerate.yaml \
  --num_machines "${num_machines}" \
  --num_processes "$((num_machines * gpus_per_node))" \
  --machine_rank "${machine_rank}" \
  --main_process_ip "${MASTER_IP:-127.0.0.1}" \
  --main_process_port "${master_port}" \
  --module training.train "$@"
