#!/usr/bin/env bash
set -eo pipefail

benchmark_name=simpler
eval_module=evaluation.simpler.eval_simpler
default_port=17083
source "$(dirname "${BASH_SOURCE[0]}")/../lib/eval_common.sh" "$@"
set -- "${eval_args[@]}"

export DISPLAY=""
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export SVULKAN2_CPU_COPY=1
export SVULKAN2_DISABLE_DENOISER=1
# Avoid allocating servers to shards with no selected tasks.
max_workers=$("${sim_python}" -c '
import sys
from evaluation.simpler.eval_simpler import parse_args, simulator_root
from evaluation.simpler.protocol import variants
args = parse_args(sys.argv[1:])
simulator_root()
print(len({v.task for v in variants(args.suites)}))
' --pretrained-path "${ckpt_path}" "$@")
source "${SCRIPT_DIR}/lib/eval_sharded.sh"
