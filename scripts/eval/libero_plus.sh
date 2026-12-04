#!/usr/bin/env bash
set -eo pipefail

benchmark_name=libero_plus
eval_module=evaluation.libero.eval_libero
default_port=14082
source "$(dirname "${BASH_SOURCE[0]}")/../lib/eval_common.sh" "$@"
set -- "${eval_args[@]}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

eval_module_args=(--benchmark "${benchmark_name}")
# Shard whole categories; cap workers at the number of selected categories.
max_workers=$("${sim_python}" -c '
import sys
from evaluation.libero.eval_libero import count_groups, parse_args
print(count_groups(parse_args(sys.argv[1:])))
' --pretrained-path "${ckpt_path}" "$@" "${eval_module_args[@]}")
source "${SCRIPT_DIR}/lib/eval_sharded.sh"
