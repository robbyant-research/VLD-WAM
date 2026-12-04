#!/usr/bin/env bash
set -eo pipefail

benchmark_name=robocasa
eval_module=evaluation.robocasa.eval_robocasa
default_port=16083
source "$(dirname "${BASH_SOURCE[0]}")/../lib/eval_common.sh" "$@"
set -- "${eval_args[@]}"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
# Allocate one worker per selected task at most.
max_workers=$("${sim_python}" -c '
import sys
from evaluation.robocasa.eval_robocasa import parse_args
from evaluation.utils import package_directory
args = parse_args(sys.argv[1:])
package_directory("robocasa")
print(len(args.tasks))
' --pretrained-path "${ckpt_path}" "$@")
source "${SCRIPT_DIR}/lib/eval_sharded.sh"
