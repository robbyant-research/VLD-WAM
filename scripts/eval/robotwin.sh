#!/usr/bin/env bash
set -eo pipefail

benchmark_name=robotwin
eval_module=evaluation.robotwin.eval_robotwin
default_port=18083
source "$(dirname "${BASH_SOURCE[0]}")/../lib/eval_common.sh" "$@"
set -- "${eval_args[@]}"

# Avoid allocating servers to shards with no selected task/condition pairs.
max_workers=$("${sim_python}" -c '
import sys
from evaluation.robotwin.eval_robotwin import parse_args
args = parse_args(sys.argv[1:])
print(len(args.tasks) * len(args.suites))
' --pretrained-path "${ckpt_path}" --output-dir . "$@")
source "${SCRIPT_DIR}/lib/eval_sharded.sh"
