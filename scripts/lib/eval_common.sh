#!/usr/bin/env bash
# Sourced by scripts/eval/*.sh for shared argument and environment setup.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    echo "Usage: bash scripts/eval/${benchmark_name}.sh checkpoint.pt [num_gpus] [eval options]"
    echo "Environment: MODEL_PYTHON, SIM_PYTHON, CUDA_VISIBLE_DEVICES, RENDER_GPU, BASE_PORT, CHECKPOINT_PATH_MAP"
    echo "Benchmark options: ${SIM_PYTHON:-python} -m ${eval_module} --help"
}
if (( $# == 0 )); then usage; exit 2; fi
for arg in "$@"; do
    case "${arg}" in --help|-h) usage; exit 0 ;; esac
done
ckpt_path=$1
[[ -f "${ckpt_path}" && "${ckpt_path}" == *.pt ]] || {
    echo "Checkpoint must be an existing .pt file: ${ckpt_path}" >&2; exit 2;
}
ckpt_path="$(cd "$(dirname "${ckpt_path}")" && pwd)/$(basename "${ckpt_path}")"
run_dir=$(dirname "$(dirname "${ckpt_path}")")
run_name=$(basename "${run_dir}")
for sidecar in config.yaml dataset_statistics.json; do
    [[ -f "${run_dir}/${sidecar}" ]] || {
        echo "Missing checkpoint sidecar: ${run_dir}/${sidecar}" >&2; exit 2;
    }
done
shift
num_gpus=""
if (( $# > 0 )) && [[ "$1" != --* ]]; then
    num_gpus=$1
    shift
    [[ "${num_gpus}" =~ ^[1-9][0-9]*$ ]] || {
        echo "num_gpus must be a positive integer" >&2; exit 2;
    }
fi
eval_args=("$@")
# These options belong to the launcher, so reject them before simulator preflight.
for arg in "$@"; do
    case "${arg}" in
        --output-dir|--output-dir=*|--benchmark|--benchmark=*|--num-shards|--num-shards=*|--shard-index|--shard-index=*|--summarize-only|--progress-only|--list-only|--host|--host=*|--port|--port=*|--pretrained-path|--pretrained-path=*)
            echo "Use the Python entry point for ${arg}" >&2; exit 2 ;;
    esac
done
base_port=${BASE_PORT:-${default_port}}
if [[ ! "${base_port}" =~ ^[1-9][0-9]*$ ]] || (( base_port > 65535 )); then
    echo "BASE_PORT must be in 1..65535" >&2; exit 2
fi
if [[ -n "${RENDER_GPU:-}" && ! "${RENDER_GPU}" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "RENDER_GPU must be a numeric physical GPU ID" >&2; exit 2
fi
model_python=${MODEL_PYTHON:-python}
sim_python=${SIM_PYTHON:-python}
for interpreter in "${model_python}" "${sim_python}"; do
    command -v "${interpreter}" >/dev/null || {
        echo "Python interpreter not found: ${interpreter}" >&2; exit 2;
    }
done
cd "${REPO_ROOT}"

gpu_list=${CUDA_VISIBLE_DEVICES:-}
if [[ -z "${gpu_list}" ]]; then
    gpu_list=$(nvidia-smi --query-gpu=index --format=csv,noheader) || {
        echo "Set CUDA_VISIBLE_DEVICES or make nvidia-smi available" >&2; exit 2;
    }
    gpu_list=${gpu_list//$'\n'/,}
fi
gpu_list=${gpu_list//[[:space:]]/}
[[ "${gpu_list}" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || {
    echo "Use comma-separated numeric GPU IDs in CUDA_VISIBLE_DEVICES" >&2; exit 2;
}
IFS=',' read -r -a available_gpus <<< "${gpu_list}"
model_gpu_ids=()
env_gpu_ids=()
seen_gpus=,
for gpu in "${available_gpus[@]}"; do
    if [[ "${seen_gpus}" == *",${gpu},"* ]]; then
        echo "Duplicate GPU ID in CUDA_VISIBLE_DEVICES: ${gpu}" >&2; exit 2
    fi
    seen_gpus+="${gpu},"
    [[ "${gpu}" == "${RENDER_GPU:-}" ]] && continue
    model_gpu_ids+=("${gpu}")
    env_gpu_ids+=("${RENDER_GPU:-${gpu}}")
done
num_workers=${num_gpus:-${#model_gpu_ids[@]}}
if (( num_workers < 1 || num_workers > ${#model_gpu_ids[@]} )); then
    echo "Requested ${num_workers} inference GPUs; ${#model_gpu_ids[@]} available after reserving RENDER_GPU" >&2
    exit 2
fi
eval_module_args=()
server_args=()
if [[ -n "${CHECKPOINT_PATH_MAP:-}" ]]; then
    server_args+=(--path-map "${CHECKPOINT_PATH_MAP}")
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
