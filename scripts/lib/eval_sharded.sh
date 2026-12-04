#!/usr/bin/env bash
# Sourced by the sharded launchers; each worker owns a policy server and simulator shard.
[[ "${max_workers}" =~ ^[1-9][0-9]*$ ]] || {
    echo "Simulator preflight must return a positive worker limit: ${max_workers}" >&2; exit 2;
}
(( num_workers <= max_workers )) || num_workers=${max_workers}
if (( base_port + num_workers - 1 > 65535 )); then
    echo "BASE_PORT must give all workers valid ports in 1..65535" >&2
    exit 2
fi
output_dir="results/${run_name}/${benchmark_name}"
mkdir -p "${output_dir}"

workers=()
progress_pid=""
stop_progress() {
    if [[ -n "${progress_pid}" ]]; then
        kill "${progress_pid}" 2>/dev/null || true
        wait "${progress_pid}" || status=1
        progress_pid=""
    fi
}
# This derived snapshot must describe this invocation, not an earlier run.
rm -f "${output_dir}/summary.json" || exit 1
# Clear the shared log once, before any server writers start.
: > "${output_dir}/server.log" || exit 1
cleanup() {
    local exit_status=$?
    trap - EXIT INT TERM
    for pid in "${workers[@]}"; do kill "${pid}" 2>/dev/null || true; done
    for pid in "${workers[@]}"; do wait "${pid}" 2>/dev/null || true; done
    stop_progress
    if (( exit_status != 0 )); then
        rm -f "${output_dir}/summary.json"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_worker() {
    worker=$1
    shift
    model_gpu=${model_gpu_ids[$worker]}
    env_gpu=${env_gpu_ids[$worker]}
    port=$((base_port + worker))
    server_pid=""
    eval_pid=""
    cleanup_worker() {
        trap - EXIT INT TERM
        if [[ -n "${eval_pid}" ]]; then kill "${eval_pid}" 2>/dev/null || true; fi
        if [[ -n "${server_pid}" ]]; then kill "${server_pid}" 2>/dev/null || true; fi
        if [[ -n "${eval_pid}" ]]; then wait "${eval_pid}" 2>/dev/null || true; fi
        if [[ -n "${server_pid}" ]]; then wait "${server_pid}" 2>/dev/null || true; fi
    }
    trap cleanup_worker EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    CUDA_VISIBLE_DEVICES="${model_gpu}" "${model_python}" -m evaluation.server.server \
        --ckpt_path "${ckpt_path}" --port "${port}" --use_bf16 --cuda 0 \
        "${server_args[@]}" > >("${model_python}" -m evaluation.server.server \
            --forward-log "${output_dir}/server.log" --log-prefix "[server ${worker}] ") 2>&1 &
    server_pid=$!
    # CUDA is remapped; MuJoCo/EGL also receives its physical renderer ID.
    CUDA_VISIBLE_DEVICES="${env_gpu}" MUJOCO_EGL_DEVICE_ID="${env_gpu}" \
        "${sim_python}" -m "${eval_module}" "${eval_module_args[@]}" \
        --pretrained-path "${ckpt_path}" --port "${port}" --output-dir "${output_dir}" \
        --num-shards "${num_workers}" --shard-index "${worker}" "$@" \
        &
    eval_pid=$!
    while kill -0 "${eval_pid}" 2>/dev/null; do
        if ! kill -0 "${server_pid}" 2>/dev/null; then
            echo "Policy server ${worker} exited; see ${output_dir}/server.log" >&2
            exit 1
        fi
        sleep 0.1
    done
    worker_status=0
    wait "${eval_pid}" || worker_status=$?
    eval_pid=""
    # A server can exit between the last poll and the evaluator finishing.
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        echo "Policy server ${worker} exited; see ${output_dir}/server.log" >&2
        worker_status=1
    fi
    cleanup_worker
    if (( worker_status != 0 )); then
        echo "Eval worker ${worker} failed; see task eval.log files under ${output_dir}; startup errors are printed above" >&2
    fi
    return "${worker_status}"
}

echo "${benchmark_name} eval: ${num_workers} workers; logs and results: ${output_dir}"
"${sim_python}" -m "${eval_module}" "${eval_module_args[@]}" --pretrained-path "${ckpt_path}" \
    --output-dir "${output_dir}" --progress-only "$@" &
progress_pid=$!
for (( worker=0; worker<num_workers; worker++ )); do
    run_worker "${worker}" "$@" &
    workers+=("$!")
done
status=0
for pid in "${workers[@]}"; do wait "${pid}" || status=1; done
workers=()
stop_progress
# Publish the terminal summary after all workers succeed.
# Per-task episode records and eval.log remain available for diagnosis and resume.
if (( status == 0 )); then
    "${sim_python}" -m "${eval_module}" "${eval_module_args[@]}" --pretrained-path "${ckpt_path}" \
        --output-dir "${output_dir}" --summarize-only "$@" || status=1
fi
# Report this benchmark only after its validated summary was published.
if (( status == 0 )); then
    "${sim_python}" evaluation/report_metrics.py "${output_dir}" || status=1
fi
exit "${status}"
