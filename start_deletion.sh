#!/usr/bin/env bash
# Start one foreground supervisor in its own detached tmux session on this host.
set -eu
case "${1:-}" in qwen2b|llama|gemma-base) ;; *) echo "Usage: $0 {qwen2b|llama|gemma-base} [GPU index]" >&2; exit 2 ;; esac
model=$1
gpu=${2:-0}
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo "GPU index must be a nonnegative integer" >&2; exit 2; }
repo=$(cd -- "$(dirname -- "$0")" && pwd)
results=${DELETION_WORK_DIR:-"$(dirname -- "$repo")/token_decomposition_study_results"}
mkdir -p "$results/runs/deletion-tradeoff-v1/$model"
results=$(cd -- "$results" && pwd)
name="deletion-$model"
if tmux has-session -t "=$name" 2>/dev/null; then
    echo "$name already exists. Use tmux attach -t $name to inspect it." >&2
    exit 1
fi
log="$results/runs/deletion-tradeoff-v1/$model/worker.log"
tmux new-session -d -s "$name" -c "$repo" bash -c '
    export CUDA_VISIBLE_DEVICES="$1"
    shift
    log=$1
    shift
    exec "$@" >>"$log" 2>&1
' _ "$gpu" "$log" "$repo/.venv/bin/python" -u "$repo/launch_deletion.py" "$model" --work-dir "$results"
echo "Started $name on GPU $gpu. Log: $log"
