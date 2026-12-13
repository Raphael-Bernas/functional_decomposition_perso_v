#!/usr/bin/env bash
# From the Mac, start or attach to a DEEL run matched to Qwen's completed panel.
set -eu
case "${1:-}" in
    llama) model=llama; default_gpu=1 ;;
    gemma|gemma-base) model=gemma-base; default_gpu=0 ;;
    *) echo "Usage: $0 {llama|gemma-base} [DEEL host] [GPU index]" >&2; exit 2 ;;
esac
host=${2:-deel16}
gpu=${3:-$default_gpu}
[[ $# -le 3 && "$gpu" =~ ^[0-9]+$ ]] || { echo "Expected a host and a nonnegative GPU index." >&2; exit 2; }
repo=$(cd -- "$(dirname -- "$0")" && pwd)
revision=$(git -C "$repo" rev-parse HEAD)
command=$(python3 - "$model" "$revision" "$gpu" <<'PY'
import shlex
import sys

model, revision, gpu = sys.argv[1:]
session = model + '-deletion-matched'
bootstrap = r'''
set -euo pipefail
model=$1
revision=$2
export CUDA_VISIBLE_DEVICES=$3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
base="$HOME/VSC/functional_decomposition_perso_v"
work="$HOME/VSC/token_decomposition_study_results"
out="$work/runs/deletion-matched-v1/$model"
mkdir -p "$out"
(
set -e
echo "Preparing $model on $(hostname), GPU $CUDA_VISIBLE_DEVICES, revision $revision"
code="$base-matched-$model-${revision:0:12}"
(
    flock 9
    git -C "$base" fetch origin paper-deletion-tradeoff-v1
    if [[ ! -d "$code" ]]; then
        git -C "$base" worktree add --detach "$code" "$revision"
    fi
) 9>"$work/runs/deletion-matched-v1/.checkout.lock"
[[ "$(git -C "$code" rev-parse HEAD)" == "$revision" ]]
cd "$code"
for envdir in .venv .venv-proxy; do
    if [[ ! -x "$base/$envdir/bin/python" ]]; then
        echo "Cannot find Qwen's estimator environment at $base/$envdir. Use the same shared study checkout as Qwen." >&2
        exit 1
    fi
    if [[ ! -e "$envdir" ]]; then
        ln -s "$base/$envdir" "$envdir"
    fi
    if [[ ! "$envdir" -ef "$base/$envdir" ]]; then
        echo "The matched checkout points to a different $envdir than Qwen at $base." >&2
        exit 1
    fi
done
if ! .venv/bin/python -c 'from importlib.metadata import version; from deletion_extended_fit import fit_extended_case; from frontier_proxy import warm_proxy; assert version("shapiq") == "1.4.1" and warm_proxy() == "1.9.0"'; then
    echo "Qwen's estimator environments failed verification. Check shapiq 1.4.1 in .venv and 1.9.0 in .venv-proxy in $base." >&2
    exit 1
fi
exec .venv/bin/python -u matched_deletion.py --model "$model" --work-dir "$work"
) 2>&1 | tee -a "$out/worker.log"
'''
print(shlex.join(['tmux', 'new-session', '-A', '-s', session, 'bash', '-c', bootstrap,
                  session, model, revision, gpu]))
PY
)
exec ssh -t "$host" "$command"
