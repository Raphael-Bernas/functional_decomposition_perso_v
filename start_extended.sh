#!/usr/bin/env bash
# Attach this terminal to the chosen model's DEEL job.
set -eu
case "${1:-}" in
    qwen2b) session=qwen-deletion-7h; default_gpu=0 ;;
    llama) session=llama-deletion-7h; default_gpu=1 ;;
    *) echo "Usage: $0 {qwen2b|llama} [DEEL host] [GPU index]" >&2; exit 2 ;;
esac
model=$1
host=${2:-deel16}
gpu=${3:-$default_gpu}
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo "GPU index must be a nonnegative integer" >&2; exit 2; }
repo=$(cd -- "$(dirname -- "$0")" && pwd)
rev=$(git -C "$repo" rev-parse HEAD)
command=$(python3 - "$session" "$model" "$rev" "$gpu" <<'PY'
import shlex, sys
session, model, revision, gpu = sys.argv[1:]
bootstrap = r'''
set -euo pipefail
model=$1
rev=$2
export CUDA_VISIBLE_DEVICES=$3
base="$HOME/VSC/functional_decomposition_perso_v"
work="$HOME/VSC/token_decomposition_study_results"
out="$work/runs/deletion-extended-v1/$model"
mkdir -p "$out"
exec > >(tee -a "$out/worker.log") 2>&1
echo "Preparing the extended $model study on $(hostname), GPU $CUDA_VISIBLE_DEVICES"
code="$base-deletion-$model-${rev:0:12}"
(
    flock 9
    git -C "$base" fetch origin paper-deletion-tradeoff-v1
    if [[ ! -d "$code" ]]; then
        git -C "$base" worktree add --detach "$code" "$rev"
    fi
) 9>"$work/runs/deletion-extended-v1/.checkout.lock"
[[ "$(git -C "$code" rev-parse HEAD)" == "$rev" ]]
cd "$code"
for envdir in .venv .venv-proxy; do
    if [[ -x "$base/$envdir/bin/python" && ! -e "$envdir" ]]; then
        ln -s "$base/$envdir" "$envdir"
    fi
done
if [[ ! -x .venv/bin/python || ! -x .venv-proxy/bin/python ]] ||
   ! .venv/bin/python -c 'from importlib.metadata import version; from deletion_extended_fit import fit_extended_case; from frontier_proxy import warm_proxy; assert version("shapiq") == "1.4.1" and warm_proxy() == "1.9.0"'; then
    ./setup_deletion.sh
fi
exec .venv/bin/python -u extended_deletion.py --model "$model" --work-dir "$work"
'''
print(shlex.join(['tmux','new-session','-A','-s',session,'bash','-c',bootstrap,session,model,revision,gpu]))
PY
)
exec ssh -t "$host" "$command"
