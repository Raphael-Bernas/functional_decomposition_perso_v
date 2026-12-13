#!/usr/bin/env bash
# From the Mac, attach to a detached-on-disconnect tmux job on the chosen DEEL host.
set -eu
host=${1:-deel16}
gpu=${2:-0}
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo "GPU index must be a nonnegative integer" >&2; exit 2; }
repo=$(cd -- "$(dirname -- "$0")" && pwd)
rev=$(git -C "$repo" rev-parse HEAD)
command=$(python3 - "$rev" "$gpu" <<'PY'
import shlex, sys
bootstrap = r'''
set -euo pipefail
rev=$1
export CUDA_VISIBLE_DEVICES=$2
base="$HOME/VSC/functional_decomposition_perso_v"
work="$HOME/VSC/token_decomposition_study_results"
out="$work/runs/deletion-extended-v1/qwen2b"
mkdir -p "$out"
exec > >(tee -a "$out/worker.log") 2>&1
echo "Preparing the extended Qwen study on $(hostname), GPU $CUDA_VISIBLE_DEVICES"
git -C "$base" fetch origin paper-deletion-tradeoff-v1
code="$base-deletion-${rev:0:12}"
if [[ ! -d "$code" ]]; then
    git -C "$base" worktree add --detach "$code" "$rev"
fi
[[ "$(git -C "$code" rev-parse HEAD)" == "$rev" ]]
cd "$code"
for envdir in .venv .venv-proxy; do
    if [[ -x "$base/$envdir/bin/python" && ! -e "$envdir" ]]; then
        ln -s "$base/$envdir" "$envdir"
    fi
done
./setup_deletion.sh
.venv/bin/python -u extended_deletion.py --work-dir "$work"
'''
print(shlex.join(['tmux','new-session','-A','-s','qwen-deletion-7h','bash','-c',bootstrap,'qwen-deletion',*sys.argv[1:]]))
PY
)
exec ssh -t "$host" "$command"
