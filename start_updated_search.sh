#!/usr/bin/env bash
# Replay both new searches for both cohorts and all models under one tmux session.
set -euo pipefail
host=${1:-deel16}
workers=${2:-2}
[[ $# -le 2 && "$host" != -* && "$workers" =~ ^[1-9][0-9]*$ ]] || { echo "Usage: $0 [DEEL host] [CPU workers]" >&2; exit 2; }
repo=$(cd -- "$(dirname -- "$0")" && pwd)
revision=$(git -C "$repo" rev-parse HEAD)
command=$(python3 - "$revision" "$workers" <<'PY'
import shlex
import sys
bootstrap = r'''
set -euo pipefail
revision=$1
workers=$2
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
base="$HOME/VSC/functional_decomposition_perso_v"
work="$HOME/VSC/token_decomposition_study_results"
out="$work/runs/deletion-updated-search-v1"
mkdir -p "$out"
(
set -e
printf '\nStarting updated search on %s, revision %s\n' "$(hostname)" "$revision"
code="$base-updated-search-${revision:0:12}"
(
  flock 9
  git -C "$base" fetch origin paper-deletion-tradeoff-v1
  if [[ ! -d "$code" ]]; then git -C "$base" worktree add --detach "$code" "$revision"; fi
  [[ "$(git -C "$code" rev-parse HEAD)" == "$revision" ]]
) 9>"$out/.checkout.lock"
cd "$code"
exec "$base/.venv/bin/python" -u updated_search_study.py --work-dir "$work" --workers "$workers"
) 2>&1 | tee -a "$out/worker.log"
'''
session = 'deletion-updated-search'
print(shlex.join(['tmux','new-session','-A','-s',session,'bash','-c',bootstrap,session,*sys.argv[1:]]))
print(r'''tmux_status=$?
if ! tmux has-session -t '=deletion-updated-search' 2>/dev/null; then
    log="$HOME/VSC/token_decomposition_study_results/runs/deletion-updated-search-v1/worker.log"
    if [ -r "$log" ]; then tail -n 10 "$log"; fi
fi
exit "$tmux_status"''')
PY
)
exec ssh -t "$host" "$command"
