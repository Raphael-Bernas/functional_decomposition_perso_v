#!/usr/bin/env bash
# Launch all three models on one selected remote GPU, using the existing DEEL environments.
set -euo pipefail
host=${1:-deel16}
gpu=${2:-0}
[[ $# -le 2 && "$gpu" =~ ^[0-9]+$ ]] || { echo "Usage: $0 [DEEL host] [GPU index]" >&2; exit 2; }
repo=$(cd -- "$(dirname -- "$0")" && pwd)
revision=$(git -C "$repo" rev-parse HEAD)
command=$(python3 - "$revision" "$gpu" <<'PY'
import shlex
import sys
bootstrap = r'''
set -euo pipefail
revision=$1
export CUDA_VISIBLE_DEVICES=$2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
base="$HOME/VSC/functional_decomposition_perso_v"
work="$HOME/VSC/token_decomposition_study_results"
out="$work/runs/deletion-replication-v1"
mkdir -p "$out"
(
set -e
code="$base-replication-${revision:0:12}"
(
  flock 9
  git -C "$base" fetch origin paper-deletion-tradeoff-v1
  if [[ ! -d "$code" ]]; then git -C "$base" worktree add --detach "$code" "$revision"; fi
  [[ "$(git -C "$code" rev-parse HEAD)" == "$revision" ]]
  for envdir in .venv .venv-proxy; do
    [[ -x "$base/$envdir/bin/python" ]] || { echo "Missing estimator environment: $base/$envdir"; exit 1; }
    if [[ ! -e "$code/$envdir" ]]; then ln -s "$base/$envdir" "$code/$envdir"; fi
    [[ "$code/$envdir" -ef "$base/$envdir" ]]
  done
) 9>"$out/.checkout.lock"
cd "$code"
echo "Starting the three-model replication on $(hostname), GPU $CUDA_VISIBLE_DEVICES, revision $revision"
exec .venv/bin/python -u replication_study.py --work-dir "$work"
) 2>&1 | tee -a "$out/worker.log"
'''
session = 'deletion-replication-48h'
print(shlex.join(['tmux','new-session','-A','-s',session,'bash','-c',bootstrap,session,*sys.argv[1:]]))
PY
)
exec ssh -t "$host" "$command"
