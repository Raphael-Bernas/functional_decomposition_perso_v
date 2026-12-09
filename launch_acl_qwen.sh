#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ACL_BOOTSTRAP_START="$(date +%s)"
python_bin="${STUDY_PYTHON:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  echo "Activate or create the study virtualenv, or set STUDY_PYTHON to its python executable." >&2
  exit 1
fi
work_root="${ACL_WORK_DIR:-../token_decomposition_study_results}"
mkdir -p "$work_root/runs/acl-token-usecase-v1/qwen"
exec > >(tee -a "$work_root/runs/acl-token-usecase-v1/qwen/launcher.log") 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
"$python_bin" -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11+ required"'
timeout --kill-after=5s 15m "$python_bin" -m pip --disable-pip-version-check install -r requirements-acl.txt
exec "$python_bin" -u acl_study.py qwen --device cuda --hours 12 --work-dir "$work_root" "$@"
