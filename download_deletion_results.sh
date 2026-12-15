#!/usr/bin/env bash
# Copy the paper tables and their design, keeping raw model grids at the source.
set -euo pipefail
host=${1:-deel16}
study=${2:-replication}
repo=$(cd -- "$(dirname -- "$0")" && pwd)
dest=${3:-"$repo/../token_decomposition_study_results/imports"}
[[ $# -le 3 && "$host" != -* ]] || { echo "Usage: $0 [host] [replication|updated] [destination directory]" >&2; exit 2; }
case "$study" in
  replication) family=deletion-replication-v1 ;;
  updated) family=deletion-updated-search-v1 ;;
  *) echo "Choose replication or updated." >&2; exit 2 ;;
esac
mkdir -p "$dest"
file="$dest/$family-results.tar.gz"
temp=$(mktemp "$dest/.$family.XXXXXXXX")
trap 'rm -f -- "$temp"' EXIT
ssh "$host" bash -s -- "$family" > "$temp" <<'REMOTE'
set -euo pipefail
cd "$HOME/VSC/token_decomposition_study_results/runs/$1"
python3 - "$1" <<'STATUS'
import csv
import json
from pathlib import Path
import sys
def load(name):
    return json.loads(Path(name).read_text())
counts = load('report/counts.json')
state = load('progress.json')
if sys.argv[1] == 'deletion-replication-v1':
    clock = load('clock.json')
    if clock.get('active') is not False or clock.get('status') not in ('complete', 'time_limit'):
        sys.exit(f"Replication clock is {clock.get('status')}, stage {state.get('stage')}. "
                 f"The current interim report covers {counts['fully_scored_three_models']} passages.")
    if clock['status'] == 'complete' and (state.get('stage') != 'complete' or
            state.get('jointly_scored') != counts['fully_scored_three_models']):
        sys.exit("The finished worker and report counts disagree. Check progress.json on DEEL.")
    print(f"Replication clock: {clock['status']}.", file=sys.stderr)
    if state.get('stage') != 'complete':
        with Path('report/coverage.csv').open(newline='') as f:
            coverage = list(csv.DictReader(f))
        if len(coverage) != counts['planned']:
            sys.exit("Incomplete coverage table. Rebuild the replication report before downloading.")
        for row in coverage:
            for model in ('qwen2b', 'llama', 'gemma-base'):
                base = Path(model)/'cases'/row['case']
                receipt = base/'done.json'
                if receipt.is_file():
                    states = load(receipt)['seed_statuses']
                    actual = 'scored' if states == ['ok', 'ok'] else 'undefined'
                else:
                    actual = 'partial' if base.is_dir() else 'pending'
                if actual != row[model]:
                    sys.exit("The worker stopped after its last published table. Run replication_study.py --report "
                             "on DEEL to include the final completed passages, then retry the download.")
        print("Deadline ended the worker. The published coverage agrees with the completion receipts.", file=sys.stderr)
elif state.get('status') != 'complete':
    sys.exit(f"Updated searches: {state.get('status')}. The final comparison is not ready.")
STATUS
case "$1" in
  deletion-replication-v1)
    set -- clock.json progress.json workload.json design/panel.json report
    for model in qwen2b llama gemma-base; do
      for artifact in protocol.json queue.json execution.json hardware.json; do
        if [ -f "$model/$artifact" ]; then set -- "$@" "$model/$artifact"; fi
      done
    done ;;
  deletion-updated-search-v1)
    set -- progress.json report
    for artifact in plan.json protocol.json; do
      if [ -f "$artifact" ]; then set -- "$@" "$artifact"; fi
    done ;;
esac
test -s report/counts.json
tar -cf - "$@" | gzip -c
REMOTE
gzip -t "$temp"
tar -xOzf "$temp" report/counts.json
mv -f -- "$temp" "$file"
printf '\nSaved %s\n' "$file"
du -h "$file"
