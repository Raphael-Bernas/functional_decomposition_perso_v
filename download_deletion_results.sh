#!/usr/bin/env bash
# Copy the paper tables and their design, keeping raw model grids at the source.
set -euo pipefail
host=${1:-deel16}
study=${2:-replication}
repo=$(cd -- "$(dirname -- "$0")" && pwd)
dest=${3:-"$repo/../token_decomposition_study_results/imports"}
[[ $# -le 3 && "$host" != -* ]] || { echo "Usage: $0 [host] [replication|updated|replication-snapshot|updated-snapshot] [destination directory]" >&2; exit 2; }
mode=final
case "$study" in
  replication-snapshot) family=deletion-replication-v1; mode=snapshot ;;
  updated-snapshot) family=deletion-updated-search-v1; mode=snapshot ;;
  replication) family=deletion-replication-v1 ;;
  updated) family=deletion-updated-search-v1 ;;
  *) echo "Choose replication, updated or their -snapshot mode." >&2; exit 2 ;;
esac
mkdir -p "$dest"
file="$dest/$family-results.tar.gz"
[[ "$mode" != snapshot ]] || file="$dest/$family-snapshot.tar.gz"
temp=$(mktemp "$dest/.$family.XXXXXXXX")
trap 'rm -f -- "$temp"' EXIT
ssh "$host" bash -s -- "$family" "$mode" > "$temp" <<'REMOTE'
set -euo pipefail
cd "$HOME/VSC/token_decomposition_study_results/runs/$1"
study_mode=$2
python3 - "$1" "$study_mode" <<'STATUS'
import csv
import json
from pathlib import Path
import sys
def load(name):
    return json.loads(Path(name).read_text())
if not Path('report/counts.json').is_file():
    sys.exit("This study has not published a table yet. Check progress.json on DEEL.")
counts = load('report/counts.json')
state = load('progress.json')
if sys.argv[2] == 'snapshot':
    print("Downloading the latest published snapshot.", file=sys.stderr)
elif sys.argv[1] == 'deletion-replication-v1':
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
    for artifact in plan.json source_panels.json protocol.json; do
      if [ -f "$artifact" ]; then set -- "$@" "$artifact"; fi
    done ;;
esac
test -s report/counts.json
# Hold the writer's report lock while streaming a consistent set of published tables.
python3 - "$@" <<'PACK'
from contextlib import nullcontext
import fcntl
import io
from pathlib import Path
import sys
import tarfile
lock_path = Path('report/.report.lock')
with (lock_path.open('rb') if lock_path.is_file() else nullcontext()) as lock:
    if lock is not None:
        fcntl.flock(lock, fcntl.LOCK_SH)
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as archive:
        for name in sys.argv[1:]:
            path = Path(name)
            if path.name == 'report':
                # Writers publish files from temporary directories inside report/.
                # Only archive the public files, including the two cohort subfolders.
                folders = [path] + [path/c for c in ('original','replication') if (path/c).is_dir()]
                for folder in folders:
                    for member in sorted(folder.iterdir()):
                        if member.is_file() and not member.name.startswith('.'):
                            archive.add(member, arcname=str(member), recursive=False)
            else:
                # The producer atomically replaces these small JSON records.
                with path.open('rb') as stream:
                    buf = stream.read()
                info = tarfile.TarInfo(name)
                info.size = len(buf)
                archive.addfile(info, io.BytesIO(buf))
PACK
REMOTE
gzip -t "$temp"
tar -xOzf "$temp" report/counts.json
mv -f -- "$temp" "$file"
printf '\nSaved %s\n' "$file"
du -h "$file"
