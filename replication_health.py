"""Read-only status of the three-model deletion replication. Runs over SSH stdin with Python 3."""
import argparse
import errno
import fcntl
import json
from pathlib import Path
import socket
import time


MODELS = ('qwen2b', 'llama', 'gemma-base')


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def lock_state(path):
    try:
        with path.open('rb') as file:
            try:
                fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EACCES):
                    return 'held'
                raise
            fcntl.flock(file, fcntl.LOCK_UN)
            return 'free'
    except FileNotFoundError:
        return 'absent'
    except OSError:
        return 'unknown'


def worker_state(pid, host, proc=Path('/proc')):
    if not pid:
        return 'no PID recorded'
    if not host or host.split('.')[0] != socket.gethostname().split('.')[0]:
        return 'check on recorded host'
    if not proc.is_dir():
        return 'process table unavailable'
    try:
        args = (proc/str(pid)/'cmdline').read_bytes().split(b'\x00')
    except FileNotFoundError:
        return 'missing'
    except OSError:
        return 'unreadable'
    return ('matching' if b'--worker' in args and any(
        arg.rsplit(b'/', 1)[-1] == b'replication_study.py' for arg in args) else 'different or exited')


def summarize_receipts(root, panel):
    committed = {}
    scored = {}
    latest = None
    ids = {case['id'] for case in panel.get('cases', [])}
    for model in MODELS:
        done, ok = set(), set()
        for path in (root/model/'cases').glob('*/done.json'):
            receipt = read(path)
            cid = path.parent.name
            statuses = receipt.get('seed_statuses', [])
            if (cid not in ids or receipt.get('case') != cid or receipt.get('model') != model
                    or receipt.get('panel_sha256') != panel.get('sha256') or receipt.get('seeds') != [0, 1]
                    or len(statuses) != 2 or not set(statuses) <= {'ok', 'excluded'}
                    or not all((path.parent/f'seed-{i}'/'result.json').is_file() for i in (0, 1))):
                raise ValueError(f'Completion receipt disagrees with panel or missing seed file: {path}')
            done.add(cid)
            if statuses == ['ok', 'ok']:
                ok.add(cid)
            timestamp = path.stat().st_mtime
            latest = max(timestamp, latest) if latest is not None else timestamp
        committed[model], scored[model] = done, ok
    return {m: len(s) for m,s in committed.items()}, len(set.intersection(*scored.values())), latest


def observe(root):
    clock = read(root/'clock.json')
    progress = read(root/'progress.json')
    return clock, progress


def diagnosis(clock, current_worker, lock, heartbeat_moved, now):
    if not clock:
        return 'No replication clock is present at this path.'
    if not clock.get('active'):
        return f"The supervisor recorded a terminal state: {clock.get('status')}."
    if (now-clock['updated'] > 60 and current_worker in ('missing', 'different or exited')
            and lock == 'free' and not heartbeat_moved):
        return 'The clock says active, but its worker is gone and the run lock is free. The active status appears stale.'
    if heartbeat_moved:
        return 'The supervisor is updating the clock. Passage and seed completions are the measure of fit progress.'
    if now-clock['updated'] > 60:
        return 'The active clock is over a minute old. Inspect the worker and lock before deciding whether to resume.'
    return 'The supervisor has a recent heartbeat. A single heartbeat cannot establish that the current fit is advancing.'


def age(timestamp, now):
    if timestamp is None:
        return 'unavailable'
    seconds = now-timestamp
    return f'{seconds:.0f} s ago' if seconds >= 0 else f'{-seconds:.0f} s ahead of this host'


def run(root, sample_seconds):
    if not root.is_dir():
        raise ValueError(f'Missing replication directory: {root}')
    first_clock, first_progress = observe(root)
    if sample_seconds and first_clock.get('active'):
        time.sleep(sample_seconds)
    panel = read(root/'design/panel.json')
    report = read(root/'report/counts.json')
    receipt_counts = summarize_receipts(root, panel) if panel and any((root/m/'cases').is_dir() for m in MODELS) else None
    clock, progress = observe(root)
    now = time.time()
    host = progress.get('host', '')
    pid = clock.get('pid')
    process = worker_state(pid, host)
    lock = lock_state(root/'.run.lock')
    moved = bool(first_clock.get('updated') and clock.get('updated', 0) > first_clock['updated'])
    print(f"Supervisor: {clock.get('status','unknown')}; heartbeat {age(clock.get('updated'), now)}"
          f"; advanced during check: {moved}")
    print(f"Worker: {host or 'unknown host'}, PID {pid}, process {process}; run lock {lock}")
    if clock.get('limit_seconds'):
        print(f"Active time used: {clock.get('seconds', 0)/3600:.2f} / {clock['limit_seconds']/3600:g} h")
    print(f"Stage: {progress.get('stage','unknown')} ({age(progress.get('updated'), now)})"
          f"; stage record advanced during check: {first_progress.get('updated') != progress.get('updated')}")
    if progress.get('case'):
        print(f"Current passage: {progress.get('model')} / {progress['case']} (d={progress.get('d')})")
    if panel:
        print(f"Passages planned: {len(panel['cases'])}")
    if receipt_counts:
        committed, joint, last = receipt_counts
        print('Two-seed passage receipts: ' + ', '.join(f'{m}={n}' for m,n in committed.items()))
        print(f"Passages scored on all three from receipts: {joint}; latest receipt {age(last, now)}")
    elif panel:
        print('Per-passage receipts are unavailable here. Use the full results directory on DEEL.')
    print(f"Latest published three-model count: {report.get('fully_scored_three_models','unavailable')}")
    print(diagnosis(clock, process, lock, moved, now))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=Path.home()/'VSC/token_decomposition_study_results')
    parser.add_argument('--sample-seconds', type=float, default=6,
                        help='Delay between clock observations while active (default: 6 seconds).')
    args = parser.parse_args()
    if not 0 <= args.sample_seconds <= 60:
        parser.error('Choose a sampling interval of 0 to 60 seconds.')
    try:
        run(args.work_dir.expanduser()/'runs/deletion-replication-v1', args.sample_seconds)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
