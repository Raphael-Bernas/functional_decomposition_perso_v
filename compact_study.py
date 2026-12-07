"""Reprice the shared 50-hour study from a completed Gemma pilot, without new model calls."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import sys

from scaling import ROOT, VERSION, code_fingerprint, read_json


PROTOCOL = 'compact-50h-v1'


def _validate(base, workload):
    from run import sha_file
    if workload.get('manifest_sha256') != sha_file(base/'passages.json'):
        raise ValueError('The passage manifest differs from the completed pilot.')
    if workload.get('code') != code_fingerprint():
        raise ValueError('The experiment code differs from the calibrated revision.')


def prepare(work, apply):
    from compact_plan import compact_workload
    from run import save_json
    base = work/'runs'/VERSION
    active = base/'workload.json'
    backup = base/'workload.before-compact.json'
    if not active.is_file():
        raise ValueError(f'The saved Gemma workload is missing at {active}. Use the pilot work directory.')
    frozen = read_json(active)
    if frozen.get('replan_protocol') == PROTOCOL and frozen.get('status') == 'ready':
        _validate(base, frozen)
        return frozen
    with ExitStack() as locks:
        if apply:
            # Use the same locks as the three production supervisors while installing a new plan.
            for name in ('gemma','llama','qwen'):
                directory = base/name
                directory.mkdir(exist_ok=True)
                handle = locks.enter_context((directory/'.lock').open('a'))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError(f'{name} has an active supervisor. Use its --status to check progress.') from exc
        previous = read_json(active)
        _validate(base, previous)
        if previous.get('replan_protocol') == PROTOCOL and previous.get('status') == 'ready':
            return previous
        if previous.get('status') != 'minimum_exceeds_limit':
            raise ValueError(f"Expected the refused original workload, found {previous.get('status')!r}.")
        for name in ('gemma','llama','qwen'):
            if (base/name/'scaling'/'plan.json').exists():
                raise ValueError(f'An existing {name} production plan already uses this work directory.')
        pilot = base/'gemma'/'pilot'
        if read_json(pilot/'progress.json').get('status') != 'complete':
            raise ValueError('The Gemma pilot must have completed before repricing.')
        plan = read_json(pilot/'plan.json')
        config = {k:v for k,v in plan['config'].items() if k not in ('model','legacy')}
        if (plan.get('model') != 'gemma' or plan.get('device') != 'cuda'
                or plan['code'] != previous['code'] or config != previous['config']):
            raise ValueError('The saved workload does not correspond to this Gemma CUDA calibration.')
        compact = compact_workload(read_json(base/'passages.json'), previous, pilot)
        compact['replan_protocol'] = PROTOCOL
        if apply and compact['status'] == 'ready':
            if not compact['cases'] or not (0 < compact['estimated_total_hours'] <= 50.):
                raise ValueError('Invalid compact study forecast or empty workload.')
            if backup.exists() and read_json(backup) != previous:
                raise ValueError(f'A different original workload is already archived at {backup}.')
            if not backup.exists():
                save_json(backup, previous)
            save_json(active, compact)
        return compact


def describe(plan):
    print(f"Decision: {plan['status']}. Completed calibration: {plan['pilot_seconds']/3600:.2f} h.")
    if plan['status'] != 'ready':
        print(f"Smallest compact design: {plan['minimum_total_hours']:.2f} h including calibration.")
        return
    jobs = plan['cases']
    print(f"Selected design: {len(jobs)} passages, {sum(len(job['specs']) for job in jobs)} conditions.")
    print(f"Forecast: {plan['estimated_study_hours']:.2f} h more, "
          f"{plan['estimated_total_hours']:.2f} h including calibration and contingency.")
    print('Target tokens | passages | conditions')
    for d in sorted({job['target_d'] for job in jobs}):
        selected = [j for j in jobs if j['target_d'] == d]
        print(f"{d:12d} | {len(selected):8d} | {sum(len(j['specs']) for j in selected):10d}")
    print('Exact 128-position passages by tokenizer:', plan['exact_128_position_cases'])
    print('Number of passages scheduled for each comparison:', plan['paired_panels_by_passage'])
    print('Short-input groupings scheduled:', ', '.join(plan['planned_short_groupings']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=ROOT.parent/'token_decomposition_study_results')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--freeze', action='store_true', help='Install the shared workload without starting inference')
    action.add_argument('--launch', action='store_true', help='Install the workload and start or resume Gemma on CUDA')
    args = parser.parse_args(argv)
    work = args.work_dir.expanduser().resolve()
    try:
        plan = prepare(work, args.freeze or args.launch)
    except (OSError,ValueError,KeyError) as exc:
        parser.exit(1, f'{exc}\n')
    describe(plan)
    if plan['status'] != 'ready':
        return 2
    if args.launch:
        sys.stdout.flush()
        os.execv(sys.executable,[sys.executable,'-u',str(ROOT/'scaling.py'),'gemma','--device','cuda',
                                 '--profile','scaling','--work-dir',str(work),
                                 '--batch-size',str(plan['config']['batch'])])
    return 0


if __name__ == '__main__':
    sys.exit(main())
