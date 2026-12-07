"""Calibrate on Gemma CUDA, then start or resume its approved production workload."""
import argparse
import subprocess
import sys
from pathlib import Path

from scaling import ROOT, VERSION, read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=ROOT.parent/'token_decomposition_study_results')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args(argv)
    work = args.work_dir.expanduser().resolve()
    command = [sys.executable, '-u', str(ROOT/'scaling.py'), 'gemma', '--device', 'cuda',
               '--work-dir', str(work), '--batch-size', str(args.batch_size)]
    result = subprocess.run([*command, '--profile', 'pilot'])
    if result.returncode:
        return result.returncode
    plan_path = work/'runs'/VERSION/'workload.json'
    if not plan_path.is_file():
        sys.exit(f'Gemma calibration finished without a workload at {plan_path}.')
    plan = read_json(plan_path)
    if plan['status'] != 'ready':
        sys.exit(f"Calibration decision: {plan['status']}. See {plan_path} for the forecast.")
    print(f"Starting the frozen Gemma workload (estimated production time "
          f"{plan['estimated_study_hours']:.1f} h).", flush=True)
    return subprocess.run([*command, '--profile', 'scaling']).returncode


if __name__ == '__main__':
    sys.exit(main())
