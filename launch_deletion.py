"""Supervise the three-model deletion study, one model per invocation."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

from deletion_study import WORK, ROOT, run, run_dir
from frontier_store import save
from models import PAPER_MODELS
from paper_run import bounded, child_watchdog


LIMIT = 48 * 3600


def proxy_supplement(folder):
    import pandas as pd
    import numpy as np
    from deletion_core.fit import BUDGETS, proxy_fit
    from deletion_report import paper_tables
    from frontier_proxy import warm_proxy
    from frontier_store import atomic
    from threadpoolctl import threadpool_limits

    if warm_proxy() != '1.9.0':
        raise ValueError('The separate ProxySHAP environment requires shapiq 1.9.0.')
    planned = json.loads((folder/'manifest.json').read_text())['cases']
    excluded = json.loads((folder/'report/counts.json').read_text())['exclusions']
    eligible = [case['id'] for case in planned if case['id'] not in excluded]
    supplement = folder/'proxyshap'
    supplement.mkdir(exist_ok=True)
    records = []
    with threadpool_limits(limits=1):
        for i, cid in enumerate(eligible):
            path = supplement/'cases'/f'{cid}.json'
            if not path.is_file():
                save(supplement/'progress.json', dict(stage='fitting', completed=i, eligible=len(eligible), case=cid))
                with np.load(folder/'cases'/cid/'deletion/truth.npz') as data:
                    rows = proxy_fit(data['y_local'], data['physical_ids'], data['m_validation'], BUDGETS, cid)
                save(path, rows)
            rows = json.loads(path.read_bytes())
            if [r['budget'] for r in rows] != list(BUDGETS) or any(
                r['case'] != cid or r['method'] != 'proxyshap' or r['queries'] > r['budget'] for r in rows
            ):
                raise ValueError(f'Incomplete ProxySHAP checkpoint at {path}')
            records.extend(rows)
    columns = ('case','method','budget','queries','order','native_nonzero','score',
               'fitted_order','selector_budget','proxy_attribution_score','proxy_raw_score')
    table = pd.DataFrame(records, columns=columns)
    atomic(supplement/'fits.csv', lambda f: table.to_csv(f, index=False), 'w')
    paper_tables(folder)
    save(supplement/'progress.json', dict(stage='complete', eligible=len(eligible), fits=len(records)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=PAPER_MODELS)
    parser.add_argument('--work-dir', type=Path, default=WORK)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', choices=('cuda', 'cpu', 'mps'), default='cuda')
    parser.add_argument('--core-only', action='store_true', help='Omit the separate first-order XGBoost/ProxySHAP supplement')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = parser.parse_args(argv)
    work = a.work_dir.resolve()
    if work.is_relative_to(ROOT) or a.batch_size < 1:
        parser.error('Choose an external results directory and a positive batch size.')
    folder = run_dir(work, a.model)
    ledger = folder/'clock.json'
    if a.status:
        print(folder)
        for file in (ledger, folder/'progress.json', folder/'proxyshap/progress.json'):
            if file.is_file():
                print(file.relative_to(folder), file.read_text())
        if not ledger.exists():
            print('No timed run has started.')
        return 0
    if a.worker:
        child_watchdog()
        if not a.core_only:
            from frontier_proxy import warm_proxy
            if warm_proxy() != '1.9.0':
                raise ValueError('Install the isolated ProxySHAP dependencies before launching.')
        run(a.model, work, a.device, a.batch_size)
        if not a.core_only:
            proxy_supplement(folder)
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'.supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'This model already has a running supervisor. Check --status.')
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), a.model, '--worker',
               '--work-dir', str(work), '--device', a.device, '--batch-size', str(a.batch_size)]
        if a.core_only:
            cmd.append('--core-only')
        return bounded(cmd, ledger, LIMIT, lock)


if __name__ == '__main__':
    raise SystemExit(main())
