"""Stack finished paper tables across the same panel, retaining one row per model and method."""
import argparse
import json
from pathlib import Path

import pandas as pd

from deletion_panel import WORK
from models import PAPER_MODELS, get_model
from frontier_store import atomic, save


def merge(work):
    base = work / 'runs/deletion-tradeoff-v1'
    tables = {}
    digests = set()
    for model in PAPER_MODELS:
        root = base / model
        report = root / 'report'
        counts = json.loads((report / 'counts.json').read_text())
        spec = get_model(model)
        if counts['model'] != spec.hub_id or counts['revision'] != spec.revision:
            raise ValueError(f'Unexpected model identity in {root}')
        if json.loads((root/'clock.json').read_text())['status'] != 'complete':
            raise ValueError(f'Unfinished run in {root}')
        digests.add(counts['manifest_sha256'])
        paths = {p.name for p in report.glob('publication_*.csv')}
        if not paths or tables and set(tables) != paths:
            raise ValueError('Run the same publication reporting code on all three models.')
        for name in sorted(paths):
            frame = pd.read_csv(report / name)
            if name == 'publication_reconstruction.csv' and 'proxyshap' not in set(frame.method):
                raise ValueError(f'Missing first-order ProxySHAP supplement for {model}.')
            frame.insert(0, 'model', spec.hub_id)
            tables.setdefault(name, []).append(frame)
    if len(digests) != 1 or None in digests:
        raise ValueError('The three passage panels differ.')
    out = base / 'publication'
    for name, pieces in tables.items():
        frame = pd.concat(pieces, ignore_index=True)
        atomic(out / name, lambda f:frame.to_csv(f, index=False), 'w')
    save(out/'provenance.json', dict(models=list(PAPER_MODELS), panel_sha256=digests.pop()))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=WORK)
    print(merge(parser.parse_args().work_dir.resolve()))
