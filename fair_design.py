"""Outcome-blind design for one unrestricted lattice search per token game."""
from collections import defaultdict
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import tarfile

from models import MODELS

SEED = 275029
EPSILON = .05
MAX_FEATURES = 10
SWAPS = ('mask', 'uniform', 'zipf', 'coherent')


def source_manifest(work):
    """Read the same frozen DEEL passage selection on all three devices."""
    runs = Path(work) / 'runs'
    base = runs / 'token-scaling-v1'
    if all((base / name).is_file() for name in ('passages.json', 'workload.json')):
        raw = (base / 'passages.json').read_bytes()
        plan = json.loads((base / 'workload.json').read_bytes())
    else:
        archive = next((p for p in (runs / 'gemma-scaling-results.tar.gz',
                                    runs / 'llama-scaling-results.tar.gz') if p.is_file()), None)
        if archive is None:
            raise FileNotFoundError('Need the previous runs/token-scaling-v1/{passages,workload}.json or its compact Gemma/Llama archive.')
        with tarfile.open(archive, 'r:gz') as f:
            raw = f.extractfile('passages.json').read()
            plan = json.load(f.extractfile('workload.json'))
    if plan['status'] != 'ready' or sha256(raw).hexdigest() != plan['manifest_sha256']:
        raise ValueError('Previous workload and passage manifest disagree')
    return json.loads(raw), plan


def design(manifest, previous):
    cases = {c['id']: c for c in manifest['cases']}
    jobs = {j['case_id']: j for j in previous['cases']}
    bins = defaultdict(list)
    for cid in jobs:
        bins[cases[cid]['target_d']].append(cid)
    result = {}
    def add(cid, panel, law, group, density='standard', spex=False):
        key = (cid, panel, law, group, density)
        c = cases[cid]
        max_d = max(c['geometry'][m]['d'] for m in MODELS)
        bound = int(group.split('_')[-1]) if group.startswith(('contiguous_', 'bounded_')) else max_d
        if bound > MAX_FEATURES:
            raise ValueError('Selected a game outside the design envelope')
        if key in result:
            result[key]['spex'] |= spex
        else:
            result[key] = dict(case_id=cid, passage_id=c['passage_id'], task=c['task'],
                               target_d=c['target_d'], max_features=min(bound,max_d),
                               spec=list(key[1:]), spex=spex)
    for size, ids in sorted(bins.items()):
        ids.sort()
        for i, cid in enumerate(ids):
            geo = [g['d'] for g in cases[cid]['geometry'].values()]
            group = 'position' if max(geo) <= MAX_FEATURES else 'contiguous_8'
            add(cid,'all','mask',group,spex=i==0)
            if i < 2 and min(geo) >= MAX_FEATURES and max(geo) > MAX_FEATURES:
                for n in (6,10):
                    add(cid,'all','mask',f'contiguous_{n}')
        if size in (8,32,64):
            cid = ids[0]
            max_d = max(g['d'] for g in cases[cid]['geometry'].values())
            group = 'position' if max_d<=MAX_FEATURES else 'bounded_8'
            for law in SWAPS:
                add(cid,'matched',law,group)
            add(cid,'matched','mask',group,'full_control')
    # Preserve all legacy small grouping variants and all small-input swap controls.
    for cid,j in jobs.items():
        if max(g['d'] for g in cases[cid]['geometry'].values()) <= MAX_FEATURES:
            for spec in j['specs']:
                add(cid,*spec)
    # Interleave passage lengths. Every model uses the same outcome-blind order.
    return sorted(result.values(), key=lambda row: sha256(json.dumps(
        [SEED,row['case_id'],row['spec']]).encode()).hexdigest())


def economic_budget(d, r):
    widths = [comb(d,j) for j in range(1,r+1) if j<=2 or 2*j<=d]
    return min(1<<d, max(2*(d+1), 2*max(widths)))


def forecast(jobs, seconds_per_row=.0036):
    """Planning envelope, even if the lattice visits the full cube.

    28 distinct unordered off-diagonal anchor pair cubes, plus 32 edited
    recipient/anchor cubes and the 8 diagonal rows. The intact recipient
    is the first anchor. The exhaustive comparator has at most 5*8 rows/mask.
    The estimate deliberately ignores token collisions and archive reuse.
    """
    lattice = cube = audit = spex = economy = 0
    for j in jobs:
        d = j['max_features']
        n = 2 ** d
        economy += sum(40 * economic_budget(d,r) for r in range(1,d+1)
                       if economic_budget(d,r)<n)
        if economic_budget(d,d)<n:
            economy += 40*economic_budget(d,d)
        lattice += 60*n + 8
        cube += 40*n
        audit += 80 * min(25,n) + 10
        if j['spex']:
            spex += 40*n*min(5,j['max_features'])
    raw = (lattice+cube+audit+spex+economy)*seconds_per_row / 3600
    return dict(n_conditions=len(jobs), n_passages=len({j['passage_id'] for j in jobs}),
                max_dimensions=MAX_FEATURES, seconds_per_model_row=seconds_per_row,
                lattice_row_envelope=lattice, full_table_row_envelope=cube,
                scoring_row_envelope=audit, spex_row_envelope=spex,
                economic_kernel_row_envelope=economy, unpadded_model_hours=raw, planning_hours=1.5*1.35*raw + 4,
                planning_hours_if_all_require_ungated_retry=1.5*1.35*(raw+lattice*seconds_per_row/3600)+4,
                hard_hours=72, basis='Gemma L40S historical 99th percentile seconds per row (rounded up), 35% padding allowance, 50% contingency and four setup/solver hours; assumes similar batched L40S throughput; estimated, not guaranteed.')
