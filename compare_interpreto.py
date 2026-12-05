"""Interpreto first and total sensitivities on a saved donor-averaged scalar game."""

import argparse
import csv
from functools import lru_cache
import hashlib
from importlib.util import module_from_spec
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from zipimport import zipimporter

import numpy as np
from scipy.stats import qmc

from compare_sobol import sobol_coefficients, sobol_indices

VERSION = '0.5.2'
WHEEL_NAME = f'interpreto-{VERSION}-py3-none-any.whl'
WHEEL_URL = ('https://files.pythonhosted.org/packages/8f/7f/'
             'cbaca0b8c3fd2aafdaa64a6e21a5343f9e48de88d300103170b1f93e88ee/' + WHEEL_NAME)
WHEEL_SHA256 = '84fc42a9cbf1c540e1c5cdb3378c0645a85e611e9cf029df8617c232e43bec1c'
BASE_SAMPLES = (32, 128)


@lru_cache(maxsize=1)
def _load_estimator(wheel):
    """Import the two unmodified upstream modules without the top-level model/lens stack."""
    from assets import digest

    if digest(wheel) != WHEEL_SHA256:
        raise ValueError(f'Unexpected checksum for the Interpreto {VERSION} wheel: {wheel}')
    loader = zipimporter(str(wheel) + '/interpreto/attributions/aggregations')

    def load(leaf):
        # Private names keep these two classes separate from any full Interpreto installation.
        spec = loader.find_spec('_study_interpreto_052.' + leaf)
        if spec is None:
            raise ImportError(f'No {leaf} module in the verified Interpreto wheel')
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(spec.name, None)
            raise
        return module

    # SobolAggregator imports Aggregator by absolute name. Bind that one import
    # to the matching upstream base for the duration of module initialization.
    key = 'interpreto.attributions.aggregations.base'
    previous = sys.modules.get(key)
    base = load('base')
    try:
        sys.modules[key] = base
        return load('sobol_aggregation')
    finally:
        if previous is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = previous


def prepare_interpreto(cache_dir=None, wheel=None):
    """Stage and validate the official release. INTERPRETO_WHEEL supplies an offline copy."""
    from assets import fetch_file

    supplied = wheel if wheel is not None else os.environ.get('INTERPRETO_WHEEL')
    if supplied is not None:
        path = Path(supplied).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Interpreto wheel unavailable at {path}')
    else:
        directory = Path(cache_dir or Path.home()/'.cache/token-decomposition-study/interpreto')
        directory.mkdir(parents=True, exist_ok=True)
        path = (directory / WHEEL_NAME).resolve()
        fetch_file(WHEEL_URL, path, WHEEL_SHA256)
    _load_estimator(path)
    return path


def pick_freeze_masks(groups, samples, seed):
    """Seeded adaptation of Interpreto's SobolTokenPerturbator A, B, AB_i row order."""
    if groups < 1 or samples < 2 or samples & (samples - 1):
        raise ValueError('Choose a positive group count and a base sample count equal to a power of two >= 2')
    ab = qmc.Sobol(2*groups, scramble=True, seed=seed).random_base2(samples.bit_length()-1)
    # Upstream converts its Sobol points to torch float32 before thresholding.
    a, b = np.split(ab.astype(np.float32) < .5, 2, axis=1)
    hybrids = np.broadcast_to(a, (groups, *a.shape)).copy()
    i = np.arange(groups)
    hybrids[i, :, i] = b.T
    rows = np.concatenate((a, b, hybrids.reshape(-1, groups)))
    return rows @ (1 << i)


def sensitivity(cube, samples, seed, wheel):
    """Calculate Interpreto's original estimators plus exact uniform-selector reference indices."""
    import torch

    cube = np.asarray(cube, dtype=np.float64)
    if cube.ndim != 1 or len(cube) < 2 or len(cube) & (len(cube)-1) or not np.isfinite(cube).all():
        raise ValueError('Expected a finite scalar cube in ascending integer coalition-mask order')
    count = len(cube).bit_length() - 1
    upstream = _load_estimator(Path(wheel).resolve())
    exact = sobol_indices(sobol_coefficients(cube))
    begin = perf_counter()
    masks = pick_freeze_masks(count, samples, seed)
    outputs = torch.from_numpy(cube[masks, None])
    # The published aggregator explicitly ignores its mask argument.
    unused_mask = torch.empty(0)
    estimates = {}
    for kind, order in (('first', upstream.SobolIndicesOrders.FIRST_ORDER),
                        ('total', upstream.SobolIndicesOrders.TOTAL_ORDER)):
        aggregator = upstream.SobolAggregator(samples, order)
        estimates[kind] = aggregator.aggregate(outputs, unused_mask)[0].numpy()
    elapsed = perf_counter() - begin
    return dict(exact=exact, estimates=estimates, design_rows=len(masks),
                unique_coalitions=len(np.unique(masks)), aggregation_design_seconds=elapsed)


def plot_sensitivities(tmp, run_dir):
    """Plot aggregate errors and a predetermined condition with visible group labels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from collections import defaultdict

    with (tmp/'interpreto_sobol_summary.csv').open() as handle:
        rows = [r for r in csv.DictReader(handle) if r['status'] == 'ok']
    if not rows:
        return
    chosen = min(rows,key=lambda r:(r['law']!='coherent',r['grouping']!='position',
                                     r['case_id'],r['law'],r['grouping']))
    case = chosen['case_id']
    keys = ('case_id','law','grouping')
    with (tmp/'interpreto_sobol.csv').open() as handle:
        example = [r for r in csv.DictReader(handle) if int(r['base_samples'])==max(BASE_SAMPLES)
                   and all(r[k]==chosen[k] for k in keys)]
    labels = [f"G{int(r['group'])+1}" for r in example]
    native_file = run_dir/'cases'/case/'native.json'
    group_file = native_file.parent/'jobs'/f"{chosen['law']}--{chosen['grouping']}.json"
    if native_file.is_file() and group_file.is_file():
        native = json.loads(native_file.read_text())
        groups = json.loads(group_file.read_text())['groups']
        for i, group in enumerate(groups):
            spans = [native['offsets'][p] for p in group]
            phrase = ' + '.join(native['text'][a:b].strip() for a,b in spans)
            labels[i] += '  ' + (phrase if len(phrase) < 27 else phrase[:24]+'…')

    fig, (left,right) = plt.subplots(1,2,figsize=(11.5,4.7),layout='constrained')
    fig.suptitle("Interpreto Sobol sensitivity of the intact winner's probability")
    for kind, color, offset in [('first','#316b95',-.11),('total','#b45629',.11)]:
        medians = []
        for samples in BASE_SAMPLES:
            by_prompt = defaultdict(list)
            for row in rows:
                if int(row['base_samples'])==samples:
                    by_prompt[row['case_id']].append(100*float(row[kind+'_mae']))
            medians.append(np.median([np.median(v) for v in by_prompt.values()]))
        left.plot(BASE_SAMPLES,medians,'o-',color=color,label=kind.capitalize()+' order')
        y = np.arange(len(example))+offset
        ref = [100*float(r[kind+'_exact']) for r in example]
        est = [100*float(r[kind+'_interpreto']) for r in example]
        right.hlines(y,np.minimum(ref,est),np.maximum(ref,est),color=color,alpha=.6)
        right.scatter(ref,y,color=color,facecolors='none',s=75,label=kind.capitalize()+' exact')
        right.scatter(est,y,color=color,marker='x',s=32,label=kind.capitalize()+' Interpreto')
    n = len({r['case_id'] for r in rows})
    n_jobs = sum(int(r['base_samples'])==max(BASE_SAMPLES) for r in rows)
    left.set(title=f"{n} prompt{'s' if n != 1 else ''}, {n_jobs} nonconstant condition{'s' if n_jobs != 1 else ''}",
             xlabel='Base Sobol pairs\nMedians across conditions within prompt, then across prompts',
             ylabel='Group-index MAE (variance-share pp)',
             xticks=BASE_SAMPLES,ylim=(0,None))
    left.legend(frameon=False)
    right.set(title=f"{case}\n{chosen['law']} / {chosen['grouping']}, {max(BASE_SAMPLES)} base pairs",
              yticks=np.arange(len(labels)),yticklabels=labels,xlabel='Variance share (%)')
    right.invert_yaxis()
    right.legend(frameon=False,fontsize=8,ncol=2,loc='best')
    fig.savefig(tmp/'interpreto_sobol.png',dpi=180)
    plt.close(fig)


def write_interpreto_report(run_dir, wheel=None):
    """Write one comparison row per group and a condition summary; no language model calls."""
    run_dir = Path(run_dir).resolve()
    if run_dir.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Choose a results directory outside the study checkout')
    files = sorted(run_dir.glob('cases/*/jobs/*.json'))
    out = run_dir/'report'
    out.mkdir(parents=True, exist_ok=True)
    identity = ['case_id','task','law','grouping']
    common = [*identity,'base_samples','seed','group_count','status','package_version']
    summary = [*common, 'focus_variance','design_rows','unique_coalitions','aggregation_design_seconds',
               'first_mae','total_mae','first_top_agreement','total_top_agreement']
    detail = [*common, 'group','first_interpreto','first_exact','total_interpreto','total_exact']
    path = None
    with tempfile.TemporaryDirectory(dir=out) as tmpdir:
        tmp = Path(tmpdir)
        with (tmp/'interpreto_sobol.csv').open('w',newline='') as groups_file, \
             (tmp/'interpreto_sobol_summary.csv').open('w',newline='') as cases_file:
            groups_csv = csv.DictWriter(groups_file,fieldnames=detail)
            cases_csv = csv.DictWriter(cases_file,fieldnames=summary)
            groups_csv.writeheader()
            cases_csv.writeheader()
            for file in files:
                job = json.loads(file.read_text())
                item = {key:job[key] for key in identity}
                item.update(group_count=job['group_count'], package_version=VERSION)
                cube = job.get('native_audit_cube')
                if cube is None:
                    cases_csv.writerow(dict(item,status='no_editable_groups' if not job['group_count'] else 'cube_unavailable'))
                    continue
                if len(cube) != 1 << job['group_count']:
                    raise ValueError(f'Cube size disagrees with grouping in {file}')
                if path is None:
                    path = prepare_interpreto(wheel=wheel)
                # Identical recipient partitions get the same QMC draws across donor laws.
                design_key = (job['case_id'], job.get('groups', job['group_count']))
                seed = int.from_bytes(hashlib.sha256(json.dumps(design_key).encode()).digest()[:4],'little')
                for samples in BASE_SAMPLES:
                    result = sensitivity(cube,samples,seed,path)
                    exact, estimate = result['exact'], result['estimates']
                    defined = bool(exact['variance'])
                    base = dict(item,base_samples=samples,seed=seed,
                                status='ok' if defined else 'constant_game')
                    scores = dict(base,focus_variance=exact['variance'])
                    for name in ('design_rows','unique_coalitions','aggregation_design_seconds'):
                        scores[name] = result[name]
                    for kind in ('first','total'):
                        gold, observed = exact[kind], estimate[kind]
                        scores[kind+'_mae'] = np.mean(abs(gold-observed)) if defined else None
                        # Require a unique exact winner; an estimated tie does not select one winner.
                        ref_top = np.flatnonzero(np.isclose(gold, gold.max(), rtol=1e-10, atol=1e-12))
                        est_top = np.flatnonzero(np.isclose(observed, observed.max(),rtol=1e-10,atol=1e-12))
                        scores[kind+'_top_agreement'] = int(np.array_equal(ref_top,est_top)) if len(ref_top)==1 else None
                    cases_csv.writerow(scores)
                    for i in range(job['group_count']):
                        groups_csv.writerow(dict(base,group=i,first_interpreto=estimate['first'][i],
                            total_interpreto=estimate['total'][i],first_exact=exact['first'][i] if defined else None,
                            total_exact=exact['total'][i] if defined else None))
        plot_sensitivities(tmp, run_dir)
        for file in tmp.iterdir():
            file.replace(out/file.name)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--wheel',type=Path,help='Optional local copy of the exact official release wheel')
    args = parser.parse_args()
    print(write_interpreto_report(args.run_dir, wheel=args.wheel))
