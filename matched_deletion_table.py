"""Publish tables restricted to the same scored passages, methods and budgets in all three LMs."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from deletion_extended_report import FRACTIONS, PRIMARY, read, report_extended
from deletion_study import WORK
from frontier_store import identity, save
from matched_deletion_panel import completed_source
from models import PAPER_MODELS, get_model

METHODS = PRIMARY | {'proxyshap'}
METRICS = ['audit_r2', 'queries', 'nonzero']


def model_data(root, name, panel, design):
    if read(root/'progress.json').get('stage') != 'complete':
        raise ValueError(f'{name} has not finished its study')
    queue = read(root/'queue.json')
    protocol = read(root/'protocol.json')
    counts = read(root/'report/counts.json')
    digest = identity(queue['cases'])
    if (queue['sha256'] != digest or counts['queue_sha256'] != digest or
            protocol['queue_sha256'] != digest or protocol['model'] != get_model(name).manifest()):
        raise ValueError(f'{name} report, queue or pinned model disagrees with its protocol')
    settings = {k: protocol[k] for k in ('dimensions', 'seeds', 'retain_probability', 'readout', 'local_gold', 'batch_request')}
    if settings['seeds'] != [0, 1]:
        raise ValueError(f'{name} expected two fixed seeds')
    records = {r['id']: r for r in queue['cases']}
    if len(records) != len(queue['cases']):
        raise ValueError(f'{name} contains duplicate passage IDs')
    if name != 'qwen2b' and (queue['panel_sha256'] != panel['sha256']
            or protocol['panel_sha256'] != panel['sha256']
            or protocol['reference_protocol_sha256'] != panel['source']['protocol_sha256']
            or protocol['wall_time_limit_seconds'] is not None or set(records) != set(design.index)):
        raise ValueError(f'{name} did not run the frozen three-model panel')
    for row in panel['cases']:
        other = records[row['id']]
        receipt = read(root/'cases'/row['id']/'done.json')
        if (receipt['case'],receipt['d'],receipt['seeds']) != (row['id'],row['d'],[0,1]):
            raise ValueError(f"{name}: invalid completion receipt for {row['id']}")
        if any(other[k] != row[k] for k in ('d', 'text', 'mutable_span', 'span_kind', 'task')):
            raise ValueError(f"{name} used a different passage or span for {row['id']}")
    coverage = pd.read_csv(root/'report/passages.csv', usecols=['case', 'd', 'span_kind', 'status']).set_index('case')
    if not coverage.index.is_unique or not design.index.isin(coverage.index).all():
        raise ValueError(f'{name} report is missing or duplicates a planned passage')
    coverage = coverage.loc[design.index]
    if (not coverage[['d','span_kind']].equals(design[['d','span_kind']])
            or not coverage.status.isin(['scored','excluded']).all()):
        raise ValueError(f'{name} has a missing fit or changed geometry on the frozen panel')
    return coverage.status, settings


def paired_passages(root, name, cases):
    columns = ['case','d','span_kind','replicate','in_joint_comparison','method','budget','budget_fraction', *METRICS]
    keys = ['case','d','span_kind','method','budget_fraction']
    if cases.empty:
        return pd.DataFrame(columns=['model',*keys,*METRICS])
    chunks = [c.loc[c.case.isin(cases.index)] for c in pd.read_csv(
        root/'report/seed_fits.csv', usecols=columns, chunksize=50000)]
    rows = pd.concat(chunks, ignore_index=True)
    total_masks = np.exp2(rows.d)
    if (len(rows) != len(cases)*2*len(METHODS)*len(FRACTIONS)
            or rows.duplicated(keys + ['replicate']).any() or set(rows.case) != set(cases.index)
            or not rows.method.isin(METHODS).all() or not rows.replicate.isin([0,1]).all()
            or not rows.budget_fraction.isin([f/16 for f in FRACTIONS]).all()
            or not rows.in_joint_comparison.eq(True).all()
            or not (rows.d.eq(rows.case.map(cases.d)) & rows.span_kind.eq(rows.case.map(cases.span_kind))).all()
            or not rows.budget.eq(rows.budget_fraction*total_masks).all()
            or not np.isfinite(rows[METRICS]).all().all()
            or not rows.queries.between(1,rows.budget).all() or not rows.nonzero.between(0,total_masks-1).all()):
        raise ValueError(f'{name} has incomplete, duplicate, or inconsistent matched fits')
    return rows.groupby(keys, as_index=False)[METRICS].mean().assign(model=name)


def summarize(passage, coverage, strata):
    group = ['model','method',*strata,'budget_fraction']
    summary = passage.groupby(group, as_index=False).agg(
        passages=('case','size'), mean_r2=('audit_r2','mean'), sd_r2=('audit_r2','std'),
        median_r2=('audit_r2','median'), mean_queries=('queries','mean'), median_queries=('queries','median'),
        mean_nonzero_terms=('nonzero','mean'), median_nonzero_terms=('nonzero','median'))
    all_methods = pd.MultiIndex.from_product(
        [PAPER_MODELS, sorted(METHODS), [f/16 for f in FRACTIONS]],
        names=['model','method','budget_fraction']).to_frame(index=False)
    if strata:
        target = coverage.groupby(strata, as_index=False).size().rename(columns={'size':'planned_passages'})
        all_methods = all_methods.merge(target, how='cross')
    else:
        all_methods['planned_passages'] = len(coverage)
    summary = all_methods.merge(summary, on=group, how='left', validate='one_to_one')
    summary['passages'] = summary.passages.fillna(0).astype(int)
    summary['excluded_passages'] = summary.planned_passages - summary.passages
    return summary


@contextmanager
def qwen_report_view(source, design_folder, source_stamp):
    """Build a fresh isolated report from committed receipts if Qwen hit its hard limit."""
    clock = read(source/'clock.json')
    if clock['status'] == 'complete':
        yield source
        return
    if clock['status'] != 'time_limit' or clock.get('active') is not False:
        raise ValueError('The Qwen supervisor has not finalized its reference run')
    with tempfile.TemporaryDirectory(prefix='qwen-final-view-', dir=design_folder) as tmp:
        view = Path(tmp)
        for name in ('queue.json','protocol.json','cases'):
            (view/name).symlink_to((source/name).resolve(strict=True))
        save(view/'progress.json', dict(stage='complete', source_stop='time_limit',
                                        completed=source_stamp['completed']))
        report_extended(view)
        counts = read(view/'report/counts.json')
        if (counts['committed_passages'] != source_stamp['completed']
                or counts['queue_sha256'] != source_stamp['queue_sha256']):
            raise ValueError('Regenerated Qwen report disagrees with the frozen passage receipts')
        yield view


def build_table(work):
    base = Path(work)/'runs'
    matched = base/'deletion-matched-v1'
    panel = read(matched/'design/panel.json')
    if identity({k:v for k,v in panel.items() if k != 'sha256'}) != panel['sha256']:
        raise ValueError('Frozen matched panel failed its integrity check')
    source = base/'deletion-extended-v1/qwen2b'
    _, source_stamp = completed_source(source)
    if panel['source'] != source_stamp or panel['tokenizers'] != {m:get_model(m).revision for m in PAPER_MODELS}:
        raise ValueError('The completed Qwen run or pinned tokenizers differ from the frozen design')
    design = pd.DataFrame(panel['cases']).set_index('id')[['d','span_kind','task']].rename_axis('case')
    if design.empty or not design.index.is_unique:
        raise ValueError('The frozen panel is empty or contains duplicate passage IDs')
    with qwen_report_view(source, matched/'design', source_stamp) as qwen:
        roots = {m: (qwen if m == 'qwen2b' else matched/m) for m in PAPER_MODELS}
        reference = None
        coverage = design.copy()
        for name, root in roots.items():
            coverage[name], settings = model_data(root, name, panel, design)
            if reference is not None and settings != reference:
                raise ValueError(f'{name} uses different scientific settings')
            reference = settings
        coverage['in_joint_table'] = coverage[list(PAPER_MODELS)].eq('scored').all(axis=1)
        common = coverage.loc[coverage.in_joint_table]
        cases = pd.concat([paired_passages(path, name, common) for name, path in roots.items()], ignore_index=True)
    out = matched/'report'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        coverage.to_csv(tmp/'passage_coverage.csv')
        cases.to_csv(tmp/'paired_passage_fits.csv', index=False)
        summarize(cases, coverage, ['d','span_kind']).to_csv(tmp/'paper_by_dimension_and_span.csv', index=False)
        summarize(cases, coverage, []).to_csv(tmp/'paper_by_budget.csv', index=False)
        for file in tmp.iterdir():
            file.replace(out/file.name)
    save(out/'counts.json', dict(panel_sha256=panel['sha256'], qwen_completed=source_stamp['completed'],
        qwen_stop=read(source/'clock.json')['status'], tokenizer_excluded=len(panel['excluded']), planned_passages=len(coverage),
        scored_in_all_three=len(common), excluded_from_all_three_tables=len(coverage)-len(common),
        per_model={m: coverage[m].value_counts().to_dict() for m in PAPER_MODELS}, settings=reference,
        statistics='Average the two seeds within passage. SD is the sample standard deviation across passages.',
        units='Queries count distinct charged model inputs. Terms count nonzero non-intercept subsets in each native basis.'))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=WORK)
    print(build_table(parser.parse_args().work_dir.expanduser().resolve()))
