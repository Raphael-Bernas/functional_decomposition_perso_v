"""Locate the two published deletion panels and verify their joint passage denominators."""
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json

from frontier_store import identity
from models import PAPER_MODELS, get_model

# Digest in the downloaded three-model joint report (118 jointly scored passages).
ORIGINAL_PANEL_SHA256 = '859112f3b9cbcfdfb951360bb28e762a278be964e427e4c7bca838b6ef5f2634'


@dataclass
class Cohort:
    name: str
    panel_sha256: str
    cases: list[dict]
    model_roots: dict[str, Path]
    planned_count: int
    coverage: list[dict]
    provenance: dict
    frozen_cases: list[dict] | None = None

    @property
    def source_identity(self):
        """Frozen inputs shared by every snapshot of this cohort."""
        keys = ('panel_sha256', 'requested', 'planned', 'protocols_sha256', 'qwen_reference',
                'workload_sha256', 'scientific_source_sha256')
        return {k:self.provenance[k] for k in keys if k in self.provenance}


def _read(path):
    if not path.is_file():
        raise ValueError(f'Missing original study file: {path}. Run beside the full DEEL results tree.')
    return json.loads(path.read_bytes())


def _require(condition, path, detail):
    if not condition:
        raise ValueError(f'{path}: {detail}')


def _signed(path):
    data = _read(path)
    _require(data.get('sha256') == identity({k:v for k,v in data.items() if k != 'sha256'}),
             path, 'frozen document checksum differs')
    return data


def _producer(root):
    clock, state = _read(root/'clock.json'), _read(root/'progress.json')
    terminal = clock.get('active') is False and (clock['status'] == 'time_limit' or
               (clock['status'] == 'complete' and state['stage'] == 'complete'))
    return clock['status'], state, terminal


def _terminal(root):
    status, state, terminal = _producer(root)
    _require(terminal, root,
             f"run is not terminal (clock={status}, stage={state['stage']})")
    return status, state


def _model_files(root, model, *, execution_required=True):
    queue = _read(root/'queue.json')
    rows = {r['id']:r for r in queue['cases']}
    spec = get_model(model).manifest()
    proto = _read(root/'protocol.json')
    _require(len(rows) == len(queue['cases']) and identity(queue['cases']) == queue['sha256'] == proto['queue_sha256'],
             root, 'queue IDs, queue checksum or protocol disagree')
    _require(proto['model'] == spec, root, 'pinned model differs')
    if execution_required or (root/'execution.json').is_file():
        execution = _read(root/'execution.json')
        _require(all(execution['revision'].get(k) == v for k,v in spec.items()) and
                 execution.get('model', model) == model and execution['device'] == 'cuda' and execution['dtype'] == proto['dtype'],
                 root, 'pinned model or execution precision differs')
    return queue, rows, proto


def _reference(runs):
    root = runs/'deletion-extended-v1/qwen2b'
    status, state = _terminal(root)
    q, rows, proto = _model_files(root, 'qwen2b')
    expected = dict(seeds=[0,1], dimensions=[8,9,10], retain_probability=.8,
                    readout='intact top 128 + OTHER', local_gold='all masks', code_version=1)
    _require(all(proto.get(k) == v for k,v in expected.items()), root, 'original scientific settings differ')
    receipts = {p.parent.name for p in (root/'cases').glob('*/done.json')}
    _require(receipts and receipts <= rows.keys() and
             (status == 'time_limit' or state['completed'] == len(receipts)), root, 'completed Qwen passage counts differ')
    ids = [cid for cid in rows if cid in receipts]
    stamp = dict(queue_sha256=q['sha256'], protocol_sha256=identity(proto), completed_ids_sha256=identity(ids),
                 completed=len(ids))
    return root, (q,rows,proto), stamp


def _read_coverage(path, cases, joint_column, statuses):
    with path.open(newline='') as f:
        raw = list(csv.DictReader(f))
    by_id = {row['case']:row for row in raw}
    _require(len(cases) == len(by_id) == len(raw) and set(by_id) == {c['id'] for c in cases},
             path, 'panel and report contain different or duplicate passages')
    output = []
    for case in cases:
        row = by_id[case['id']]
        label = {m:row[m] for m in PAPER_MODELS}
        eligible = all(v == 'scored' for v in label.values())
        _require(set(label.values()) <= statuses and row[joint_column].lower() == str(eligible).lower() and
                 (int(row['d']),row['task'],row['span_kind']) == (case['d'],case['task'],case['span_kind']),
                 path, f'inconsistent joint eligibility or geometry for {case["id"]}')
        output.append(dict(case=case['id'], d=case['d'], task=case['task'], span_kind=case['span_kind'],
                           **label, scored_in_all_three=eligible))
    return output


def _live_coverage(root, cases):
    """Scan once. Each atomic done.json is written after both seed results."""
    records, coverage = {}, []
    for case in cases:
        cid = case['id']
        row = dict(case=cid, d=case['d'], task=case['task'], span_kind=case['span_kind'])
        for model in PAPER_MODELS:
            folder = root/model/'cases'/cid
            try:
                record = json.loads((folder/'done.json').read_bytes())
            except FileNotFoundError:
                # The producer may commit this case a moment later; a later scan will pick it up.
                row[model] = 'partial' if folder.is_dir() else 'pending'
            else:
                records[model,cid] = record
                row[model] = 'scored' if record['seed_statuses'] == ['ok','ok'] else 'undefined'
        row['scored_in_all_three'] = all(row[m] == 'scored' for m in PAPER_MODELS)
        coverage.append(row)
    return coverage, records


def _receipt(root, case, model, status, pid, original, require_grid, record=None):
    folder = root/'cases'/case['id']
    if status in ('pending','partial'):
        _require(not (folder/'done.json').exists() and (folder.is_dir() == (status == 'partial')), folder,
                 'published coverage is stale; rebuild the original replication report')
        return
    rec = _read(folder/'done.json') if record is None else record
    _require((rec['case'],rec['d'],rec['seeds'],rec['task'],rec['span_kind']) ==
             (case['id'],case['d'],[0,1],case['task'],case['span_kind']), folder, 'invalid two-seed completion receipt')
    if not original or model != 'qwen2b':
        _require(rec['panel_sha256'] == pid, folder, 'receipt belongs to a different panel')
    if not original:
        states = rec['seed_statuses']
        _require(rec['model'] == model and len(states) == 2 and set(states) <= {'ok','excluded'} and
                 (status == 'scored') == (states == ['ok','ok']), folder, 'receipt and two-seed eligibility disagree')
    for rep in (0,1):
        dest = folder/f'seed-{rep}'
        _require((dest/'result.json').is_file(), dest, 'missing original seed result')
        if require_grid:
            _require((dest/'design.json').is_file(), dest, 'missing original seed design')
    if require_grid:
        _require((folder/'deletion/truth.npz').is_file(), folder, 'missing deletion grid on DEEL')


def _geometry(case, path):
    geom = case['geometry']
    for key in ('deletion_text_sha256','physical_partition_sha256'):
        hashes = {geom[m][key] for m in PAPER_MODELS}
        _require(len(hashes) == 1 and len(next(iter(hashes))) == 64, path,
                 f'{case["id"]} lacks a common tokenizer-certified {key}')


def _discover(runs, name, reference, live=False):
    original = name == 'original'
    refroot, refdata, stamp = reference
    config = refdata[2]
    root = runs/('deletion-matched-v1' if original else 'deletion-replication-v1')
    panel = _signed(root/'design/panel.json')
    pid, cases = panel['sha256'], panel['cases']
    _require(cases and panel['schema'] == 1 and panel['tokenizers'] == {m:get_model(m).revision for m in PAPER_MODELS},
             root, 'invalid design or tokenizer pins')
    records = None
    terminal = True
    if not original:
        status, state, terminal = _producer(root)
        if not live:
            _require(terminal,root,f"run is not terminal (clock={status}, stage={state['stage']})")
    # A deadline can end the source between published reports. The completion
    # receipts are authoritative in that case as well as during active fitting.
    published = original or not live or (terminal and state['stage'] == 'complete')
    if published:
        counts = _read(root/'report/counts.json')
        _require(counts['panel_sha256'] == pid, root, 'report panel checksum differs')
    if original:
        _require(pid == ORIGINAL_PANEL_SHA256 and panel['source'] == stamp, root,
                 'expected the original frozen 118-passage panel and Qwen source')
        cover_path = root/'report/passage_coverage.csv'
        coverage = _read_coverage(cover_path, cases, 'in_joint_table', {'scored','excluded'})
        expected = counts['scored_in_all_three']
        requested = planned = counts['planned_passages']
        histogram = counts['per_model']
    else:
        plan = _signed(root/'workload.json')
        requested = plan['requested_count']
        _require(panel['requested_count'] == requested and panel['shortfall'] == requested - len(cases) >= 0 and
                 panel['history']['extended'] == stamp and panel['dimensions'] == config['dimensions'],
                 root, 'replication workload, frozen panel or source history differ')
        if published:
            cover_path = root/'report/coverage.csv'
            coverage = _read_coverage(cover_path, cases, 'scored_in_all_three', {'scored','undefined','partial','pending'})
            expected, planned = counts['fully_scored_three_models'], counts['planned']
            histogram = counts['per_model_status']
            _require(counts['complete_three_model_seed_fits'] == expected * 3 * 2 * 7 * 8, root,
                     'reported baseline fit coverage differs from two seeds, seven methods and eight budgets')
        else:
            coverage, records = _live_coverage(root, cases)
            expected, planned = sum(r['scored_in_all_three'] for r in coverage), len(cases)
        if published and state['stage'] == 'complete':
            committed = {m:sum(r[m] in ('scored','undefined') for r in coverage) for m in PAPER_MODELS}
            matched = sum(all(r[m] in ('scored','undefined') for m in PAPER_MODELS) for r in coverage)
            _require(state['jointly_scored'] == expected and state['planned'] == planned and state['matched'] == matched and
                     state['completed_by_model'] == committed and state['panel_sha256'] == pid, root,
                     'final progress disagrees with reported coverage')
    selected = [c for c,r in zip(cases, coverage, strict=True) if r['scored_in_all_three']]
    _require(len(cases) == planned and len(selected) == expected and (selected or records is not None),
             root, 'joint paper denominator differs or is empty')
    for case in cases:
        _geometry(case, root)
    roots = {m:refroot if original and m == 'qwen2b' else root/m for m in PAPER_MODELS}
    base = {k:v for k,v in config.items() if k not in ('model','queue_sha256','hours')}
    protocols, source_versions = {}, set()
    for m, source in roots.items():
        qwen_reference = original and m == 'qwen2b'
        sealed = any(r[m] in ('scored','undefined') for r in coverage)
        q, rows, proto = (refdata if qwen_reference else
                          _model_files(source, m, execution_required=published or sealed))
        if published:
            _require(dict(Counter(r[m] for r in coverage)) == histogram[m], source, 'per-model coverage counts differ')
        if not qwen_reference:
            _require(q['panel_sha256'] == proto['panel_sha256'] == pid and list(rows) == [c['id'] for c in cases] and
                     all(proto.get(k) == v for k,v in base.items()), source, 'protocol or frozen queue differs')
            if original:
                state = _read(source/'progress.json')
                _require(state['stage'] == 'complete' and state['completed'] == planned and state['panel_sha256'] == pid and
                         proto['reference_protocol_sha256'] == stamp['protocol_sha256'], source, 'matched study is unfinished or mismatched')
            else:
                _require(proto['source_settings_sha256'] == stamp['protocol_sha256'] and proto['workload_sha256'] == plan['sha256'] and
                         proto['study'] == 'deletion-replication-v1', source, 'replication source settings differ')
                source_versions.add(proto['scientific_source_sha256'])
        for c,r in zip(cases,coverage,strict=True):
            projected = {k:v for k,v in c.items() if k != 'geometry'}
            if not qwen_reference:
                projected.update(c['geometry'][m])
            _require(rows.get(c['id']) == projected, source, f'queue projection differs for {c["id"]}')
            if records is not None and (m,c['id']) not in records:
                continue
            require_grid = r[m] == 'scored' if live and not original else r['scored_in_all_three']
            _receipt(source,c,m,r[m],pid,original,require_grid,
                     records.get((m,c['id'])) if records is not None else None)
        protocols[m] = identity(proto)
    if not original:
        _require(len(source_versions) == 1, root, 'models ran different versions of the replication code')
    provenance = dict(requested=requested, planned=planned, jointly_scored=expected, panel_sha256=pid,
                      protocols_sha256=protocols, qwen_reference=stamp, coverage_sha256=identity(coverage))
    provenance.update(source_terminal=terminal, coverage_source='published' if published else 'receipts')
    if not original:
        provenance.update(workload_sha256=plan['sha256'], scientific_source_sha256=source_versions.pop(), stop=status)
    return Cohort(name,pid,selected,roots,planned,coverage,provenance,cases)


def discover(work: Path, names=('original','replication'), *, live=False) -> dict[str,Cohort]:
    """Return frozen games plus the two-seed coverage of each model and their intersection."""
    runs = Path(work)/'runs'
    if not names or len(set(names)) != len(names) or not set(names) <= {'original','replication'}:
        raise ValueError(f'Unknown or repeated cohort selection: {names}')
    reference = _reference(runs)
    cohorts = {name:_discover(runs,name,reference,live=live) for name in names}
    if len(cohorts) == 2:
        previous = {r['case'] for r in cohorts['original'].coverage}
        _require(not any(r['case'] in previous for r in cohorts['replication'].coverage), runs,
                 'original and replication panels overlap')
    return cohorts
