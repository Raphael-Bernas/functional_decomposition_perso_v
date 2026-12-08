"""Read-only, fail-closed reuse of complete fits from the original scaling study.

A compact CSV identifies candidate results. The source experiments' raw token
banks, partitions, selector masks and output coordinates establish a match.
Every archived timing remains labelled historical, even on identical hardware.
"""
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


PREDICTORS = frozenset(('sobol', 'spex', 'shapiq_kernel', 'shapiq_mc', 'shapiq_svarm',
                         'shapiq_ksii', 'shapiq_fsii', 'shapiq_fsii_sampled'))
PACKAGES = ('torch', 'numpy', 'shapiq', 'transformers', 'scipy', 'spacy')
PHASES = {'anchors', 'audit_anchors', 'holdout', 'calibration'}


def _json(path):
    return json.loads(path.read_text())


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


class LegacyResults:
    def __init__(self, scaling_dir, *, model, checkpoint, seed, batch, code, software,
                 device=None, hardware=None, dtype=None):
        self.directory = Path(scaling_dir)
        self.available = False
        self.reason = ''
        self.last_mismatch = ''
        try:
            self.plan = plan = _json(self.directory / 'plan.json')
            self.config = cfg = plan['config']
            _check(plan['schema'] == 1 and plan['target'] == 'top128_other', 'target/schema mismatch')
            _check(plan['model'] == cfg['model'] == model and plan['checkpoint'] == checkpoint,
                   'model or checkpoint mismatch')
            _check(cfg['seed'] == seed and cfg['batch'] == batch, 'seed or batch size mismatch')
            _check(bool(code) and plan['code'] == code, 'legacy code fingerprint mismatch')
            for name in PACKAGES:
                _check(name in software and software[name] == plan['software'][name],
                       f'{name} version mismatch')
            for key, expected in (('device', device), ('hardware', hardware), ('dtype', dtype)):
                if expected is not None:
                    _check(plan[key] == expected, f'{key} mismatch')
            self.jobs = {case['case_id']: case for case in plan['jobs']}
            _check(len(self.jobs) == len(plan['jobs']), 'duplicate planned case')
            self.available = True
        except (OSError, BadZipFile, KeyError, TypeError, ValueError) as exc:
            self.reason = str(exc)

    def match(self, case_id, spec, *, groups, banks, recipients, masks, top_ids, native_ids,
              d, length, coalition_budget, choice_ids=None, gold=None):
        """Return the raw game only when all checks pass. banks is BEFORE restrict()."""
        self.last_mismatch = ''
        if not self.available:
            self.last_mismatch = self.reason
            return None
        try:
            job = self.jobs[case_id]
            panel, law, grouping, density = spec
            _check(list(spec) in job['specs'], 'condition absent from original plan')
            case_dir = self.directory / 'cases' / case_id
            path = case_dir / '--'.join(spec)
            native = _json(case_dir / 'native.json')
            setup = _json(path / 'condition.json')
            _check(native['case_id'] == case_id and native['passage_id'] == job['passage_id'],
                   'native case/passage mismatch')
            for field, expected in (('case_id', case_id), ('passage_id', job['passage_id']),
                                    ('model', self.plan['model']), ('panel', panel), ('law', law),
                                    ('grouping', grouping), ('density', density), ('d', d),
                                    ('d_prime', len(groups)), ('L', length), ('status', 'ok'),
                                    ('coalition_budget', coalition_budget)):
                _check(setup[field] == expected, f'condition {field} mismatch')
            _check(setup['groups'] == [list(g) for g in groups], 'group membership/order mismatch')
            native_ids = np.asarray(native_ids)
            _check(native_ids.ndim == 1 and np.array_equal(native_ids, native['input_ids']),
                   'native token IDs mismatch')
            _check(len(top_ids) == len(set(top_ids)) == 128 and
                   np.array_equal(top_ids, native.get('reference_top_ids', native['top_ids'])),
                   'ordered top-128 token IDs mismatch')
            if choice_ids is not None:
                _check(np.array_equal(native['choice_ids'], choice_ids), 'answer token IDs mismatch')
            if gold is not None:
                _check(native['gold'] == gold, 'gold answer mismatch')
            positions = [pos for group in groups for pos in group]
            _check(positions and len(set(positions)) == len(positions) and
                   min(positions) >= 0 and max(positions) < len(native_ids), 'invalid token partition')
            bank_path = case_dir / 'banks' / ('--'.join((panel, law, density)) + '.npz')
            with np.load(bank_path, allow_pickle=False) as old:
                _check(set(old.files) == set(banks) == PHASES, 'bank phase mismatch')
                for phase in sorted(PHASES):
                    rows = np.asarray(banks[phase])
                    _check(rows.ndim == 2 and rows.shape[1] == len(native_ids) and
                           np.array_equal(rows, old[phase]), f'{phase} donor bank mismatch')
            recipients = np.asarray(recipients)
            _check(recipients.ndim == 2 and np.array_equal(recipients[0], native_ids),
                   'native recipient mismatch')
            masks = [int(m) for m in masks]
            full = (1 << len(groups)) - 1
            _check(masks and masks[-1] == full and len(set(masks)) == len(masks) and
                   all(0 < m <= full for m in masks), 'selector convention mismatch')
            # Only arrays needed for the common scientific metrics. The audit wall clock is separate.
            required = ('fit', 'fresh', 'correct', 'hybrid_truth', 'hybrid_choice_raw', 'choice',
                        'choice_raw', 'option_margin', 'recipients', 'mask_hex')
            with np.load(path / 'truth.npz', allow_pickle=False) as saved:
                truth = {key: saved[key] for key in required}
            _check(np.array_equal(truth['recipients'], recipients), 'edited recipients mismatch')
            _check([int(m, 16) for m in truth['mask_hex']] == masks, 'test selector masks mismatch')
            shape = (len(masks), len(recipients), 129)
            _check(truth['fit'].shape == truth['fresh'].shape == shape, 'truth shape mismatch')
            n_choices = len(native['choice_ids'])
            n_audit = len(banks['audit_anchors'])
            _check(truth['hybrid_truth'].shape == (*shape[:2], n_audit, 129) and
                   truth['hybrid_choice_raw'].shape == (*shape[:2], n_audit, n_choices) and
                   truth['choice'].shape == truth['choice_raw'].shape == (len(recipients), n_choices) and
                   truth['correct'].shape == truth['option_margin'].shape == (len(recipients),),
                   'correctness/individual-donor target shape mismatch')
            for name in ('fit', 'fresh', 'choice', 'choice_raw', 'option_margin', 'hybrid_truth',
                         'hybrid_choice_raw'):
                _check(np.isfinite(truth[name]).all(), f'nonfinite {name} truth')
            _check(np.allclose(truth['hybrid_truth'].mean(axis=2,dtype=np.float64),
                               truth['fresh'], rtol=1e-10, atol=1e-12),
                   'fresh truth differs from individual donor average')
            _check(np.array_equal(truth['correct'], truth['choice'].argmax(axis=-1)==native['gold']),
                   'correctness disagrees with archived gold answer')
            return MatchedCondition(path, setup, truth, self.config, self.directory / 'warmup.json')
        except (OSError, BadZipFile, KeyError, IndexError, TypeError, ValueError) as exc:
            self.last_mismatch = str(exc)
            return None


class MatchedCondition:
    def __init__(self, path, setup, truth, config, warmup_file):
        self.warmup_file = warmup_file
        self.path = path
        self.setup = setup
        self.truth = truth
        self.config = config

    def _prediction(self, method, order):
        with np.load(self.path / f'{method}-{order}-pred.npz', allow_pickle=False) as f:
            prediction = f['prediction']
        _check(prediction.shape == self.truth['fit'].shape and np.isfinite(prediction).all(),
               'prediction invalid for matched game')
        return prediction

    def prediction(self, method, order):
        if method not in PREDICTORS or not 1 <= order <= min(5, self.setup['d_prime']):
            return None
        try:
            return self._prediction(method, order)
        except (OSError, BadZipFile, KeyError, TypeError, ValueError, PackageNotFoundError):
            return None

    def record(self, method, order):
        """Return comparable fidelity and cost provenance. Do not copy failed/partial fits."""
        from run import seed_for
        predictor = method in PREDICTORS
        if predictor:
            if method not in self.config['methods'] or order not in self.config.get('orders', range(1, 6)):
                return None
            if not 1 <= order <= self.setup['d_prime']:
                return None
        elif (method, order) != ('interpreto_matched', 0):
            return None
        try:
            record = _json(self.path / f'{method}-{order}.json')
            spec = [self.setup[k] for k in ('panel', 'law', 'grouping', 'density')]
            seed = seed_for(self.config['seed'], self.setup['case_id'], spec) % 2**32
            _check(record['status'] == 'ok' and (record['method'], record['order'], record['seed']) ==
                   (method, order, seed), 'fit identity/status mismatch')
            _check(np.isfinite(record['seconds']) and record['seconds'] >= 0, 'invalid historical time')
            if method == 'spex':
                warmup = _json(self.warmup_file)
                _check(warmup['sparse_transform'] == version('sparse-transform') and
                       warmup['shapiq'] == version('shapiq'), 'SPEX backend version mismatch')
            if predictor:
                from scaling_eval import evaluate_prediction
                prediction = self._prediction(method, order)
                scores = evaluate_prediction(self.truth['fit'], self.truth['fresh'], prediction,
                                             self.truth['correct'])
                # Historical summary must identify the same outputs on the same held-out rows.
                for part in ('fit','fresh','endpoint'):
                    for metric in ('r2', 'rmse'):
                        new = scores[part].get(metric)
                        old = record['scores'][part].get(metric)
                        _check((new is None and old is None) or
                               (new is not None and old is not None and
                                np.isclose(new, old, rtol=1e-8, atol=1e-12)),
                               f'{part} {metric} differs from stored predictions')
                record['scores'] = scores
            else:
                _check(record['samples'] == self.config['sobol_samples'], 'Sobol sample count mismatch')
                for kind in ('first','total'):
                    values = np.asarray(record[kind])
                    _check(values.shape == (self.setup['d_prime'],) and np.isfinite(values).all(),
                           'invalid Interpreto indices')
            return dict(record, source='legacy_scaling', timing_comparable=False,
                        historical_seconds=record['seconds'],
                        historical_total_seconds=record['seconds'] + self.setup['setup_seconds'])
        except (OSError, BadZipFile, KeyError, TypeError, ValueError, PackageNotFoundError):
            return None
