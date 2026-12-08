import json

import numpy as np
import pytest

from fair_reuse import LegacyResults, PACKAGES
from run import seed_for
from scaling_eval import evaluate_prediction


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def archive(tmp_path):
    case_id = 'text-17'
    spec = ['all', 'mask', 'position', 'standard']
    code = {'scaling.py':'original'}
    software = dict.fromkeys(PACKAGES, 'test')
    arguments = dict(model='gemma', checkpoint='abc', device='cuda', hardware='L40S',
                     dtype='bf16', code=code, software=software, seed=13, batch=16)
    cfg = dict(model='gemma', seed=13, batch=16, methods=['shapiq_kernel'], sobol_samples=32)
    plan = dict(schema=1, target='top128_other', config=cfg, model='gemma', checkpoint='abc',
                device='cuda', hardware='L40S', dtype='bf16', code=code, software=software,
                jobs=[dict(case_id=case_id, passage_id='text', specs=[spec])])
    save(tmp_path/'plan.json', plan)
    case = tmp_path/'cases'/case_id
    native = [24, 2, 8, 1]
    groups = [[1], [3]]
    save(case/'native.json', dict(case_id=case_id, passage_id='text', input_ids=native,
                                  top_ids=list(range(128)), choice_ids=[0, 1], gold=0))
    path = case/'--'.join(spec)
    config = dict(zip(('panel','law','grouping','density'),spec))
    config.update(case_id=case_id, model='gemma', passage_id='text', d=2, d_prime=2, L=5,
                  status='ok', groups=groups, coalition_budget=1024, setup_seconds=.25)
    save(path/'condition.json', config)
    (case/'banks').mkdir()
    anchors = np.array([native, [24, 10, 8, 9]])
    holdout = np.array([[24, 11, 8, 4], [24, 12, 8, 5]])
    banks = dict(anchors=anchors, holdout=holdout, calibration=holdout, audit_anchors=anchors)
    np.savez(case/'banks'/'all--mask--standard.npz', **banks)
    recipients = np.vstack([native, holdout])
    truth = np.zeros((3, 3, 129))
    truth[:,:,:3] = np.eye(3)[:, None, :]
    correct = np.ones(3, dtype=bool)
    choice = np.tile([.6,.4],(3,1))
    np.savez(path/'truth.npz', fit=truth, fresh=truth, correct=correct, choice=choice,
             hybrid_truth=np.repeat(truth[:,:,None], 2, axis=2),
             hybrid_choice_raw=np.ones((3,3,2,2))*.5, choice_raw=choice,
             recipients=recipients, option_margin=choice[:,0]-choice[:,1],
             mask_hex=np.array(['0x1','0x2','0x3']))
    np.savez(path/'shapiq_kernel-1-pred.npz',prediction=truth)
    seed=seed_for(13,case_id,spec) % 2**32
    record=dict(status='ok', method='shapiq_kernel', order=1, seed=seed,
                seconds=1.5, scores=evaluate_prediction(truth,truth,truth,correct))
    save(path/'shapiq_kernel-1.json',record)
    save(path/'interpreto_matched-0.json',dict(status='ok',method='interpreto_matched',order=0,
                                                seed=seed,seconds=.1,samples=32,first=[.1,.2],total=[.2,.3]))
    match = dict(groups=groups, banks=banks, recipients=recipients, masks=[1,2,3], top_ids=list(range(128)),
                 native_ids=native, d=2, length=5, coalition_budget=1024, choice_ids=[0,1], gold=0)
    return tmp_path, arguments, case_id, spec, match


def test_reuse_only_identical_predictors_and_label_original_timings(archive):
    path, args, cid, spec, cond = archive
    old = LegacyResults(path, **args)
    assert old.available
    game = old.match(cid,spec,**cond)
    assert game is not None, old.last_mismatch
    record = game.record('shapiq_kernel',1)
    assert record['scores']['fresh']['r2']==1
    assert record['historical_total_seconds']==1.75 and not record['timing_comparable']
    assert game.record('lattice',1) is None
    assert game.record('shapiq_kernel',2) is None
    totals = game.record('interpreto_matched',0)
    assert totals['total']==[.2,.3] and 'scores' not in totals


@pytest.mark.parametrize('change', ['donor','calibration','top','groups','masks','native','budget','recipients','answers'])
def test_changed_games_cannot_reuse_old_report(archive, change):
    path, args, cid, spec, cond = archive
    if change in ('donor','calibration'):
        phase = 'audit_anchors' if change=='donor' else 'calibration'
        cond['banks'] = dict(cond['banks'])
        cond['banks'][phase] = cond['banks'][phase]+1
    elif change=='top':
        cond['top_ids'] = cond['top_ids'][::-1]
    elif change=='groups':
        cond['groups'] = cond['groups'][::-1]
    elif change=='masks':
        cond['masks']=[2,1,3]
    elif change=='native':
        cond['native_ids']=[99,2,8,1]
    elif change=='budget':
        cond['coalition_budget']=2048
    elif change=='answers':
        cond['choice_ids']=[1,0]
    else:
        cond['recipients']=cond['recipients'].copy()
        cond['recipients'][1,0] += 1
    old = LegacyResults(path, **args)
    assert old.match(cid,spec,**cond) is None and old.last_mismatch


def test_reject_changed_prediction_and_compact_only(archive):
    path, args, cid, spec, cond = archive
    old = LegacyResults(path, **args)
    matched=old.match(cid,spec,**cond)
    np.savez(matched.path/'shapiq_kernel-1-pred.npz',prediction=1-matched.truth['fit'])
    assert matched.record('shapiq_kernel',1) is None
    (matched.path/'truth.npz').unlink()
    assert old.match(cid,spec,**cond) is None
    assert not LegacyResults(path, **(args | {'checkpoint':'other'})).available
    assert not LegacyResults(path, **(args | {'code':{'scaling.py':'different'}})).available
