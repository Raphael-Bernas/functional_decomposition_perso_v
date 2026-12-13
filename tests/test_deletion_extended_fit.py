import json

import numpy as np
import pytest

from deletion_extended_fit import _randomize, budgets_for, fit_extended_case
from deletion_report import diagnose
from frontier_store import arrays, save


def original_design(d):
    intact = np.arange(d + 2, dtype=int)
    baseline = intact.copy()
    baseline[1:-1] = -1
    return dict(anchors=[intact.tolist(), baseline.tolist()], baseline=baseline.tolist(), positions=list(range(1, d + 1)))


def test_independent_repeat_preserves_edit_game_and_shared_validation():
    meta = original_design(9)
    original_validation = np.zeros(128, dtype=int)
    same_meta, val = _randomize('passage', 9, meta, original_validation, 0)
    assert same_meta is meta and val is original_validation
    altered, new_val = _randomize('passage', 9, meta, original_validation, 1)
    repeated, repeated_val = _randomize('passage', 9, meta, original_validation, 1)
    np.testing.assert_array_equal(new_val, repeated_val)
    np.testing.assert_array_equal(altered['anchors'], repeated['anchors'])
    np.testing.assert_array_equal(altered['anchors'][0], meta['anchors'][0])
    np.testing.assert_array_equal(altered['baseline'], meta['baseline'])
    assert len(set(new_val)) > 1 and np.all(new_val <= 511)
    assert budgets_for(9) == tuple(range(128, 449, 64)) + (480,512)
    with pytest.raises(ValueError):
        budgets_for(12)


def test_d10_exact_support_reconstruction_keeps_intercept_out_of_count():
    retained = np.arange(1024)
    union = (1 << 9) | (1 << 3)
    effect = ((retained & union) == 0).astype(float)
    y = np.column_stack((.3 + .2*effect, .7 - .2*effect))
    stats,displays,targets = diagnose(y, y, retained, 'removed', compact=True)
    assert stats['nonzero'] == 1
    assert all(r['first_passing_terms'] == 1 for r in targets if r['basis'] == 'removed')
    assert all(r['score'] == pytest.approx(1.) for r in displays if r['basis'] == 'removed')


def test_shared_flat_game_checkpoint_and_reuse(tmp_path):
    source = tmp_path/'cases'/'example'/'deletion'
    dest = tmp_path/'replicates'/'1'
    save(source/'condition.json', dict(case='example',d=9))
    save(source/'intervention.json', original_design(9))
    ys = np.zeros((512,129))
    ys[:,0] = 1.
    val = np.arange(128)
    arrays(source/'truth.npz',dict(complete=True, m_local=np.arange(512), y_local=ys,
                                   physical_ids=np.arange(512), m_validation=val,y_validation=ys[val]))
    result = fit_extended_case(source, dest, 1, include_proxy=False)
    assert result['status'] == 'excluded' and result['fits'] == []
    design = json.loads((dest/'design.json').read_text())
    assert len(design['validation']) == 128
    assert fit_extended_case(source,dest,1,include_proxy=False) == result
    with pytest.raises(ValueError,match='configuration'):
        fit_extended_case(source,dest,0,include_proxy=False)
