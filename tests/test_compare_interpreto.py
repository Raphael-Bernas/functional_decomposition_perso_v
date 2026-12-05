import csv
import json
import os

import numpy as np
import pytest

from compare_interpreto import pick_freeze_masks, prepare_interpreto, sensitivity, write_interpreto_report


def test_pick_freeze_design_pairs_all_but_one_bit():
    samples, d = 32, 4
    masks = pick_freeze_masks(d,samples,945)
    assert np.array_equal(masks,pick_freeze_masks(d,samples,945))
    a,b,*c = masks.reshape(d+2,samples)
    for i, block in enumerate(c):
        assert np.array_equal(block, (a & ~(1 << i)) | (b & (1 << i)))
    with pytest.raises(ValueError):
        pick_freeze_masks(2,7,945)


@pytest.fixture
def official_wheel():
    # Normal unit tests run offline. Supply the official wheel for the integration test.
    supplied = os.environ.get('INTERPRETO_WHEEL')
    if not supplied:
        pytest.skip('Set INTERPRETO_WHEEL to exercise the official release without network')
    return prepare_interpreto(wheel=supplied)


def test_integrity_rejects_another_artifact(tmp_path):
    file = tmp_path/'bad.whl'
    file.write_bytes(b'wrong version')
    with pytest.raises(ValueError,match='checksum'):
        prepare_interpreto(wheel=file)


def test_official_indices_on_additive_and_interaction_games(official_wheel):
    for cube, first, total in [([.1,.3,.5,.7],[.2,.8],[.2,.8]),
                               ([.1,.8,.8,.1],[0.,0.],[1.,1.])]:
        result = sensitivity(cube,128,22,official_wheel)
        for k, gold in [('first',first),('total',total)]:
            np.testing.assert_allclose(result['exact'][k],gold,atol=1e-12)
            np.testing.assert_allclose(result['estimates'][k],gold,atol=.009)
        assert result['design_rows'] == 512 and result['unique_coalitions'] == 4


def test_report_distinguishes_legacy_and_constant_games(tmp_path,official_wheel):
    jobs = tmp_path/'cases'/'a'/'jobs'
    jobs.mkdir(parents=True)
    spec = dict(case_id='a',task='test',law='uniform',grouping='position',group_count=2)
    for name,cube in [('old',None),('constant',[.2]*4),('varying',[.1,.3,.5,.7])]:
        job = dict(spec,grouping=name)
        if cube is not None:
            job['native_audit_cube'] = cube
        (jobs/(name+'.json')).write_text(json.dumps(job))
    out = write_interpreto_report(tmp_path,wheel=official_wheel)
    assert (out/'interpreto_sobol.png').read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    with (out/'interpreto_sobol_summary.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows)==5
    assert {r['status'] for r in rows} == {'cube_unavailable','constant_game','ok'}
    assert all(r['first_mae']=='' for r in rows if r['status'] != 'ok')
    assert all(r['first_top_agreement']=='1' for r in rows if r['status']=='ok')
