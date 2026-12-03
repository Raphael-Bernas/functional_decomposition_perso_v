from io import BytesIO
import json
import tarfile

import numpy as np
import pytest

from full_reference import export_reference, open_reference


def _baseline(path):
    def json_file(name, payload):
        destination = path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload))

    case = 'task-1'
    prefix = f'cases/{case}'
    json_file('plan.json', {
        'schema': 2,
        'model': {'model': 'toy/checkpoint'},
        'config': {'profiles': {'main': {'anchors': 2, 'holdout': 2, 'calibration': 2}}},
        'cases': [{'id': case, 'conditions': [{'profile': 'main', 'law': 'mask', 'grouping': 'position'}]}],
    })
    json_file('device.json', {'device': 'cpu', 'vocabulary': 10, 'model': 'toy/checkpoint'})
    progress = {'status': 'complete', 'jobs_completed': 1, 'jobs_total': 1, 'cases_completed': 1, 'cases_total': 1}
    json_file('progress.json', progress)
    json_file(f'{prefix}/complete.json', {'jobs': 1, 'statuses': {'epsilon': 1}})
    json_file(f'{prefix}/native.json', {'formatted': {'stable_id': case}, 'input_ids': [1, 2, 3]})
    json_file(f'{prefix}/banks/main-mask.json', {'active': [1], 'donor_law': 'mask'})
    rows = np.array([[1, 2, 3], [1, 4, 3]])
    np.savez_compressed(path / prefix / 'banks/main-mask.npz', anchors=rows, holdout=rows, calibration=rows)
    json_file(f'{prefix}/partitions/main-mask-position.json', {'groups': [[1]], 'audit': {'method': 'position'}})
    json_file(f'{prefix}/jobs/result.json', {'irrelevant': True})
    return progress, case


def test_reference_roundtrip_ignores_job_outputs_and_receipt_timing(tmp_path):
    source = tmp_path / 'source'
    progress, case = _baseline(source)
    reference = open_reference(source)
    (source / 'progress.json').write_text(json.dumps(progress | {'elapsed_seconds': 99}))
    output = export_reference(source, tmp_path / 'baseline.tar.gz')
    with tarfile.open(output, 'r:gz') as archive:
        assert not any('/jobs/' in name for name in archive.getnames())
    reopened = open_reference(output)
    assert reopened.fingerprint == reference.fingerprint
    assert list(reopened.cases) == [case]
    assert reopened.case_data(case)['input_ids'] == [1, 2, 3]
    rows, audit = reopened.bank(case, 'main', 'mask')
    np.testing.assert_array_equal(rows['anchors'], [[1, 2, 3], [1, 4, 3]])
    assert audit['active'] == [1]
    assert reopened.partition(case, 'main', 'mask', 'position') == (((1,),), {'method': 'position'})


def test_reference_rejects_incomplete_source_and_unsafe_tar(tmp_path):
    source = tmp_path / 'source'
    progress, _ = _baseline(source)
    (source / 'progress.json').write_text(json.dumps(progress | {'status': 'running'}))
    with pytest.raises(ValueError, match='completed baseline'):
        open_reference(source)
    destination = tmp_path / 'unsafe.tar.gz'
    with tarfile.open(destination, 'w:gz') as archive:
        member = tarfile.TarInfo('cases/../escaped')
        archive.addfile(member, BytesIO())
    with pytest.raises(ValueError, match='Unsafe archive member'):
        open_reference(destination)
