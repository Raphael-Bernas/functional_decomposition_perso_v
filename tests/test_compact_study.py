import fcntl
import pytest

import compact_study as cli
from run import save_json, sha_file
from test_compact_plan import saved_pilot


@pytest.fixture
def calibration(tmp_path):
    base = tmp_path/'runs'/cli.VERSION
    pilot = base/'gemma'/'pilot'
    manifest, refused = saved_pilot(pilot)
    save_json(base/'passages.json', manifest)
    refused.update(manifest_sha256=sha_file(base/'passages.json'), code=cli.code_fingerprint(),
                   config={'batch':16,'coalitions':1024})
    save_json(base/'workload.json', refused)
    save_json(pilot/'progress.json', {'status':'complete'})
    save_json(pilot/'plan.json', dict(model='gemma', device='cuda', code=refused['code'],
                                     config=refused['config'] | {'model':'gemma','legacy':True}))
    return tmp_path, base, refused


def test_preview_install_and_launch_share_one_plan(calibration, monkeypatch):
    work, base, original = calibration
    original_bytes = (base/'workload.json').read_bytes()
    assert cli.main(['--work-dir',str(work)]) == 0
    assert (base/'workload.json').read_bytes() == original_bytes
    assert not (base/'workload.before-compact.json').exists()
    assert cli.main(['--work-dir',str(work),'--freeze']) == 0
    assert cli.read_json(base/'workload.before-compact.json') == original
    new = cli.read_json(base/'workload.json')
    assert new['status'] == 'ready' and new['estimated_total_hours'] <= 50
    assert original['code'] == new['code'] and original['config'] == new['config']
    save_json(base/'qwen'/'scaling'/'plan.json', {'jobs': new['cases']})
    calls = []
    monkeypatch.setattr(cli.os,'execv',lambda _, command:calls.append(command))
    with (base/'qwen'/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cli.main(['--work-dir',str(work),'--launch']) == 0
    assert cli.read_json(base/'workload.json') == new
    assert calls == [[cli.sys.executable,'-u',str(cli.ROOT/'scaling.py'),'gemma','--device','cuda',
                      '--profile','scaling','--work-dir',str(work),'--batch-size','16']]


@pytest.mark.parametrize('obstacle',['changed_manifest','changed_settings','active_worker','prior_production','over_budget'])
def test_no_overwrite_when_replanning_is_impossible(calibration, obstacle):
    work, base, original = calibration
    refused = base/'workload.json'
    backup = base/'workload.before-compact.json'
    if obstacle == 'changed_manifest':
        save_json(base/'passages.json',{})
    elif obstacle == 'changed_settings':
        plan = base/'gemma'/'pilot'/'plan.json'
        save_json(plan, cli.read_json(plan) | {'config':{}})
    elif obstacle == 'prior_production':
        save_json(base/'llama'/'scaling'/'plan.json',{})
    elif obstacle == 'over_budget':
        original['study_overhead_allowance_seconds'] = 51*3600
        save_json(refused, original)
    with (base/'gemma'/'.lock').open('a') as lock:
        if obstacle == 'active_worker':
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if obstacle == 'over_budget':
            assert cli.main(['--work-dir',str(work),'--launch']) == 2
        else:
            with pytest.raises(SystemExit) as exc:
                cli.main(['--work-dir',str(work),'--freeze'])
            assert exc.value.code == 1
    assert cli.read_json(refused) == original and not backup.exists()
