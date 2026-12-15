import fcntl
import json
from pathlib import Path
import socket

import pytest

from replication_health import MODELS, diagnosis, lock_state, summarize_receipts, worker_state, run


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))


def test_live_scored_denominator_requires_two_successes_on_all_models(tmp_path):
    panel = dict(sha256='frozen', cases=[{'id':k} for k in ('A','B','C')])
    for model in MODELS:
        for cid in ('A','B','C'):
            if (cid,model) == ('B','gemma-base'):
                continue
            folder = tmp_path/model/'cases'/cid
            statuses = ['ok','excluded'] if (cid,model) == ('C','llama') else ['ok','ok']
            for rep in (0,1):
                save(folder/f'seed-{rep}'/'result.json',{})
            save(folder/'done.json',dict(case=cid,model=model,seeds=[0,1],seed_statuses=statuses,panel_sha256='frozen'))
    counts, matched, recent = summarize_receipts(tmp_path,panel)
    assert counts == {'qwen2b':3,'llama':3,'gemma-base':2} and matched == 1 and recent
    (tmp_path/'llama/cases/A/seed-1/result.json').unlink()
    with pytest.raises(ValueError,match='missing seed'):
        summarize_receipts(tmp_path,panel)


def test_os_signals_and_stale_classification(tmp_path):
    lock = tmp_path/'.run.lock'
    assert lock_state(lock) == 'absent' and not lock.exists()
    with lock.open('w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert lock_state(lock) == 'held'
    assert lock_state(lock) == 'free'
    host = socket.gethostname()
    assert worker_state(42, host, tmp_path) == 'missing'
    proc = tmp_path/'42'
    proc.mkdir()
    (proc/'cmdline').write_bytes(b'/foo/python\0/some/replication_study.py\0--worker\0')
    assert worker_state(42,host,tmp_path) == 'matching'
    (proc/'cmdline').write_bytes(b'sleep\0')
    assert worker_state(42,host,tmp_path) == 'different or exited'
    assert worker_state(42,'other-host.example',tmp_path) == 'check on recorded host'
    clock=dict(active=True, status='running', updated=100)
    assert 'appears stale' in diagnosis(clock,'missing','free',False,200)
    assert 'updating' in diagnosis(clock,'matching','held',True,200)
    assert 'minute old' in diagnosis(clock,'matching','held',False,200)
    assert 'terminal state: complete' in diagnosis(dict(active=False,status='complete'),'missing','free',False,200)


def test_snapshot_does_not_invent_zero_receipts(tmp_path,capsys):
    save(tmp_path/'clock.json',dict(status='running',active=True,updated=100))
    save(tmp_path/'progress.json',dict(stage='working',host='other-host'))
    save(tmp_path/'report/counts.json',dict(fully_scored_three_models=330))
    save(tmp_path/'design/panel.json',dict(cases=[{'id':'one'}],sha256='x'))
    run(tmp_path,0)
    out = capsys.readouterr().out
    assert 'unavailable here' in out and 'count: 330' in out and 'from receipts: 0' not in out
