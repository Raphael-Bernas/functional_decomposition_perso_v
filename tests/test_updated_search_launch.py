import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile

from test_matched_launcher import executable


ROOT = Path(__file__).resolve().parents[1]


def test_cpu_launch_from_mac_uses_the_local_tested_revision(tmp_path):
    bin_dir = tmp_path/'bin'
    executable(bin_dir/'ssh', '#!/usr/bin/env python3\nimport sys,json\nprint(json.dumps(sys.argv[1:]))\n')
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    flag, host, block = json.loads(subprocess.check_output([ROOT/'start_updated_search.sh','deel14'],env=env))
    launch, after = block.split('\ntmux_status=$?\n',1)
    argv = shlex.split(launch)
    assert [flag,host] == ['-t','deel14']
    assert argv[:7] == ['tmux','new-session','-A','-s','deletion-updated-search','bash','-c']
    rev = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert argv[-2:] == [rev,'2']
    base = tmp_path/'home/VSC/functional_decomposition_perso_v'
    record = tmp_path/'executed'
    executable(base/'.venv/bin/python', '#!/bin/sh\ntest -z "$CUDA_VISIBLE_DEVICES" && echo "$*" > "$RECORD"\n')
    executable(bin_dir/'flock','#!/bin/sh\nexit 0\n')
    executable(bin_dir/'git','#!/bin/sh\ncase "$3" in fetch) test "$5" = paper-deletion-tradeoff-v1;; worktree) mkdir "$6";; rev-parse) echo "$REV";; *) exit 2;; esac\n')
    env.update(HOME=str(tmp_path/'home'),REV=rev,RECORD=str(record))
    subprocess.run(argv[5:], env=env, check=True)
    assert record.read_text().split() == ['-u','updated_search_study.py','--work-dir',str(base.parent/'token_decomposition_study_results'),'--workers','2']
    executable(bin_dir/'tmux','#!/bin/sh\nexit 1\n')
    post = subprocess.run(['bash','-c','tmux_status=0\n'+after],env=env,capture_output=True,text=True,check=True)
    assert 'Starting updated search' in post.stdout


def test_download_keeps_final_report_and_design_skips_grids_and_preserves_previous_on_failure(tmp_path):
    exe = ROOT/'download_deletion_results.sh'
    bin_dir = tmp_path/'bin'
    executable(bin_dir/'ssh','#!/bin/sh\nshift\nexec "$@"\n')
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(tmp_path/'home'))
    work = tmp_path/'home/VSC/token_decomposition_study_results/runs/deletion-replication-v1'
    files = {'report/counts.json':{'planned':900,'fully_scored_three_models':777},
             'clock.json':{'status':'complete','active':False},
             'progress.json':{'stage':'complete','jointly_scored':777},'workload.json':{},
             'design/panel.json':{},'llama/protocol.json':{},'llama/cases/large.json':{}}
    for path, data in files.items():
        dest = work/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(data))
    dest = tmp_path/'downloads'
    cmd = [exe,'deel14','replication',dest]
    result = subprocess.run(cmd,env=env,capture_output=True,text=True,check=True)
    assert '777' in result.stdout
    archive = dest/'deletion-replication-v1-results.tar.gz'
    with tarfile.open(archive) as f:
        assert 'llama/protocol.json' in f.getnames()
        assert 'llama/cases/large.json' not in f.getnames()
    saved = archive.read_bytes()
    (work/'clock.json').write_text('{"status":"running","active":true}')
    result = subprocess.run(cmd,env=env,capture_output=True,text=True)
    assert result.returncode and 'interim' in result.stderr and archive.read_bytes() == saved
    assert list(dest.iterdir()) == [archive]


def test_deadline_download_detects_a_stale_table_and_updated_download_accepts_completed(tmp_path):
    exe = ROOT/'download_deletion_results.sh'
    bin_dir = tmp_path/'bin'
    executable(bin_dir/'ssh','#!/bin/sh\nshift\nexec "$@"\n')
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(tmp_path/'home'))
    runs = tmp_path/'home/VSC/token_decomposition_study_results/runs'
    original = runs/'deletion-replication-v1'
    (original/'report').mkdir(parents=True)
    (original/'clock.json').write_text('{"active": false, "status": "time_limit"}')
    (original/'progress.json').write_text('{"stage": "fitting"}')
    (original/'report/counts.json').write_text('{"planned": 1, "fully_scored_three_models": 0}')
    (original/'report/coverage.csv').write_text('case,qwen2b,llama,gemma-base\nA,pending,pending,pending\n')
    (original/'llama/cases/A').mkdir(parents=True)
    (original/'llama/cases/A/done.json').write_text('{"seed_statuses":["ok","ok"]}')
    dest = tmp_path/'download'
    result = subprocess.run([exe,'deel14','replication',dest],env=env,capture_output=True,text=True)
    assert result.returncode and 'replication_study.py --report' in result.stderr and not list(dest.iterdir())
    updated = runs/'deletion-updated-search-v1'
    (updated/'report').mkdir(parents=True)
    for name in ('report/counts.json','report/paper.csv','plan.json'):
        (updated/name).write_text('{}')
    (updated/'progress.json').write_text('{"status":"complete"}')
    subprocess.run([exe,'deel14','updated',dest],env=env,capture_output=True,check=True)
    with tarfile.open(dest/'deletion-updated-search-v1-results.tar.gz') as f:
        assert {'report/paper.csv','plan.json','progress.json'} <= set(f.getnames())


def test_snapshot_download_while_active_has_own_name_and_includes_table_but_skips_staging(tmp_path):
    exe = ROOT/'download_deletion_results.sh'
    bin_dir = tmp_path/'bin'
    executable(bin_dir/'ssh','#!/bin/sh\nshift\nexec "$@"\n')
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(tmp_path/'home'))
    work = tmp_path/'home/VSC/token_decomposition_study_results/runs/deletion-updated-search-v1'
    for name in ('report/.report.lock','report/replication/paper.csv','report/tmp123/partial.csv',
                 'plan.json','source_panels.json','report/counts.json'):
        path = work/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('{}')
    (work/'progress.json').write_text('{"status":"waiting_for_replication"}')
    dest = tmp_path/'downloads'
    dest.mkdir()
    final = dest/'deletion-updated-search-v1-results.tar.gz'
    final.write_bytes(b'earlier final')
    subprocess.run([exe,'deel13','updated-snapshot',dest],env=env,capture_output=True,check=True)
    assert final.read_bytes() == b'earlier final'
    with tarfile.open(dest/'deletion-updated-search-v1-snapshot.tar.gz') as f:
        assert 'source_panels.json' in f.getnames() and 'report/replication/paper.csv' in f.getnames()
        assert 'report/tmp123/partial.csv' not in f.getnames()
