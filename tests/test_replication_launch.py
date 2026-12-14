import os
from pathlib import Path
import shlex
import subprocess
import json
from test_matched_launcher import executable


def test_replication_uses_one_tmux_session_one_gpu_and_all_model_driver(tmp_path):
    root=Path(__file__).resolve().parents[1]
    command=root/'start_deletion_replication.sh'
    bin_dir=tmp_path/'bin'
    executable(bin_dir/'ssh','#!/usr/bin/env python3\nimport sys,json\nprint(json.dumps(sys.argv[1:]))\n')
    env=dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    flag, host, block=json.loads(subprocess.check_output([command,'deel16','1'],text=True,env=env))
    argv=shlex.split(block)
    assert [flag,host]==['-t','deel16'] and argv[:7]==['tmux','new-session','-A','-s','deletion-replication-48h','bash','-c']
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    assert argv[-2:]==[rev,'1']
    base=tmp_path/'home/VSC/functional_decomposition_perso_v'
    record=tmp_path/'called'
    executable(base/'.venv/bin/python','#!/bin/sh\necho "$CUDA_VISIBLE_DEVICES $*" > "$RECORD"\n')
    executable(base/'.venv-proxy/bin/python','#!/bin/sh\nexit 0\n')
    executable(bin_dir/'flock','#!/bin/sh\nexit 0\n')
    executable(bin_dir/'git','#!/bin/sh\ncase "$3" in fetch) test "$5" = paper-deletion-tradeoff-v1;; worktree) mkdir "$6";; rev-parse) echo "$REV";; *) exit 2;; esac\n')
    env.update(HOME=str(tmp_path/'home'),RECORD=str(record),REV=rev)
    subprocess.run(argv[5:],text=True,env=env,check=True)
    assert record.read_text().split()==['1','-u','replication_study.py','--work-dir',str(base.parent/'token_decomposition_study_results')]
