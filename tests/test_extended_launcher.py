"""Exercise the Mac wrapper and remote shell quoting without contacting the cluster."""
import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('script,model,gpu,session', [
    ('llama','llama','1','llama-deletion-7h'),
    ('qwen','qwen2b','0','qwen-deletion-7h'),
])
def test_model_specific_tmux_launch(tmp_path, script, model, gpu, session):
    ssh = tmp_path / 'ssh'
    ssh.write_text('#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    ssh.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    for args, host, selected_gpu in (([], 'deel16', gpu), (['deel10','2'],'deel10','2')):
        output = subprocess.check_output([ROOT/f'start_extended_{script}.sh',*args], env=env, text=True)
        flags, ssh_host, command = json.loads(output)
        assert (flags, ssh_host) == ('-t', host)
        fields = shlex.split(command)
        assert fields[:7] == ['tmux','new-session','-A','-s',session,'bash','-c']
        assert fields[8:10] == [session, model]
        assert fields[-1] == selected_gpu
        subprocess.run(['bash','-n','-c',fields[7]], check=True)
        assert 'extended_deletion.py --model "$model"' in fields[7]
        assert 'export CUDA_VISIBLE_DEVICES=$3' in fields[7]
        assert 'code="$base-deletion-$model-' in fields[7]
        assert 'deletion-extended-v1/$model' in fields[7]
