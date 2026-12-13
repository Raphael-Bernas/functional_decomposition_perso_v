"""Exercise the local SSH arguments and the remote tmux bootstrap without a GPU."""
import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / 'start_matched_deletion.sh'


def executable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


@pytest.mark.parametrize('args,model,host,gpu', [
    (['llama'], 'llama', 'deel16', '1'),
    (['gemma-base', 'deel17', '1'], 'gemma-base', 'deel17', '1'),
    (['gemma'], 'gemma-base', 'deel16', '0'),
])
def test_matched_remote_command(tmp_path, args, model, host, gpu):
    tools = tmp_path / 'bin'
    executable(tools / 'ssh', '#!/usr/bin/env python3\nimport sys,json\nprint(json.dumps(sys.argv[1:]))\n')
    env = dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}")
    option, target, tmux_command = json.loads(subprocess.check_output([LAUNCH, *args], env=env, text=True))
    assert (option, target) == ('-t', host)
    session = f'{model}-deletion-matched'
    argv = shlex.split(tmux_command)
    assert argv[:7] == ['tmux', 'new-session', '-A', '-s', session, 'bash', '-c']
    assert argv[8:10] == [session, model]
    revision = argv[10]
    assert revision == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    assert argv[11:] == [gpu]

    # Emulate an existing remote checkout and healthy shared estimator environments.
    # The mock model runner records exactly what would start on the selected GPU.
    home = tmp_path / 'home'
    base = home / 'VSC/functional_decomposition_perso_v'
    work = home / 'VSC/token_decomposition_study_results'
    runner = '''#!/usr/bin/env python3
import json, os, sys
if sys.argv[1] != "-c":
    with open(os.environ["RECEIPT"], "w") as f:
        threads = [os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")]
        json.dump([os.environ["CUDA_VISIBLE_DEVICES"], threads, os.getcwd(), sys.argv[1:]], f)
'''
    executable(base / '.venv/bin/python', runner)
    executable(base / '.venv-proxy/bin/python', runner)
    executable(tools / 'git', '''#!/usr/bin/env bash
set -eu
case "$3" in
    fetch) [[ "$4" == origin && "$5" == paper-deletion-tradeoff-v1 ]] ;;
    worktree) [[ "$4" == add && "$5" == --detach && "$7" == "$REV" ]] && mkdir "$6" ;;
    rev-parse) echo "$REV" ;;
    *) exit 5 ;;
esac
''')
    executable(tools / 'flock', '#!/usr/bin/env bash\nexit 0\n')
    receipt = tmp_path / 'receipt.json'
    env.update(HOME=str(home), REV=revision, RECEIPT=str(receipt))
    launched = subprocess.run(argv[5:], env=env, capture_output=True, text=True)
    assert launched.returncode == 0, launched.stdout + launched.stderr
    output = work / 'runs/deletion-matched-v1' / model
    assert (output / 'worker.log').exists()
    assert json.loads(receipt.read_text()) == [
        gpu, ['1'] * 4, str(base) + f'-matched-{model}-{revision[:12]}',
        ['-u', 'matched_deletion.py', '--model', model, '--work-dir', str(work)],
    ]
    (base / '.venv-proxy/bin/python').unlink()
    receipt.unlink()
    missing = subprocess.run(argv[5:], env=env, capture_output=True, text=True)
    assert missing.returncode != 0 and "Cannot find Qwen's estimator environment" in missing.stdout
    assert not receipt.exists()


@pytest.mark.parametrize('args', [['gemma-it'], ['llama', 'deel16', '-1']])
def test_invalid_arguments_rejected_before_connection(args):
    assert subprocess.run([LAUNCH, *args], capture_output=True).returncode == 2
