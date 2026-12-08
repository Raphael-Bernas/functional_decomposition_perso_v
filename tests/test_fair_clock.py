import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

import fair_comparision as fair


def test_restart_counts_activity_without_charging_new_worker_downtime():
    stale = dict(seconds=130., active=True, updated=time.time()-100*3600,
                 reserved_seconds=430.)
    assert fair.restart_seconds(stale) == 430.
    assert fair.restart_seconds(dict(stale,active=False)) == 130.
    # Legacy active clocks cannot certify the stop time of an orphan worker.
    del stale['reserved_seconds']
    assert fair.restart_seconds(stale) == fair.LIMIT


@pytest.mark.parametrize('mode', ['clean', 'renewal_stalled', 'hard_deadline'])
def test_worker_owns_expiring_clock_and_inherited_lock(tmp_path, mode):
    script = """
import sys, time
from pathlib import Path
import fair_comparision as fair
import run
p, mode = Path(sys.argv[1]), sys.argv[2]
fair.CLOCK_INTERVAL = 5 if mode == 'renewal_stalled' else .05
fair.CLOCK_WINDOW = .7
start = time.monotonic()
deadline = start + (1.3 if mode == 'hard_deadline' else 30)
with fair.worker_clock(p, deadline, start+10):
    print('worker ready', flush=True)
    if mode == 'clean':
        time.sleep(1.)
    else:
        time.sleep(20)
"""
    clock = tmp_path/'clock.json'
    lockpath = tmp_path/'.lock'
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker = subprocess.Popen([sys.executable,'-c',script,str(clock),mode],
            cwd=Path(fair.__file__).parent, stdout=subprocess.PIPE, text=True,
            pass_fds=(lock.fileno(),))
    # Closing the parent's descriptor simulates losing the supervisor. The
    # worker must still exclude another run and maintain its own deadline.
    try:
        assert worker.stdout.readline().strip() == 'worker ready'
        first = json.loads(clock.read_text())
        with lockpath.open('a') as contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender,fcntl.LOCK_EX | fcntl.LOCK_NB)
            code = worker.wait(timeout=12)
            fcntl.flock(contender,fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = json.loads(clock.read_text())
        if mode == 'clean':
            assert code == 0 and not last['active']
            assert last['seconds'] > first['reserved_seconds']
            assert fair.restart_seconds(last) == last['seconds']
        else:
            assert code == -signal.SIGALRM and last['active']
            expected = first['reserved_seconds'] if mode=='renewal_stalled' else fair.LIMIT
            assert fair.restart_seconds(last) == pytest.approx(expected,abs=.01)
    finally:
        worker.kill()
        worker.wait()
