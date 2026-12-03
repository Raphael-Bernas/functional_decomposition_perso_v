"""Run, monitor, or resume a study with a hard wall-clock limit."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from models import MODEL_NAMES


ROOT = Path(__file__).resolve().parent
STATE = "launcher.json"
LOCK = "launcher.lock"
PROGRESS = "progress.json"
ACTIVE = {"starting", "running", "stopping"}


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def publish(results: Path, state: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=results,
                                     prefix=".launcher-", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(state, stream, indent=2)
        stream.write("\n")
    temporary.replace(results / STATE)
    with (results / "launch_events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(state) + "\n")


def lock_available(results: Path) -> bool:
    try:
        with (results / LOCK).open("rb") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return True
    except BlockingIOError:
        return False
    return True


def status(results: Path, state: dict | None = None, *, elapsed: float | None = None) -> dict:
    state = state.copy() if state is not None else read_json(results / STATE)
    worker = read_json(results / PROGRESS)
    if not state:
        return {"state": "no launch recorded", "worker": worker}
    if elapsed is None:
        elapsed = state.get("elapsed_seconds")
        if state["state"] in ACTIVE:
            elapsed = max(0.0, time.time() - state["started_epoch"])
            if lock_available(results):
                state["state"] = "supervisor no longer running"
    state["elapsed_seconds"] = round(elapsed, 1) if elapsed is not None else None
    state["seconds_to_hard_deadline"] = (
        round(max(0.0, state["deadline_epoch"] - time.time()), 1)
        if state["state"] in ACTIVE else None
    )
    state["worker"] = worker
    estimated = worker.get("estimated_remaining_seconds")
    completed = worker.get("jobs_completed")
    total = worker.get("jobs_total")
    initial = state.get("jobs_completed_before_launch", 0)
    if (estimated is None and elapsed is not None and isinstance(completed, int)
            and isinstance(total, int) and completed > initial):
        estimated = elapsed * max(total - completed, 0) / (completed - initial)
    state["estimated_remaining_seconds"] = round(estimated, 1) if isinstance(estimated, (int, float)) else None
    return state


def signal_group(process: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def supervise(args: argparse.Namespace, results: Path, lock) -> int:
    started = time.time()
    started_monotonic = time.monotonic()
    limit = args.hours * 3600
    deadline = started + limit
    grace = min(20.0, limit * 0.1)
    command = [sys.executable, "-u", str(ROOT / "run.py"),
               "--config", str(args.config.resolve()), "--data-dir", str(args.data_dir.resolve()),
               "--model-dir", str(args.model_dir.resolve()), "--results-dir", str(results),
               "--device", args.device, "--deadline-epoch", repr(deadline)]
    for name in ("model", "dtype", "batch_size", "reference_run", "reference_limit", "scratch_dir"):
        if (value := getattr(args, name)) is not None:
            command.extend(["--" + name.replace("_", "-"), str(value)])
    state = {
        "state": "starting", "supervisor_pid": os.getpid(), "worker_pid": None,
        "started_epoch": started, "deadline_epoch": deadline, "hours": args.hours,
        "jobs_completed_before_launch": read_json(results / PROGRESS).get("jobs_completed") or 0,
        "command": command,
    }
    stop_signal = None

    def request_stop(sig, _frame):
        nonlocal stop_signal
        stop_signal = sig

    previous_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    publish(results, state)
    process = None
    reason = None
    try:
        with (results / "worker.log").open("a", encoding="utf-8") as log:
            log.write(f"\n--- Worker launch at epoch {started:.6f} ---\n")
            log.flush()
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, pass_fds=(lock.fileno(),))
        state.update(state="running", worker_pid=process.pid)
        publish(results, state)
        print(f"Started worker {process.pid}. Follow {results / 'worker.log'} or use --status.", flush=True)
        next_report = started_monotonic + 60
        stop_deadline = None
        while process.poll() is None:
            now = time.monotonic()
            remaining = min(deadline - time.time(), started_monotonic + limit - now)
            if remaining <= 0 or (stop_deadline is not None and now >= stop_deadline):
                reason = reason or "deadline"
                signal_group(process, signal.SIGKILL)
                break
            if reason is None and (stop_signal or remaining <= grace):
                reason = "interrupted" if stop_signal else "deadline"
                stop_deadline = now + min(grace, remaining)
                state.update(state="stopping", stop_reason=reason)
                signal_group(process, signal.SIGTERM)
                publish(results, state)
            if now >= next_report:
                live = status(results, state, elapsed=now - started_monotonic)
                worker = live["worker"]
                jobs = f"{worker.get('jobs_completed', '?')}/{worker.get('jobs_total', '?')}"
                eta = live["estimated_remaining_seconds"]
                remaining_text = f" Estimated {eta / 3600:.2f} h remaining." if eta is not None else ""
                print(f"{live['elapsed_seconds'] / 3600:.2f} h elapsed. {jobs} jobs completed.{remaining_text}",
                      flush=True)
                next_report = now + 60
            wait = min(0.25, remaining)
            if stop_deadline is not None:
                wait = min(wait, stop_deadline - now)
            else:
                wait = min(wait, max(0.0, remaining - grace))
            time.sleep(max(0.0, wait))
        code = process.wait()
        signal_group(process, signal.SIGKILL)
        if reason == "deadline":
            return_code = 124
        elif reason == "interrupted":
            return_code = 128 + stop_signal
        else:
            return_code = code if code >= 0 else 128 - code
        state["state"] = reason or ("finished" if code == 0 else "failed")
        state["worker_returncode"] = code
    except Exception as error:
        state.update(state="failed", error=str(error))
        raise
    finally:
        if process is not None and process.poll() is None:
            signal_group(process, signal.SIGKILL)
            process.wait()
        state.update(ended_epoch=time.time(), elapsed_seconds=round(time.monotonic() - started_monotonic, 3))
        publish(results, state)
        for sig, previous in previous_handlers.items():
            signal.signal(sig, previous)
    print(f"Study {state['state']}. Worker exit {state['worker_returncode']}.", flush=True)
    return return_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="Read the latest launcher and worker progress")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--reference-run", type=Path, help="Reuse a completed run's inputs for full-width matching")
    parser.add_argument("--reference-limit", type=int, help="Pilot on the first prompts from the reference run")
    parser.add_argument("--scratch-dir", type=Path, help="Local scratch space for full-width component spill")
    parser.add_argument("--hours", type=float, default=14.0, help="Deadline in hours, up to 24")
    args = parser.parse_args(argv)
    results = args.results_dir.resolve()
    if args.status:
        print(json.dumps(status(results), indent=2))
        return 0
    if results.is_relative_to(ROOT):
        parser.error("--results-dir must be outside the study code directory")
    if args.config is None or args.data_dir is None or args.model_dir is None:
        parser.error("--config, --data-dir, and --model-dir are required to launch")
    if not math.isfinite(args.hours) or not 0 < args.hours <= 24:
        parser.error("--hours must be greater than zero and at most 24")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.config.is_file() or not args.data_dir.is_dir() or not args.model_dir.is_dir():
        parser.error("Expected an existing config file, data directory, and model directory")
    results.mkdir(parents=True, exist_ok=True)
    with (results / LOCK).open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A launch already holds the run lock in {results}")
        return supervise(args, results, lock)


if __name__ == "__main__":
    raise SystemExit(main())
