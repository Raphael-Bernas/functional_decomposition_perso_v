"""48-hour paper benchmark. Calibrate each CUDA device, freeze once, run one model per invocation."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from frontier_freeze import calibrate, checked, write_once
from frontier_store import save
from paper_workload import CAL_SECONDS, MODELS, ROOT, TARGET_HOURS, freeze, hydrate, packaged, prior


def prepare(model, work, bundle):
    from assets import checkpoint_path, fetch_file, prepare_data
    from compare_interpreto import prepare_interpreto
    from scaling_data import SOURCES
    source=packaged()
    bundle.mkdir(parents=True,exist_ok=True)
    with (bundle/'assets.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prepare_data(work/'data',work/'lexicons')
        name='eraser_multirc.tar.gz'
        url,digest=SOURCES[name]
        fetch_file(url,work/'data'/name,digest)
        materialized=bundle/'pilot_costs.json'
        if materialized.exists():
            if checked(materialized).get('cost_source')!=source['sha256']:
                raise ValueError('Existing public inputs use a different pilot timing profile')
        else:
            write_once(materialized,hydrate(source,work))
        os.environ['INTERPRETO_WHEEL']=str(prepare_interpreto(cache_dir=work/'downloads'))
    checkpoint_path(work,model,download=True)


def supervise_calibration(a,bundle):
    """Charge each invocation to the same per-model ledger, including cache preparation."""
    bundle.mkdir(parents=True,exist_ok=True)
    result=bundle/f'{a.model}-calibration.json'
    ledger=bundle/f'{a.model}-calibration-clock.json'
    with (bundle/f'{a.model}-calibration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev=json.loads(ledger.read_text()) if ledger.exists() else {}
        if result.exists():
            rec=checked(result)
            if (rec['device']!='cuda' or rec['batch_size']!=a.batch_size or
                    rec['source']!=checked(bundle/'pilot_costs.json')['sha256']):
                raise ValueError('Existing calibration differs in manifest, device or batch size')
            if not prev or prev.get('status')=='time_limit':
                raise ValueError('Calibration artifact lacks a valid time ledger')
            if prev.get('active'):
                save(ledger,dict(prev,seconds=prev['reserved_seconds'],active=False,status='complete',pid=None))
            elif prev.get('status')!='complete':
                raise ValueError('Previous calibration exited before recording success')
            print(f"Calibration available: {rec['hardware']}, {rec['elapsed_seconds']/60:.1f} min")
            return 0
        cmd=[sys.executable,'-u',str(ROOT/'paper_run.py'),'_calibrate',a.model,
             '--work-dir',str(a.work_dir),'--batch-size',str(a.batch_size)]
        return bounded(cmd,ledger,CAL_SECONDS,lock)


def bounded(cmd,ledger,limit,lock):
    """Run a process group within its cumulative active-time allowance, including retries."""
    prev=json.loads(ledger.read_text()) if ledger.exists() else {}
    spent=prev.get('reserved_seconds',0)
    if spent>=limit: raise ValueError(f'Active allowance exhausted: {ledger}')
    start=time.monotonic()
    end=start+limit-spent
    env=os.environ.copy()
    env.update(PAPER_PARENT=str(os.getpid()),PAPER_END=str(end),PYTHONUNBUFFERED='1')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[k]='1'
    def record(active,status,pid=None):
        used=min(limit,spent+time.monotonic()-start)
        save(ledger,dict(status=status,active=active,pid=pid,seconds=used,
            reserved_seconds=min(limit,used+5) if active else used,limit_seconds=limit,updated=time.time()))
    record(True,'starting')
    proc=subprocess.Popen(cmd,env=env,start_new_session=True,pass_fds=(lock.fileno(),))
    status='failed'
    try:
        while proc.poll() is None and time.monotonic()<end:
            record(True,'running',proc.pid)
            try: proc.wait(timeout=min(4,max(0,end-time.monotonic())))
            except subprocess.TimeoutExpired: pass
        if proc.poll() is None or proc.returncode!=0 and time.monotonic()>=end-.5:
            status='time_limit'
        elif proc.returncode==0:
            status='complete'
    finally:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError): os.killpg(proc.pid,signal.SIGTERM)
            try: proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        record(False,status)
    return 0 if status=='complete' else proc.returncode or 1


def child_watchdog():
    parent=int(os.environ['PAPER_PARENT']); end=float(os.environ['PAPER_END'])
    def watchdog():
        while os.getppid()==parent and time.monotonic()<end: time.sleep(.25)
        os.killpg(os.getpgrp(), signal.SIGTERM)
    threading.Thread(target=watchdog,daemon=True).start()
    return end


def calibration_worker(a,bundle):
    end=child_watchdog()
    prepare(a.model,a.work_dir,bundle)
    print(calibrate(a.model,bundle,a.work_dir,'cuda',a.batch_size,(end-time.monotonic())/60))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','calibrate','freeze','estimate','_calibrate',*MODELS])
    p.add_argument('model',choices=MODELS,nargs='?',help='Used with prepare or calibrate')
    p.add_argument('--work-dir',type=Path,default=ROOT.parent/'token_decomposition_study_results')
    p.add_argument('--target-hours',type=float,default=TARGET_HOURS,help='All-model conservative forecast threshold for freeze')
    p.add_argument('--batch-size',type=int,default=16,help='Use the same calibration batch size on all devices')
    options=p.add_mutually_exclusive_group()
    options.add_argument('--status',action='store_true')
    options.add_argument('--detach',action='store_true')
    options.add_argument('--report',action='store_true')
    a=p.parse_args(argv)
    a.work_dir=a.work_dir.resolve()
    out=a.work_dir/'runs'/'paper_run'
    bundle=out/'design'
    plan_file=bundle/'paper_plan.json'
    if a.work_dir.is_relative_to(ROOT): p.error('--work-dir must be outside the repository')
    if a.batch_size<1: p.error('Positive batch size required')
    if (a.action in ('prepare','calibrate','_calibrate'))!=(a.model is not None): p.error('Supply a model only after prepare or calibrate')
    if a.action not in MODELS and (a.status or a.detach or a.report): p.error('Status, detach and report follow a model slug')
    if a.action=='estimate':
        print(json.dumps(prior(packaged()),indent=2))
    elif a.action=='prepare':
        prepare(a.model,a.work_dir,bundle)
    elif a.action=='calibrate':
        return supervise_calibration(a,bundle)
    elif a.action=='_calibrate':
        calibration_worker(a,bundle)
    elif a.action=='freeze':
        if not bundle.is_dir(): p.error('Calibrate each model on its intended CUDA hardware before freezing')
        with (bundle/'freeze.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if plan_file.exists():
                existing=checked(plan_file)
                if existing['target_hours']!=a.target_hours: p.error('This directory already has an immutable plan with a different target')
                print(f'Frozen design already available: {plan_file}')
                return 0
            calibrations={}
            for m in MODELS:
                ledger=bundle/f'{m}-calibration-clock.json'
                if not ledger.exists() or json.loads(ledger.read_text())['status']!='complete':
                    p.error(f'Missing completed on-device calibration for {m}: run paper_run.py calibrate {m}')
                calibrations[m]=checked(bundle/f'{m}-calibration.json')
            result,trials=freeze(checked(bundle/'pilot_costs.json'),packaged(),calibrations,a.target_hours)
            save(bundle/'candidate_forecasts.json',trials)
            if result is None: p.error('No balanced design fit the target; inspect candidate_forecasts.json. No production plan was frozen.')
            write_once(plan_file,result)
            print(f'{len(result["cases"])} independent held-out passages, {len(result["conditions"])} common games. {plan_file}')
            for m,q in result['forecast'].items(): print(f'{m}: {q["forecast_hours"]:.2f} h including contingency and reserved calibration')
    else:
        model=a.action
        args=[sys.executable,'-u',str(ROOT/'local_frontier.py'),model,'--profile','paper','--work-dir',str(a.work_dir),
              '--device','cuda','--design',str(plan_file),'--output',str(out)]
        if a.status:
            ledger=bundle/f'{model}-calibration-clock.json'
            if ledger.exists(): print('Calibration',ledger.read_text(),flush=True)
            if plan_file.exists():
                d=checked(plan_file)
                target=sum(map(len,d['jobs'].values()))
                print(f"Frozen workload: {len(d['cases'])} passages, {target} scheduled fits, "
                      f"{d['forecast'][model]['forecast_hours']:.1f} forecast hours including calibration and reporting",flush=True)
            args.append('--status')
        elif a.report: args.append('--report')
        else:
            if not plan_file.exists(): p.error('First calibrate the three models, then run paper_run.py freeze once in the shared results directory')
            args.extend(['--batch-size',str(checked(plan_file)['calibration'][model]['batch_size'])])
            if a.detach: args.append('--detach')
        os.execv(args[0],args)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
