"""One model, one adaptive search per game. Outputs are external and resumable."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

from fair_design import design, forecast, source_manifest, SEED
from models import MODELS, get_model

ROOT = Path(__file__).resolve().parent
LIMIT = 72 * 3600
CLOCK_INTERVAL = 5
CLOCK_WINDOW = 300


def load(path):
    return json.loads(path.read_text())


def folders(a):
    base = a.work_dir/'runs'/'fair_comparision'
    return base,base/a.profile/a.model


def schedule(a):
    manifest,prior=source_manifest(a.work_dir)
    jobs=design(manifest,prior)
    if a.profile=='smoke':
        first=next(j for j in sorted(jobs,key=lambda j:j['case_id'])
                   if j['target_d']==8 and j['spec'][0]=='all')
        jobs=[dict(first,spec=['all','mask','bounded_4','standard'],max_features=4,spex=True)]
    return manifest,prior,jobs


def stage(a):
    from importlib.metadata import version
    import numpy as np
    import torch
    from fair_condition import additional,economy_part,economical_all_orders,grid_part,lattice_part
    from fair_inputs import construct,get_truth
    from fair_reuse import LegacyResults, PACKAGES
    from fair_resume import install_run_plan
    from fair_oracle import choose_batch_protocol, fixed_prompt_oracle
    from run import save_json,sha_file
    from scaling import prepare,model_path,code_fingerprint,install_manifest
    from scaling_methods import warmup
    from threadpoolctl import threadpool_limits

    base,out=folders(a)
    manifest,prior,jobs=schedule(a)
    cases={c['id']:c for c in manifest['cases']}
    lockfile=base/(a.profile+'-design.lock')
    with lockfile.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        install_manifest(base/(a.profile+'-design.json'),
            dict(passage_manifest_sha256=prior['manifest_sha256'],jobs=jobs,epsilon=.05,seed=SEED))
    deadline=float(os.environ['FAIR_COMPARISION_DEADLINE'])-35
    def guard():
        if time.monotonic()>=deadline:
            raise TimeoutError('Global deadline reached')
    model,adapter=prepare(a)
    weights=model_path(a.work_dir,a.model)
    if sha_file(weights/'tokenizer.json')!=manifest['tokenizer_sha256'][a.model]:
        raise ValueError('Frozen tokenizer hash mismatch')
    hardware=torch.cuda.get_device_name() if model.device=='cuda' else platform.machine()+' '+platform.system()
    software={p:version(p) for p in PACKAGES}
    old_code=code_fingerprint()
    install_run_plan(out/'plan.json',dict(model=a.model,revision=get_model(a.model).revision,
        device=model.device,hardware=hardware,dtype=str(model.dtype),requested_batch=a.batch_size,
        software=software,old_code=old_code,code={p.name:sha_file(p) for p in [*ROOT.glob('fair*.py'), ROOT/'requirements-fair.txt']},
        common_design=sha_file(base/(a.profile+'-design.json')),forecast=forecast(jobs),
        grouping_seed=SEED,epsilon=.05,hard_seconds=LIMIT))
    measured_rates=[]
    legacy=LegacyResults(a.work_dir/'runs'/'token-scaling-v1'/a.model/'scaling',
        model=a.model,checkpoint=get_model(a.model).revision,seed=SEED,batch=a.batch_size,code=old_code,
        software=software,device=model.device,hardware=hardware,dtype=str(model.dtype))
    with threadpool_limits(limits=1,user_api='blas'):
        if not (out/'warmup.json').exists():
            save_json(out/'warmup.json',warmup(long=False))
        else:
            warmup(long=False)
        def progress(i,job,phase):
            save_json(out/'progress.json',dict(status='running',finished=i,total=len(jobs),
                      case=job['case_id'],spec=job['spec'],phase=phase,updated=time.time()))
        for i,job in enumerate(jobs):
            guard()
            case=cases[job['case_id']]
            target=out/'cases'/case['id']/'--'.join(job['spec'])
            if (target/'done.json').exists():
                continue
            target.mkdir(parents=True,exist_ok=True)
            progress(i,job,'prepare')
            data=construct(case,dict(job,model=a.model),model,adapter,legacy,target,SEED,a.batch_size,guard)
            if data is None:
                save_json(target/'done.json',dict(status='no_groups',case=case['id'],spec=job['spec']))
                continue
            # Recheck on each prompt length and its actual candidate rows. The fit oracle pads
            # queries identically for all methods; scoring uses the identical numerical protocol.
            sample=np.unique(data['anchors'],axis=0)
            protocol=choose_batch_protocol(data['oracle'],sample,a.batch_size)
            batch=protocol['batch_size']
            protofile=target/'protocol.json'
            if protofile.exists() and read_json_batch(protofile)!=batch:
                raise ValueError('Certified batch size changed across a resumed condition')
            save_json(protofile,protocol)
            rate=protocol['checks'][-1].get('seconds_per_row')
            if rate and rate>0:
                measured_rates.append(rate)
                estimated=forecast(jobs,float(np.median(measured_rates)))
                save_json(out/'throughput.json',dict(conditions_measured=len(measured_rates),
                    median_seconds_per_processed_row=float(np.median(measured_rates)),
                    indicative_whole_run_hours=estimated['planning_hours'],
                    selected_batch=batch,prior_gemma_hours=forecast(jobs)['planning_hours'],
                    note='A planning sensitivity using the certified fixed-shape throughput. It includes a conservative row estimate; it is not a measured ETA.'))
            underlying=data['oracle']
            data['oracle']=fixed_prompt_oracle(underlying,batch)
            data['gold']=case['correct']
            truth,source=get_truth(data,target/'truth.npz',batch,case['correct'],guard)
            data['oracle']=underlying
            save_json(target/'condition.json',dict(case=case['id'],passage_id=case['passage_id'],
                task=case['task'],spec=job['spec'],d=data['geometry']['d'],d_prime=len(data['groups']),
                L=data['length'],groups=data['groups'],gold=case['correct'],
                native_correct=bool(truth['correct'][0]),selection_forward_correct=underlying.native['constrained_correct'],
                target_ids=underlying.top_ids,
                mask_hex=[hex(m) for m in data['masks']],batch=batch,truth_source=source,
                archive_match=data['match'] is not None, archive_note=legacy.last_mismatch,
                grouping_seconds=data['setup']['seconds']))
            # Counterbalance which family gets the first cold output cache. All use one warmed model.
            actions=[('lattice',lambda:lattice_part(data,truth,target,batch,guard,deadline)),
                     ('full_grid',lambda:grid_part(data,truth,target,batch,guard)),
                     ('fixed_order',lambda:economy_part(data,truth,target,batch,guard)),
                     ('shared_sample',lambda:economical_all_orders(data,truth,target,batch,guard))]
            rng=np.random.default_rng(data['seed'])
            rng.shuffle(actions)
            for phase,action in actions:
                guard()
                progress(i,job,phase)
                action()
                if phase=='lattice' and load(target/'lattice.json')['status']=='frontier_exhausted':
                    guard()
                    progress(i,job,'ungated_sensitivity')
                    sensitivity_dir=target/'ungated'
                    sensitivity_dir.mkdir(exist_ok=True)
                    lattice_part(data,truth,sensitivity_dir,batch,guard,deadline,reference_cutoff=False)
            guard()
            progress(i,job,'secondary_comparators')
            additional(data,truth,target,batch,guard,job['spex'])
            save_json(target/'done.json',dict(status='complete',case=case['id'],spec=job['spec']))
        progress(len(jobs),jobs[-1],'report')
        from fair_report import report
        report(out)
        save_json(out/'progress.json',dict(status='complete',finished=len(jobs),total=len(jobs),updated=time.time()))


def read_json_batch(path):
    return load(path)['batch_size']


def restart_seconds(ledger):
    used=ledger.get('seconds',0.)
    if not ledger.get('active'):
        return used
    if 'reserved_seconds' in ledger:
        return min(LIMIT,max(used,ledger['reserved_seconds']))
    # Older supervisors had no expiring worker timer. Their last heartbeat alone
    # cannot bound an orphan worker's time, so preserve the original accounting.
    return min(LIMIT,used+max(0,time.time()-ledger['updated']))


def write_clock(path,deadline,active):
    from run import save_json
    now=time.monotonic()
    used=min(LIMIT,max(0.,LIMIT-(deadline-now)))
    until=min(deadline,now+CLOCK_WINDOW)
    record=dict(seconds=used,active=active,updated=time.time())
    if active:
        record['reserved_seconds']=min(LIMIT,used+max(0.,until-now))
    save_json(path,record)
    return until


@contextmanager
def worker_clock(path,deadline,bootstrap_until):
    # The supervisor and worker share an exclusive file lock. The worker also
    # owns its timer so an orphan can never spend beyond its durable allowance.
    stop=threading.Event()
    def renew():
        until=write_clock(path,deadline,True)
        # Arm only *after* the allowance is durable. The previous timer is still
        # running during renewal. Zero would disable the timer.
        signal.setitimer(signal.ITIMER_REAL,max(1e-6,until-time.monotonic()))
    def heartbeat():
        while not stop.wait(CLOCK_INTERVAL):
            renew()
    signal.signal(signal.SIGALRM,signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL,max(1e-6,bootstrap_until-time.monotonic()))
    renew()
    pulse=threading.Thread(target=heartbeat,daemon=True)
    pulse.start()
    try:
        yield
    finally:
        stop.set()
        pulse.join()
        write_clock(path,deadline,False)
        signal.setitimer(signal.ITIMER_REAL,0)


def supervise(a):
    _,out=folders(a)
    out.mkdir(parents=True,exist_ok=True)
    clock=out/'clock.json'
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'progress.json').exists() and load(out/'progress.json').get('status')=='complete':
            print('Already complete.',out)
            return
        ledger=load(clock) if clock.exists() else {}
        used=restart_seconds(ledger)
        if LIMIT-used<=36:
            raise TimeoutError('The cumulative 72-hour allowance is exhausted. Saved results can still be reported.')
        deadline=time.monotonic()+LIMIT-used
        bootstrap_until=write_clock(clock,deadline,True)
        env=dict(os.environ,FAIR_COMPARISION_DEADLINE=str(deadline),FAIR_COMPARISION_BOOTSTRAP=str(bootstrap_until),
                 NUMBA_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
        with (out/'worker.log').open('a') as log:
            print('Started',datetime.now().astimezone().isoformat(),file=log,flush=True)
            proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),*sys.argv[1:],'--worker'],
                env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            print(f'Worker {proc.pid}. Follow {out / "worker.log"} or use --status.',flush=True)
            try:
                try:
                    proc.wait(timeout=max(0.,deadline-time.monotonic()))
                except subprocess.TimeoutExpired as exc:
                    raise TimeoutError('72-hour hard maximum reached') from exc
                if proc.returncode:
                    raise RuntimeError(f'Worker exited {proc.returncode}. See {out / "worker.log"}')
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
                write_clock(clock,deadline,False)
            print('Finished.',out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('--profile',choices=('study','smoke'),default='study')
    parser.add_argument('--work-dir',type=Path,default=ROOT.parent/'token_decomposition_study_results')
    parser.add_argument('--lexicon-dir',type=Path)
    parser.add_argument('--device',choices=('auto','cuda','cpu','mps'),default='auto')
    parser.add_argument('--batch-size',type=int,default=16)
    group=parser.add_mutually_exclusive_group()
    for flag in ('plan','worker','status','report'):
        group.add_argument('--'+flag,action='store_true',help=argparse.SUPPRESS if flag=='worker' else flag)
    a=parser.parse_args()
    a.work_dir=a.work_dir.expanduser().resolve()
    _,out=folders(a)
    if a.batch_size<1:
        parser.error('Batch size must be positive')
    if a.plan:
        _,_,jobs=schedule(a)
        print(json.dumps(forecast(jobs),indent=2))
    elif a.status:
        for name in ('progress.json','clock.json','throughput.json'):
            print(name,load(out/name) if (out/name).is_file() else 'No record')
    elif a.report:
        from fair_report import report
        report(out)
    elif a.worker:
        try:
            with worker_clock(out/'clock.json',float(os.environ['FAIR_COMPARISION_DEADLINE']),
                              float(os.environ['FAIR_COMPARISION_BOOTSTRAP'])):
                stage(a)
        except BaseException as exc:
            from run import save_json
            p=out/'progress.json'
            save_json(p,dict(load(p) if p.exists() else {},status='deadline' if isinstance(exc,TimeoutError) else 'interrupted',
                             reason=str(exc),updated=time.time()))
            raise
    else:
        supervise(a)


if __name__=='__main__':
    main()
