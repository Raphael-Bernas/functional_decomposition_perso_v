"""Resumable local-fidelity frontier on a loaded LM. All outputs live outside the checkout."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import threading

from frontier_protocol import SEED, conditions, specifications
from frontier_store import Records, Responses, identity, save


ROOT = Path(__file__).resolve().parent
VERSION = 1


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def config(a):
    return dict(schema=VERSION,model=a.model,profile=a.profile,batch_size=a.batch_size,
                device=a.device,output='intact_top128_plus_OTHER',p=.8,seed=SEED)


def write_once(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f'Cannot resume a different design at {path}')
    else:
        save(path,value)


def status(out):
    for name in ('clock','progress','report-clock'):
        value = read(out/(name+'.json'))
        if value is not None:
            print(name,json.dumps(value,ensure_ascii=False))
    if (out/'results.sqlite').is_file():
        import sqlite3
        with sqlite3.connect(f'file:{out}/results.sqlite?mode=ro',uri=True) as db:
            print('Completed fit jobs',db.execute('SELECT count(*) FROM done').fetchone()[0])
            print('Saved fits/checkpoints',db.execute('SELECT count(*) FROM fits').fetchone()[0])
            for i,n in db.execute("SELECT json_extract(payload,'$.status'),count(*) FROM fits GROUP BY 1"):
                print(f'  {i}: {n}')


class EndWindow(Exception):
    pass


def worker(a,out):
    # Protect the inherited lock and active-time ledger if the supervisor disappears.
    end = float(os.environ['LOCAL_FRONTIER_DEADLINE'])
    parent = int(os.environ['LOCAL_FRONTIER_SUPERVISOR'])
    def watchdog():
        while os.getppid()==parent and time.monotonic()<end:
            time.sleep(.5)
        os.killpg(os.getpgrp(), signal.SIGTERM)
    threading.Thread(target=watchdog,daemon=True).start()
    import hashlib
    from importlib.metadata import version
    import torch
    from threadpoolctl import threadpool_limits
    from frontier_games import build_manifest,load_resources,make_game
    from frontier_fit import fit_one
    from frontier_proxy import warm_proxy
    from frontier_audit import prepare_audit
    from frontier_report import build_report
    from compare_interpreto import prepare_interpreto
    from matplotlib import use
    use('Agg')
    end = float(os.environ['LOCAL_FRONTIER_DEADLINE'])
    def guard():
        if time.monotonic() > end-40:
            raise EndWindow('pilot active-time limit')
    def progress(stage,**kw):
        save(out/'progress.json',dict(stage=stage,updated=time.time(),**kw))
    progress('load and validate dependencies')
    if a.device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Metal unavailable. Run with access to the Mac GPU.')
    os.environ['INTERPRETO_WHEEL'] = str(prepare_interpreto(cache_dir=a.work_dir/'downloads'))
    if warm_proxy()!='1.9.0':
        raise RuntimeError('Unexpected ProxySHAP worker')
    res=load_resources(a.work_dir,a.model,a.device,a.batch_size)
    # Pin code and package identity before acquiring labels. The manifest is outcome-blind.
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
          sorted({*ROOT.glob('frontier_*.py'),ROOT/'local_frontier.py',ROOT/'fair_lattice.py',
                  ROOT/'compare_shap.py',ROOT/'compare_shap_sampled.py',ROOT/'metrics.py',ROOT/'model.py',
                  ROOT/'scaling_data.py',ROOT/'interventions.py',ROOT/'lattice.py',ROOT/'fair_oracle.py',ROOT/'compare_interpreto.py',ROOT/'dataset.py',ROOT/'assets.py',ROOT/'adapter.py',
                  ROOT/'models.py',ROOT/'scaling_eval.py',ROOT/'requirements-frontier-proxy.txt'})
          if p.name not in ('frontier_report.py','frontier_freeze.py')}
    if a.profile=='paper':
        for name in ('paper_run.py','paper_workload.py'):
            code[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    frozen = a.design
    if frozen:
        from frontier_freeze import verify_plan, frozen_jobs
        design=read(frozen)
        verify_plan(design, a.model)
        if a.profile=='paper':
            calibrated=design['calibration'][a.model]
            if calibrated['hardware']!=torch.cuda.get_device_name() or a.batch_size!=calibrated['batch_size']:
                raise ValueError('Use the same CUDA GPU type and batch size as the calibration')
        cases,conds=design['cases'],design['conditions']
    elif (out/'manifest.json').exists():
        old=read(out/'manifest.json')
        cases,conds=old['cases'],old['conditions']
    else:
        cases=build_manifest(res,SEED)
        conds=conditions(cases)
        if a.profile=='smoke':
            conds=conds[:1]
            cases=[c for c in cases if c['id']==conds[0]['case']]
    res.certify_attention = any(c['intervention']=='attention' for c in conds)
    write_once(out/'manifest.json',dict(**config(a),cases=cases,conditions=conds,
        **({'frozen_sha256': design['sha256']} if frozen else {}),
        packages={n:version(n) for n in ('torch','numpy','shapiq','spacy','transformers')},
        source=res.provenance, hardware=platform.machine(),code=code))
    guard()
    cases_by_id={c['id']:c for c in cases}
    records=Records(out/'results.sqlite')
    phases=['frozen'] if frozen else ['core'] if a.profile=='smoke' else ['core','frontiers','replication']
    if a.profile=='paper':
        from paper_workload import job_stage
        phases=['paper_core','paper_curve','frozen']
    try:
        with threadpool_limits(limits=1):
            waves=[(phase,conds) for phase in phases]
            if a.profile=='mac-pilot' and not frozen:
                early=next(c for c in conds if c['split']=='evaluation' and c['target_d']==6 and c['intervention']=='deletion')
                waves=[('core',conds[:2]),('core',[early]),('frontiers',[early]),*waves]
            for phase,subset in waves:
                for cond in subset:
                    i=conds.index(cond)
                    guard()
                    case=cases_by_id[cond['case']]
                    name=cond['intervention']
                    sub=out/'cases'/case['id']/name
                    sub.mkdir(parents=True,exist_ok=True)
                    if (sub/(phase+'.done')).is_file():
                        continue
                    progress('prepare condition',phase=phase,condition=i+1,total=len(conds),case=case['id'],intervention=name)
                    start=time.monotonic()
                    try:
                        game=make_game(res,case,name,seed=SEED)
                    except ValueError as exc:
                        if frozen or not str(exc).startswith('No eligible feature'):
                            raise
                        save(sub/(phase+'.done'),dict(status='no_features',reason=str(exc)))
                        continue
                    if game.d>16:
                        if frozen:
                            raise ValueError(f'Frozen dimension exceeds runner limit: {game.d}')
                        save(sub/(phase+'.done'),dict(status='dimension_outside_pilot',d=game.d))
                        continue
                    write_once(sub.parent/'output_coordinates.json',dict(top_ids=list(game.oracle.top_ids),
                        batch_size=game.batch_size, choice_ids=game.metadata['native']['choice_ids']))
                    write_once(sub/'intervention.json',dict(positions=list(game.positions),
                        anchors=game.anchors.tolist(),fresh=game.fresh_anchors.tolist(),baseline=None
                        if game.baseline is None else game.baseline.tolist()))
                    if not (sub/'condition.json').exists():
                        save(sub/'condition.json',dict(game.metadata,setup_seconds=time.monotonic()-start,
                            top_ids=list(game.oracle.top_ids),target_d=cond['target_d']))
                    cache=Responses(sub.parent/'responses.sqlite')
                    try:
                        complete=(cond['complete_audit'] if frozen else
                                  game.d<=8 or cond['exact_ten'] and game.d==10)
                        planned=(frozen_jobs(design, cond, a.model, game.d) if frozen else
                                 list(specifications(game.d,cond,phase)))
                        if a.profile=='paper':
                            planned=[j for j in planned if job_stage(j)==phase]
                        audit,val_q=prepare_audit(game,sub,cache,guard,complete)
                        save(sub/('planned-'+phase+'.json'),planned)
                        for j,job in enumerate(planned):
                            key=identity((case['id'],name,job))
                            if records.finished(key):
                                continue
                            guard()
                            progress('fit',phase=phase,condition=i+1,total=len(conds),job=j+1,jobs=len(planned),
                                     case=case['id'],intervention=name,**job)
                            fits_dir=sub/'fits'
                            fits_dir.mkdir(exist_ok=True)
                            job_start=time.monotonic()
                            rows=fit_one(game,audit,val_q,cache,job,fits_dir,guard,key,end-time.monotonic()-40)
                            for rr in rows:
                                rr['job_wall_seconds']=time.monotonic()-job_start
                            if job['timing_mode']=='cold':
                                match=identity((case['id'],name,dict(job,timing_mode='metered_replay')))
                                saved=records.db.execute('SELECT payload FROM fits WHERE key=?',(match+'.0',)).fetchone()
                                if saved:
                                    ref=json.loads(saved[0])
                                    now=rows[0]
                                    for field in ('queries','status','terms'):
                                        if ref.get(field)!=now.get(field):
                                            raise RuntimeError(f'Cold/replay discrepancy in {field}, {name}/{key}')
                                    if ref.get('local_r2') is not None:
                                        diff=abs(now['local_r2']-ref['local_r2'])
                                        if diff>1e-5*max(1.,abs(ref['local_r2'])):
                                            raise RuntimeError(f'Cold/replay fidelity differs by {diff} in {name}/{key}')
                                    now['replay_parity_checked']=True
                            records.commit(key,rows)
                            cache.flush()
                        save(sub/(phase+'.done'),dict(status='complete',scheduled=len(planned)))
                    finally:
                        cache.close()
                    if a.profile!='paper' and (len(subset)<=2 or i==0 or (i+1)%12==0 or i+1==len(conds)):
                        build_report(out)
        progress('complete',conditions=len(conds),phases=phases)
    except EndWindow:
        progress('time_limit',conditions=len(conds))
    finally:
        records.db.close()
        if a.profile!='paper':
            build_report(out)


def supervise(a,out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A supervisor already holds this run. Use --status.')
        before=read(out/'clock.json',{})
        write_once(out/'launch.json',config(a))
        if before.get('status')=='complete':
            print('Existing completed run. Code hashes and model revision are in its manifest.json.')
            status(out)
            if a.profile=='paper':
                return final_paper_report(out,lock)
            return 0
        # The heartbeat reserves the next 5 seconds, preventing a crash/restart
        # from silently returning previously spent time to the run.
        spent=before.get('reserved_seconds',before.get('seconds',0)) if before.get('active') else before.get('seconds',0)
        limit=a.hours*3600
        if before.get('limit_seconds',limit)!=limit:
            raise SystemExit('A resumed run must use the original --hours')
        if a.profile=='paper' and (spent>=limit or before.get('status')=='time_limit'):
            return final_paper_report(out,lock)
        if spent>=limit:
            raise SystemExit('Active-time allowance exhausted')
        write_once(out/'launch.json',config(a))
        start=time.monotonic()
        end=start+limit-spent
        env=os.environ.copy()
        env['LOCAL_FRONTIER_DEADLINE']=str(end)
        env['LOCAL_FRONTIER_SUPERVISOR']=str(os.getpid())
        env['PYTHONUNBUFFERED']='1'
        env.setdefault('MPLCONFIGDIR',str(out/'mpl-cache'))
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
            env[key]='1'
        with (out/'worker.log').open('a', buffering=1) as log:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'local_frontier.py'),*sys.argv[1:],'--worker'],
                                  stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,pass_fds=(lock.fileno(),))
            print(f'Worker {proc.pid}; {out}',flush=True)
            status_value='failed'
            try:
                while proc.poll() is None:
                    used=spent+time.monotonic()-start
                    save(out/'clock.json',dict(active=True,pid=proc.pid,status='running',seconds=used,
                         reserved_seconds=min(used+5,limit),limit_seconds=limit,updated=time.time()))
                    if time.monotonic()>=end:
                        break
                    time.sleep(min(4,max(0,end-time.monotonic())))
                if proc.poll() is None:
                    status_value='time_limit'
                elif a.profile=='paper' and time.monotonic()>=end-.5:
                    status_value='time_limit'
                elif proc.returncode==0:
                    status_value=read(out/'progress.json',{}).get('stage','failed')
            finally:
                if proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid,signal.SIGTERM)
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait()
                save(out/'clock.json',dict(active=False,pid=None,status=status_value,seconds=min(limit,spent+time.monotonic()-start),
                     limit_seconds=limit,updated=time.time()))
            if status_value in ('complete','time_limit') and a.profile=='paper':
                return final_paper_report(out,lock)
            return 0 if status_value in ('complete','time_limit') else proc.returncode or 1


def final_paper_report(out,lock):
    from paper_workload import REPORT_SECONDS
    from paper_run import bounded
    ledger=out/'report-clock.json'
    if read(ledger,{}).get('status')=='complete': return 0
    args=[sys.executable,'-u',str(ROOT/'local_frontier.py'),*sys.argv[1:],'--report']
    return bounded(args,ledger,REPORT_SECONDS,lock)


def paper_report(out):
    from frontier_report import build_report
    from paper_diagnostics import report
    build_report(out)
    report(out)
    print(f'CPU reports written under {out}/report',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['qwen','llama','gemma','qwen2b','gemma-base'])
    parser.add_argument('--profile',choices=['mac-pilot','smoke','deel-study','paper'],default='mac-pilot')
    parser.add_argument('--device',choices=['mps','cuda','cpu'],default='mps')
    parser.add_argument('--hours',type=float)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--work-dir',type=Path,default=ROOT.parent/'token_decomposition_study_results')
    parser.add_argument('--output',type=Path,help='Result root, outside the code checkout')
    parser.add_argument('--design','--frozen-plan',type=Path,help='Common signed-off workload from frontier_freeze.py')
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--report',action='store_true')
    parser.add_argument('--detach',action='store_true',help='Start a detached supervisor and return its PID')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=parser.parse_args()
    max_hours=44 if a.profile=='paper' else 72 if a.profile=='deel-study' else 8
    if a.hours is None:
        a.hours={'mac-pilot':6,'smoke':.5,'deel-study':72,'paper':44}[a.profile]
    if not 0<a.hours<=max_hours or a.batch_size<1:
        parser.error('Invalid time or batch limit')
    out=(a.output or a.work_dir/'runs'/'local-frontier-v1').resolve()/a.model/a.profile
    if out.is_relative_to(ROOT):
        parser.error('Choose an output directory outside the git checkout')
    if a.status:
        status(out)
        return
    if a.report:
        if a.profile=='paper' and 'PAPER_END' in os.environ:
            from paper_run import child_watchdog
            child_watchdog()
        if a.profile=='paper':
            paper_report(out)
        else:
            from frontier_report import build_report
            build_report(out)
        return
    if a.profile in ('deel-study','paper') and not a.design:
        parser.error('--design is required for a shared DEEL comparison')
    if a.design:
        if a.profile not in ('deel-study','paper'):
            parser.error('--design is only applicable to --profile deel-study')
        from frontier_freeze import verify_plan
        design=read(a.design)
        verify_plan(design,a.model)
        if a.profile=='paper' and (design.get('protocol')!='paper_run_v1' or design['seconds_limit']>44*3600 or a.device!='cuda'):
            parser.error('Use the frozen paper_run workload and CUDA hardware')
        if a.hours*3600!=design['seconds_limit']:
            if '--hours' in sys.argv or any(arg.startswith('--hours=') for arg in sys.argv[1:]):
                parser.error('Use the hard limit in the frozen design')
            a.hours=design['seconds_limit']/3600
    if a.worker:
        worker(a,out)
        return
    if a.detach:
        out.mkdir(parents=True,exist_ok=True)
        args=[x for x in sys.argv[1:] if x!='--detach']
        with (out/'supervisor.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'local_frontier.py'),*args],
                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        print(f'Supervisor {proc.pid}; status and logs in {out}',flush=True)
        return
    return supervise(a,out)


if __name__=='__main__':
    raise SystemExit(main())
