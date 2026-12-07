"""Resumable three-model length and interaction-order comparison. One model per command."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

from models import MODELS, get_model

ROOT = Path(__file__).resolve().parent
VERSION = 'token-scaling-v1'
HOURS = 72
SEED = 275029


def paths(args):
    base = args.work_dir.resolve()/ 'runs'/VERSION
    return base, base/args.model/args.profile


def read_json(path):
    return json.loads(path.read_text())


def model_path(work, slug):
    path = work/'models'/slug
    if slug=='qwen' and not path.exists() and (work/'models'/'qwen3.5-0.8b').exists():
        return work/'models'/'qwen3.5-0.8b'
    return path


def code_fingerprint():
    from run import sha_file
    files = sorted({*ROOT.glob('scaling*.py'), *ROOT.glob('compare*.py'),
                    *(ROOT/f for f in ('model.py','models.py','adapter.py','interventions.py','assets.py',
                                      'dataset.py','run.py','lattice.py','metrics.py','requirements-scaling.txt'))})
    return {f.name:sha_file(f) for f in files if f.is_file()}


def install_manifest(path, content):
    from run import save_json
    if path.exists() and read_json(path)!=json.loads(json.dumps(content)):
        raise ValueError(f'{path} differs from this configuration. Resume with its original settings.')
    save_json(path,content)


def common_cases(args, base):
    from run import save_json, sha_file
    from scaling_data import build_manifest
    from transformers import AutoTokenizer
    from assets import CHECKPOINT_METADATA
    from huggingface_hub import snapshot_download
    manifest = base/'passages.json'
    if manifest.is_file():
        return read_json(manifest)
    if args.model!='gemma' or args.profile!='pilot':
        raise ValueError('Prepare the shared passage manifest with the Gemma pilot first.')
    tokenizers={}
    tokenizer_hashes={}
    for slug,spec in MODELS.items():
        local = model_path(args.work_dir,slug)
        pinned=(local/'revision.json').is_file() and all(
            read_json(local/'revision.json').get(k)==v for k,v in spec.manifest().items())
        if pinned:
            recorded=read_json(local/'revision.json').get('files',{})
            if recorded.get('tokenizer.json') and sha_file(local/'tokenizer.json')!=recorded['tokenizer.json']:
                raise ValueError(f'Local {slug} tokenizer checksum differs from its manifest')
        if not pinned or not (local/'tokenizer.json').is_file():
            local=snapshot_download(spec.hub_id,revision=spec.revision,
                                    allow_patterns=[f for f in CHECKPOINT_METADATA if not f.startswith('model.safetensors')])
        tokenizer_hashes[slug]=sha_file(Path(local)/'tokenizer.json')
        tokenizers[slug]=AutoTokenizer.from_pretrained(local,local_files_only=True,use_fast=True)
    data = build_manifest(args.work_dir/'data',tokenizers,seed=SEED,calibration_per_bin=1)
    data['tokenizer_sha256']=tokenizer_hashes
    data['tokenizer_revisions']={s:m.revision for s,m in MODELS.items()}
    save_json(manifest,data)
    return data


def smoke_case(work, tokenizer):
    from dataset import load_examples, format_example
    ex=min(load_examples(work/'data',9,SEED),key=lambda q: len(q.context))
    f=format_example(ex)
    return dict(id=ex.stable_id,passage_id=ex.stable_id,task=ex.task,correct=ex.correct,
                split='smoke',target_d=8,text=f.text,mutable_span=f.mutable_span,labels=f.labels,
                evidence_spans=[],geometry={})


def prepare(args):
    from adapter import ExperimentInterventions
    from assets import prepare_data,prepare_model,checkpoint_info
    from model import NextTokenModel,resolve_execution
    import nltk
    work=args.work_dir
    spec=get_model(args.model)
    weights=model_path(work,args.model)
    lex=args.lexicon_dir or (work/'lexicons' if (work/'lexicons/corpora/wordnet.zip').is_file()
                              else Path.home()/'.cache/token-decomposition-study/lexicons')
    prepare_data(work/'data',lex)
    os.environ['NLTK_DATA']=str(lex)
    nltk.data.path.insert(0,str(lex))
    prepare_model(weights,spec)
    checkpoint_info(weights,spec.slug)
    device,dtype=resolve_execution(args.device,'auto',spec)
    model=NextTokenModel(weights,device,str(dtype).removeprefix('torch.'),spec)
    return model, ExperimentInterventions(model,work/'data')


def case_oracle(cdir,case,all_p,geom,model,choice):
    from model import PromptOracle
    from run import save_json
    native_file=cdir/'native.json'
    original=read_json(native_file) if native_file.exists() else None
    if original and (original['input_ids']!=all_p.ids.tolist() or
                     original['choice_ids']!=list(choice) or original['gold']!=case['correct']):
        raise ValueError(f'Native tokenization or answer options changed for {case["id"]}')
    oracle=PromptOracle(model,all_p.ids,choice,case['correct'],
                        targets={'top128_other','choice_probability','choice_raw_probability'},
                        frozen_top_ids=original['top_ids'] if original else None)
    if original:
        oracle.native=original
    else:
        save_json(native_file,oracle.native | geom | dict(case_id=case['id'],task=case['task'],
                  passage_id=case['passage_id'],text=case['text'],mutable_span=case['mutable_span'],
                  evidence_spans=case['evidence_spans'],input_ids=all_p.ids,gold=case['correct']))
    return oracle


def stage(args):
    from run import save_arrays, save_json, seed_for, sha_file
    from compare_interpreto import prepare_interpreto
    from dataset import choice_token_ids
    from scaling_condition import run_condition
    from scaling_data import prepare_case,formatted_case,make_banks
    from scaling_plan import scheduled
    from scaling_methods import METHODS, warmup
    from threadpoolctl import threadpool_limits
    from importlib.metadata import version
    import torch

    base,out=paths(args)
    smoke=args.profile=='smoke'
    pilot=args.profile=='pilot'
    common = None if smoke else common_cases(args,base)
    if args.profile=='scaling':
        frozen=read_json(base/'workload.json') if (base/'workload.json').exists() else {}
        if frozen.get('status')!='ready' or frozen.get('manifest_sha256')!=sha_file(base/'passages.json'):
            raise ValueError('A successful Gemma --profile pilot must freeze the shared workload first.')
        if frozen['code']!=code_fingerprint():
            raise ValueError('Use the code revision from the frozen Gemma workload, or start a new study root.')
    wheel=prepare_interpreto(cache_dir=args.work_dir/'references')
    model,adapter=prepare(args)
    if common and sha_file(model_path(args.work_dir,args.model)/'tokenizer.json')!=common['tokenizer_sha256'][args.model]:
        raise ValueError('The model tokenizer differs from the frozen passage selector.')
    cases=[smoke_case(args.work_dir,model.tokenizer)] if smoke else common['cases']
    if smoke or pilot:
        jobs=[scheduled(c,pilot=pilot,smoke=smoke) for c in cases if smoke or c['split']=='calibration']
    else:
        jobs=frozen['cases']
    cases={c['id']:c for c in cases}
    config=dict(seed=SEED,model=args.model,batch=args.batch_size,rows=32768,coalitions=1024,probes=24,
                fit_seconds=180,sobol_samples=32,replay=True,legacy=pilot or smoke,methods=list(METHODS),
                large_stress=dict(coalitions=2048,rows=98304,fit_seconds=1200))
    if smoke:
        config.update(rows=4096,coalitions=1024,probes=4,orders=[1,2],fit_seconds=90,sobol_samples=4,
                      methods=['lattice','sobol','shapiq_kernel','shapiq_mc','spex'])
    if args.profile=='scaling' and {k:v for k,v in config.items() if k not in ('model','legacy')}!=frozen['config']:
        raise ValueError('Use the batch size and settings from the common Gemma pilot.')
    device=model.device
    hardware=torch.cuda.get_device_name() if device=='cuda' else platform.machine()+' '+platform.system()
    plan=dict(schema=1,model=args.model,checkpoint=get_model(args.model).revision,device=device,hardware=hardware,
              dtype=str(model.dtype),code=code_fingerprint(), target='top128_other', config=config, jobs=jobs,
              software={p:version(p) for p in ('torch','numpy','shapiq','transformers','scipy','spacy')})
    install_manifest(out/'plan.json',plan)
    total=sum(len(j['specs']) for j in jobs)
    done=0
    with threadpool_limits(limits=1,user_api='blas'):
        print('Warming method backends outside the timed fits',flush=True)
        save_json(out/'warmup.json',warmup(long=not smoke))
        for job in jobs:
            case=cases[job['case_id']]
            cdir=out/'cases'/case['id']
            if all((cdir/'--'.join(s)/'wall.json').exists() for s in job['specs']):
                done+=len(job['specs'])
                continue
            formatted=formatted_case(case)
            all_p,geom=prepare_case(case,adapter,'all')
            if not smoke and any(geom[key]!=case['geometry'][args.model][key] for key in ('d','L_raw')):
                raise ValueError(f'Run geometry differs from frozen manifest for {case["id"]}')
            geom['L']=geom['L_raw']+int(model.bos_token_id is not None)
            choice=choice_token_ids(model.tokenizer,formatted)
            oracle=case_oracle(cdir,case,all_p,geom,model,choice)
            preps={'all':(all_p,geom)}
            bank_cache={}
            for s in job['specs']:
                panel,law,group,density=s
                directory=cdir/'--'.join(s)
                if (directory/'wall.json').exists():
                    done+=1
                    continue
                save_json(out/'progress.json',dict(status='running',completed=done,total=total,
                          case=case['id'],spec=s,time=time.time()))
                print(f'{done}/{total} {case["id"]} {s}',flush=True)
                start=time.monotonic()
                # A restart skips committed fit and truth files; preserve their observed time in calibration prices.
                prior=sum(read_json(f).get('action_seconds',0.) for f in directory.glob('*-*.json'))
                if (directory/'condition.json').exists():
                    prior+=read_json(directory/'condition.json').get('setup_seconds',0.)
                if (directory/'truth.npz').exists():
                    import numpy as np
                    with np.load(directory/'truth.npz') as prev_truth:
                        prior+=float(prev_truth.get('audit_seconds',0.))
                if panel not in preps:
                    p,g=prepare_case(case,adapter,panel)
                    g['L']=geom['L']
                    preps[panel]=p,g
                p,g=preps[panel]
                key=panel,law,density
                if key not in bank_cache:
                    if p.active:
                        data,audit=make_banks(p,adapter,law,seed_for(SEED,case['id'],panel),density,
                                      **(dict(anchors=3,holdout=2,calibration=3) if smoke else {}))
                        bankdir=cdir/'banks'
                        save_arrays(bankdir/('--'.join(key)+'.npz'),**data)
                        save_json(bankdir/('--'.join(key)+'.json'),audit)
                    else:
                        data={}
                    bank_cache[key]=data
                if p.active:
                    def update_fit(method,order,finished,scheduled_count):
                        save_json(out/'progress.json',dict(status='running',completed=done,total=total,
                                  case=case['id'],spec=s,method=method,order=order,
                                  condition_fits_completed=finished,condition_fits_scheduled=scheduled_count,
                                  time=time.time()))
                    run_condition(directory,case,p,g,adapter,oracle,bank_cache[key],s,config,wheel,update_fit)
                else:
                    save_json(directory/'condition.json',dict(status='no_groups',d=g['d'],d_prime=0,L=g['L'],
                              case_id=case['id'],passage_id=case['passage_id'],task=case['task'],
                              panel=panel,law=law,grouping=group,density=density,groups=[]))
                wall_seconds=prior+time.monotonic()-start
                numeric=out/'numerics'/f"length-{case['target_d']}.json"
                if (p.active and tuple(s)==('all','mask','position','standard') and not numeric.exists()):
                    import numpy as np
                    from scaling_eval import batch_precision
                    bank=bank_cache[key]
                    sample=np.vstack((bank['anchors'],bank['holdout'],bank['audit_anchors']))
                    check=batch_precision(oracle,sample,config['batch'])
                    save_json(numeric,dict(case_id=case['id'],target_d=case['target_d'],d=g['d'],L=g['L'],
                                           device=device,dtype=str(model.dtype),**check))
                save_json(directory/'wall.json',dict(wall_seconds=wall_seconds, prior_committed_seconds=prior))
                done+=1
    save_json(out/'progress.json',dict(status='native_pending',completed=done,total=total,time=time.time()))


def native_stage(args):
    from scaling_native import run_native
    from model import resolve_execution
    base,out=paths(args)
    plan=read_json(out/'plan.json')
    spec=get_model(args.model)
    device,dtype=resolve_execution(args.device,'auto',spec)
    cases=[dict(id=j['case_id']) for j in plan['jobs']]
    from compare_interpreto import prepare_interpreto
    os.environ['INTERPRETO_WHEEL']=str(prepare_interpreto(cache_dir=args.work_dir/'references'))
    run_native(model_path(args.work_dir,args.model),spec,device,str(dtype).removeprefix('torch.'),cases,
               out/'cases',args.batch_size,plan['config']['sobol_samples'],SEED)


def supervise(args):
    from run import save_json, sha_file
    base,out=paths(args)
    out.mkdir(parents=True,exist_ok=True)
    # A single ledger includes pilot + production; smoke is independent.
    ledger=out.parent/('smoke-clock.json' if args.profile=='smoke' else 'clock.json')
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Scaling supervisor interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    with (out.parent/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        used=read_json(ledger)['seconds'] if ledger.exists() else 0.
        start=time.monotonic()
        limit=HOURS*3600-used
        if (out/'progress.json').exists() and read_json(out/'progress.json').get('status')=='complete':
            previous=read_json(out/'plan.json')
            if previous['config']['batch']!=args.batch_size or (args.device!='auto' and args.device!=previous['device']):
                raise ValueError('This completed profile used different device or batch settings. See --status.')
            print('Already complete:',out)
            return
        if limit<=0:
            raise TimeoutError('The cumulative 72-hour allowance is exhausted.')
        try:
            for flag in ('--worker','--native-worker','--report'):
                # Run native Interpreto only after the clean checkpoint process releases GPU memory.
                command=[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:],flag]
                child_env=dict(os.environ, TOKEN_SCALING_DEADLINE=str(time.time()+limit-(time.monotonic()-start)),
                               NUMBA_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
                with (out/'worker.log').open('ab') as log:
                    log.write(f'\n{flag} started at {time.time()}\n'.encode())
                    log.flush()
                    proc=subprocess.Popen(command,start_new_session=True,pass_fds=(lock.fileno(),),
                                          env=child_env,stdout=log,stderr=subprocess.STDOUT)
                print(f'{flag} PID {proc.pid}. Follow {out / "worker.log"} or use --status.',flush=True)
                save_json(out/'progress.json',dict(status='starting',phase=flag,worker_pid=proc.pid,time=time.time()))
                try:
                    while proc.poll() is None:
                        elapsed=time.monotonic()-start
                        save_json(ledger,dict(seconds=used+elapsed,active_pid=proc.pid,updated=time.time()))
                        if elapsed>=limit:
                            raise TimeoutError('72-hour hard limit reached; completed fits are saved.')
                        try:
                            proc.wait(timeout=min(5,limit-elapsed))
                        except subprocess.TimeoutExpired:
                            pass
                    if proc.returncode:
                        raise RuntimeError(f'{flag} exited {proc.returncode}. See {out / "worker.log"}.')
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait()
            if args.profile=='pilot':
                from scaling_plan import freeze
                plan=read_json(out/'plan.json')
                measured=used+time.monotonic()-start
                result=freeze(read_json(base/'passages.json'),out,measured)
                result.update(manifest_sha256=sha_file(base/'passages.json'),code=plan['code'],
                              config={k:v for k,v in plan['config'].items() if k not in ('model','legacy')})
                save_json(base/'workload.json',result)
                print('Gemma pilot forecast:',result['status'],'minimum total hours',round(result['minimum_total_hours'],2))
                print('Paired lattice/SPEX orders completed at 128 positions:',result['paired_128_pilot_orders'])
                print('Paired orders reaching the requested SPEX decoder degree:',result['paired_128_uncapped_spex_orders'])
                if result['high_dimension_advisory']:
                    print(result['high_dimension_advisory'])
                if result['status']=='ready':
                    print(f"Estimated production {result['estimated_study_hours']:.1f} h, "
                          f"Gemma pilot + production {result['estimated_total_hours']:.1f} h.")
                    print('Independent evaluation passages by target length:',result['passages_by_target_length'])
            save_json(out/'progress.json',dict(status='complete',elapsed_seconds=time.monotonic()-start,
                      updated=time.time()))
        except (Exception, KeyboardInterrupt) as exc:
            last=read_json(out/'progress.json') if (out/'progress.json').exists() else {}
            save_json(out/'progress.json',last | dict(status='stopped' if isinstance(exc,KeyboardInterrupt) else 'failed',
                      reason=str(exc), updated=time.time()))
            raise
        finally:
            save_json(ledger,dict(seconds=used+time.monotonic()-start,active_pid=None,updated=time.time()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('--profile',choices=('smoke','pilot','scaling'),default='scaling')
    parser.add_argument('--work-dir',type=Path,default=ROOT.parent/'token_decomposition_study_results')
    parser.add_argument('--lexicon-dir',type=Path)
    parser.add_argument('--device',choices=('auto','cuda','cpu','mps'),default='auto')
    parser.add_argument('--batch-size',type=int,default=16)
    group=parser.add_mutually_exclusive_group()
    for flag in ('status','report','worker','native-worker'):
        group.add_argument('--'+flag,action='store_true',help=argparse.SUPPRESS if 'worker' in flag else flag)
    args=parser.parse_args()
    args.work_dir=args.work_dir.expanduser().resolve()
    base,out=paths(args)
    if args.status:
        seen=False
        for path in (out/'progress.json',out.parent/('smoke-clock.json' if args.profile=='smoke' else 'clock.json'),base/'workload.json'):
            if path.exists():
                seen=True
                state=read_json(path)
                print(path.name,{k:v for k,v in state.items() if k not in ('cases','config','code','measured_seconds')})
        if not seen:
            print('No scaling run recorded for this model and profile.')
        return
    if args.report:
        from scaling_report import report
        report(out)
        return
    if args.work_dir.is_relative_to(ROOT) or args.batch_size<1:
        parser.error('Choose an external work directory and a positive batch size.')
    if args.profile=='pilot' and (args.model!='gemma' or args.device!='cuda'):
        parser.error('Calibrate the common production workload on Gemma with --device cuda.')
    if args.profile=='scaling' and not (base/'workload.json').is_file():
        parser.error('First run python scaling.py gemma --profile pilot --device cuda.')
    if args.worker or args.native_worker:
        # Keep the hard cap even when an SSH shell loses its supervisor mid-fit.
        deadline=os.environ.get('TOKEN_SCALING_DEADLINE')
        if deadline:
            from threading import Timer
            killer=Timer(max(0,float(deadline)-time.time()),lambda: os._exit(124))
            killer.daemon=True
            killer.start()
    if args.worker:
        return stage(args)
    if args.native_worker:
        return native_stage(args)
    supervise(args)


if __name__=='__main__':
    main()
