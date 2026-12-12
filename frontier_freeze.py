"""Export Mac timings, calibrate on the intended DEEL GPUs, then freeze one matched workload."""
import argparse
from collections import defaultdict
import json
from math import comb
from pathlib import Path
import platform
import signal
import sqlite3
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time

from frontier_protocol import SEED, specifications
from frontier_store import identity, save

ROOT = Path(__file__).resolve().parent
LAWS = ('deletion','all_placeholder','all_contextual','informative_placeholder','informative_contextual')
MODELS = ('qwen','llama','gemma')
FORMAT = 1


def load(p):
    return json.loads(Path(p).read_text())


def key(c):
    return c['case']+'--'+c['intervention']


def stamp(data):
    return data | {'sha256': identity(data)}


def checked(p):
    data = load(p)
    if identity({k:v for k,v in data.items() if k!='sha256'}) != data.get('sha256'):
        raise ValueError(f'Corrupt or changed timing/plan file: {p}')
    return data


def write_once(path, obj):
    if path.exists():
        if load(path) != obj:
            raise ValueError(f'{path} already contains different inputs; use a new bundle directory')
    else:
        save(path,obj)


def verify_plan(plan, model):
    if (not plan or plan.get('status')!='ready' or plan.get('schema')!=FORMAT or model not in plan.get('models',[]) or
        not 0 < plan.get('seconds_limit',0) <= 72*3600 or
        identity({k:v for k,v in plan.items() if k!='sha256'})!=plan.get('sha256')):
        raise ValueError('Run frontier_freeze.py freeze with valid completed calibrations for every requested model')
    labels={c['id'] for c in plan['cases']}
    if len(labels)!=len(plan['cases']) or len({c['passage_id'] for c in plan['cases']})!=len(labels):
        raise ValueError('Frozen cases must have distinct prompt and passage IDs')
    for c in plan['conditions']:
        if c['case'] not in labels or key(c) not in plan['jobs']:
            raise ValueError('Frozen condition lacks case or named jobs')


def frozen_jobs(plan,c,model,actual_d):
    if c['actual_d'][model]!=actual_d:
        raise ValueError(f'Tokenizer changed for {key(c)} ({actual_d} vs frozen {c["actual_d"][model]})')
    jobs = plan['jobs'][key(c)]
    if any((j['order'] or 0)>actual_d for j in jobs):
        raise ValueError('Frozen interaction order exceeds editable dimension')
    return jobs


def wait_for_pilot(pilot):
    """Poll only the supervisor heartbeat. Do not start a GPU job."""
    if not (pilot/'clock.json').is_file():
        raise FileNotFoundError(f'No pilot supervisor clock at {pilot}')
    while True:
        tick=load(pilot/'clock.json')
        status=tick.get('status')
        if not tick.get('active'):
            if status in ('complete','time_limit'):
                return
            raise RuntimeError(f'Pilot ended with {status!r}; inspect its worker.log before exporting')
        if time()-tick.get('updated',0)>600:
            raise RuntimeError('No fresh supervisor heartbeat for ten minutes. Verify the pilot, then rerun the export.')
        sleep(30)


def export(pilot, bundle, work, per_bin, wait=False):
    if wait:
        wait_for_pilot(pilot)
    from transformers import AutoTokenizer
    from types import SimpleNamespace
    from frontier_games import build_manifest
    from models import MODELS as SPECS
    from frontier_report import _primary
    if not 2 <= per_bin <= 32:
        raise ValueError('Use 2–32 new confirmatory passages per token bin')
    manifest=load(pilot/'manifest.json')
    progress=load(pilot/'progress.json')
    clock=load(pilot/'clock.json')
    if manifest.get('profile')!='mac-pilot' or manifest.get('model')!='qwen':
        raise ValueError('Use the frozen Qwen mac-pilot, rather than a smoke run')
    if clock.get('status') not in ('complete','time_limit') or clock.get('active'):
        raise ValueError('Export after the pilot reaches complete or its declared time limit')
    from frontier_report import build_report
    build_report(pilot)
    # Only timing, eligibility and size (never score, support or correctness) may enter allocation.
    observations=[]
    with sqlite3.connect(f'{(pilot/"results.sqlite").resolve().as_uri()}?mode=ro', uri=True) as db:
        for (text,) in db.execute('SELECT payload FROM fits'):
            r=json.loads(text)
            if not _primary([r]) or r.get('job_wall_seconds') is None:
                continue
            observations.append({k:r.get(k) for k in ('case','intervention','table','method','order','budget','d',
                'anchor_n','timing_mode','job_wall_seconds','model_seconds','model_tokens','model_rows','queries')})
    if not observations:
        raise ValueError('The pilot contains no measured primary jobs')
    observations.sort(key=lambda r: json.dumps(r,sort_keys=True))
    spec=SPECS['qwen']
    ckpt=next((x.parent for x in sorted((work/'models').glob('*/revision.json')) if
               load(x).get('model')==spec.hub_id and load(x).get('revision')==spec.revision),None)
    if ckpt is None:
        raise FileNotFoundError('The pinned Qwen tokenizer is required for a common source manifest')
    res=SimpleNamespace(work_dir=work,model=SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(ckpt,local_files_only=True)))
    prior={c['passage_id'] for c in manifest['cases']}
    candidates=build_manifest(res,SEED+1,cases_per_bin=per_bin,exclude_passages=prior)
    cases=[c for c in manifest['cases'] if c['split']=='development']+[dict(c,split='evaluation') for c in candidates]
    if len({c['passage_id'] for c in cases})!=len(cases) or prior & {c['passage_id'] for c in candidates}:
        raise ValueError('Production passages overlap the pilot')
    cond=[]
    for c in cases:
        controls = (c['target_d'] in (6,8) and c['split']=='evaluation' and
                    c['id']==next(x['id'] for x in cases if x['split']=='evaluation' and x['target_d']==c['target_d']))
        for law in (*LAWS, *(('all_uniform','all_zipf') if controls else ())):
            cond.append(dict(case=c['id'],split=c['split'],target_d=c['target_d'],intervention=law,
                exact_ten=c['target_d']==10 and law=='deletion',live=law=='deletion',sensitivity=law not in LAWS))
    bundle.mkdir(parents=True,exist_ok=True)
    data=stamp(dict(schema=FORMAT,pilot_code=manifest.get('code',{}),pilot_fingerprint=identity(manifest),
              pilot_status=progress['stage'],pilot_active_seconds=clock['seconds'],observations=observations,
              cases=cases,conditions=cond))
    write_once(bundle/'pilot_costs.json',data)
    return dict(observed_mac_jobs=len(observations),fresh_passages=len(candidates),sha256=data['sha256'])


def _minor_probes(game, temp, guard, remaining):
    from frontier_audit import prepare_audit
    from frontier_fit import fit_one
    from frontier_protocol import specifications
    c=dict(case=game.case['id'],intervention=game.intervention,split='development', exact_ten=False,
           live=True,sensitivity=False,target_d=game.case['target_d'])
    sub=temp/key(c)
    sub.mkdir(parents=True,exist_ok=True)
    shared={}
    start=monotonic()
    audit,q=prepare_audit(game,sub,shared,guard,complete=False)
    truth_seconds=monotonic()-start
    truth=load(sub/'truth_cost.json')
    jobs=[j for j in specifications(game.d,c,'core') if j['table']=='B' and j['timing_mode']=='cold']
    out=[]
    for job in jobs:
        guard()
        tick=monotonic()
        rec=fit_one(game,audit,q,shared,job,sub,guard,identity(job),remaining())[0]
        if rec['status']!='ok' and job['method'] in ('lattice','sobol','proxyshap'):
            raise ValueError(f'Calibration failed for {job["method"]}: {rec.get("reason", rec["status"])}')
        out.append(dict(method=job['method'], d=game.d, order=job['order'], budget=job['budget'],
              table=job['table'], intervention=game.intervention, timing_mode='cold',
              job_wall_seconds=monotonic()-tick, **{k:rec.get(k,0) for k in ('model_seconds','model_tokens','model_rows','queries')}))
    return dict(d=game.d,L=game.metadata['L'],rows=out,truth_wall_seconds=truth_seconds,
                truth_model_seconds=truth.get('model_seconds',0),truth_tokens=truth.get('model_tokens',0))


def calibrate(model,bundle,work,device,batch_size,minutes):
    from frontier_games import load_resources,make_game,_informative
    from scaling_data import _positions
    from frontier_proxy import warm_proxy
    from threadpoolctl import threadpool_limits
    export=checked(bundle/'pilot_costs.json')
    dest=bundle/(model+'-calibration.json')
    if dest.exists():
        item=checked(dest)
        if item['source']!=export['sha256'] or item['batch_size']!=batch_size or item['device']!=device:
            raise ValueError('Different calibration configuration; choose a fresh bundle')
        return {'model':model,'status':'already_calibrated','hardware':item['hardware']}
    start=monotonic()
    def guard():
        if monotonic()-start>=minutes*60:
            raise TimeoutError('Calibration allowance expired')
    if minutes<=0 or batch_size<1:
        raise ValueError('Calibration time and batch size must be positive')
    def alarm(*_):
        raise KeyboardInterrupt('Calibration deadline; no workload has been frozen')
    old=signal.signal(signal.SIGALRM,alarm)
    signal.setitimer(signal.ITIMER_REAL,minutes*60)
    try:
        resource=load_resources(work,model,device,batch_size)
        resource.certify_attention = any(c['intervention']=='attention' for c in export['conditions'])
        meta=resource.provenance
        if warm_proxy()!='1.9.0':
            raise ValueError('Unexpected ProxySHAP package')
        dims, timing={},[]
        cases={c['id']:c for c in export['cases']}
        geometry={}
        for case in cases.values():
            encoding=resource.model.tokenizer(case['text'],add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            offsets=encoding['offset_mapping']
            positions=_positions(offsets,case['mutable_span'])
            semantic=_informative(resource.adapter.nlp,case,offsets,positions)
            geometry[case['id']]=(len(positions),len(semantic),len(offsets)+int(resource.model.bos_token_id is not None))
        with threadpool_limits(limits=1), TemporaryDirectory(dir=bundle,prefix=f'cal-{model}-') as scratch:
            for c in export['conditions']:
                guard()
                full,informative,length=geometry[c['case']]
                dims[key(c)]=dict(d=informative if c['intervention'].startswith('informative') else full,L=length)
                probes={(6,'deletion'),(10,'all_placeholder')}
                if export.get('profile')=='paper':
                    probes.add((6,'attention'))
                if c['split']=='development' and (c['target_d'],c['intervention']) in probes:
                    game=make_game(resource,cases[c['case']],c['intervention'])
                    timing.append(_minor_probes(game,Path(scratch),guard,lambda:minutes*60-(monotonic()-start)))
        if len(timing)!=len(probes) or not sum(b['truth_tokens'] for b in timing):
            raise ValueError('Missing development calibration cells')
        import torch
        hw=torch.cuda.get_device_name() if device=='cuda' else platform.machine()
        item=stamp(dict(model=model,source=export['sha256'],device=device,batch_size=batch_size,hardware=hw,
                  elapsed_seconds=monotonic()-start,source_model=meta,dimensions=dims,measurements=timing))
        write_once(dest,item)
        return dict(model=model,seconds=item['elapsed_seconds'],hardware=hw,calibrated_conditions=len(dims))
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)


def _shape(d,job):
    r=job.get('order')
    terms=2**d if job['method']=='lattice' else sum(comb(d,j) for j in range(1+min(r or 1,d)))
    n=min(2**d,job.get('budget') or 2**d)
    return n,terms


class CostModel:
    """Forecast full job wall time (including fit auditing) and independent truth construction."""
    def __init__(self,export,calibration):
        self.observed=defaultdict(list)
        for r in export['observations']:
            self.observed[r['method'],r['table']].append(r)
        self.hardware=calibration['hardware']
        self.cal=calibration
        self.gpu=[]
        cpu=[]
        for block in calibration['measurements']:
            for run in block['rows']:
                if run['queries'] and run['model_seconds']>0:
                    self.gpu.append((run['model_seconds']/run['queries'],block['L']))
                refs=self.observed[run['method'],run['table']]
                # Compare the same cold, low-order job, removing measured inference
                # to estimate host-side overhead. Fall back to the study-wide factor.
                same=[x for x in refs if x.get('timing_mode')=='cold' and x['budget']==run['budget']]
                if same:
                    dist=min(abs(x['d']-run['d']) for x in same)
                    base=median(max(.001,x['job_wall_seconds']-(x['model_seconds'] or 0))
                                for x in same if abs(x['d']-run['d'])==dist)
                    cpu.append(max(.001,run['job_wall_seconds']-run['model_seconds'])/base)
        if not self.gpu or not cpu:
            raise ValueError(f'{self.hardware}: missing matched loaded-device and Mac cold timings')
        self.cpu_factor=max(.5,median(cpu))
        self.cache={}

    def sec_per_query(self,length):
        # Use the slower observed rate. Avoid extrapolating a speed benefit for shorter prompts.
        return max(s*max(1,length/L) for s,L in self.gpu)

    def job(self,d,length,j):
        cachekey=(d,length,j['method'],j['table'],j['order'],j['budget'],j['anchor_n'],j['timing_mode'])
        if cachekey in self.cache:
            return self.cache[cachekey]
        ref=self.observed[j['method'],j['table']]
        if not ref:
            raise ValueError(f'Mac pilot contains no timing for {j["table"]}/{j["method"]}; cannot freeze')
        same=[x for x in ref if x['timing_mode']==j['timing_mode']]
        ref=same or ref
        def distance(x):
            target=j['order'] or 0
            observed=0 if j['method']=='lattice' else x['order'] or 0
            return (abs(d-x['d']),abs(target-observed),abs((j['budget'] or 0)-(x['budget'] or 0)),
                    abs(x['anchor_n']-j['anchor_n']))
        score=min(map(distance,ref))
        group=[x for x in ref if distance(x)==score]
        n,terms=_shape(d,j)
        x=group[0]
        n0,terms0=_shape(x['d'],x)
        # Dense weighted regression can cost quadratically with its number of columns.
        # The estimate is explicitly extrapolated whenever the corresponding shape was unobserved.
        factor=max(1,n/n0)*max(1,terms/terms0)**(2 if j['method'] in ('kernel','faithful') else 1)
        host=median(max(.001,g['job_wall_seconds']-(g['model_seconds'] or 0)) for g in group)
        if j['timing_mode']=='cold':
            paid=min(j['budget'] or n*8,max(1,median(g['queries'] or 0 for g in group))*max(1,n/n0))
        else:
            # Shared model outputs can include audit queries. Unknown fit-only inputs
            # use the observed actually evaluated fraction on the calibration workload.
            paid=median(g['model_rows'] or 0 for g in group)*max(1,n/n0)
        value=(self.cpu_factor*host*factor+paid*self.sec_per_query(length),bool(any(score)))
        self.cache[cachekey]=value
        return value

    def audit(self,d,length,law,complete):
        local=(1<<d) if complete else 128
        masks=min(1<<d,local+128*2+1+d+comb(d,2))
        # Fresh-bank audit on another 128 masks; deletion has the same deterministic donor game.
        inputs=masks if law=='deletion' else 8*(masks+min(128,1<<d))
        return inputs*self.sec_per_query(length)


def _schedule(c,dim,tier):
    low,high=min(dim.values()),max(dim.values())
    if low<=0 or high>16:
        return None,[]
    complete=high<=8 or c['exact_ten'] and low>=10 and high<=12
    condition=c | dict(actual_d=dim,complete_audit=complete)
    # Take the common order list. Construct exact jobs explicitly so a 10-token
    # passage can still be scored in all tokenizers when their actual lengths differ.
    jobs={}
    def add(method,table,order=None,budget=None,n=8,seed=0,mode='metered_replay',variant='primary'):
        j=dict(method=method,table=table,order=order,budget=budget,anchor_n=n,seed=seed,variant=variant,timing_mode=mode)
        jobs[identity(j)]=j
    orders=range(1,min(10,low)+1)
    if complete:
        add('lattice','A')
        for method in ('exact_ksii','faithful','sobol','proxyshap'):
            for r in orders:
                add(method,'A',r)
    spectrum=[16,32,64,128,256,512,1024,2048,4096] if tier=='extended' else [16,64,256,1024]
    upper=(1<<low)*(1 if c['intervention']=='deletion' else 8)
    for b in spectrum:
        if b>max(16,2*upper):
            break
        add('lattice','B',budget=b)
        for method in ('kernel','svarm','faithful','sobol','proxyshap'):
            for r in orders:
                add(method,'B',r,b)
    add('interpreto_sobol','attribution',budget=256)
    if c['live']:
        for name in ('lattice','kernel','svarm','faithful','sobol','proxyshap'):
            add(name,'B',None if name=='lattice' else 1,64,mode='cold')
    if tier=='extended' and c['split']=='development':
        for j in specifications(low,c,'replication'):
            if j['table']!='A' or complete:
                jobs[identity(j)]=j
    return condition,list(jobs.values())


def freeze(bundle,models,target,hard):
    if not 0<target<=hard<=72 or not models or len(set(models))!=len(models):
        raise ValueError('Require unique model names and 0 < target <= hard <= 72 hours')
    source=checked(bundle/'pilot_costs.json')
    cal={m:checked(bundle/(m+'-calibration.json')) for m in models}
    if any(v['model']!=m or v['source']!=source['sha256'] for m,v in cal.items()):
        raise ValueError('Every model must be calibrated against the same exported pilot')
    if len({v['batch_size'] for v in cal.values()})!=1:
        raise ValueError('Use the same requested batch size across model calibrations')
    estimators={m:CostModel(source,c) for m,c in cal.items()}
    evals=defaultdict(list)
    for case in source['cases']:
        if case['split']=='evaluation':
            evals[case['target_d']].append(case['id'])
    dev={c['id'] for c in source['cases'] if c['split']=='development'}
    candidates=[]
    max_count=min(map(len,evals.values()))
    for n in range(max_count,1,-1):
        chosen=dev | {case for items in evals.values() for case in items[:n]}
        for tier in ('extended','compact'):
            jobs,groups,omitted={},[],[]
            forecasts={}
            for m in models:
                timed=sum(b.get('truth_wall_seconds',0.)+sum(r['job_wall_seconds'] for r in b['rows'])
                          for b in cal[m]['measurements'])
                forecasts[m]={'condition_seconds':0.,'fit_seconds':0.,'extrapolated_fits':0,
                              'setup_seconds':max(0.,cal[m].get('elapsed_seconds',0.)-timed)}
            for c in source['conditions']:
                if c['case'] not in chosen:
                    continue
                meta={m:cal[m]['dimensions'][key(c)] for m in models}
                dim={m:val['d'] for m,val in meta.items()}
                spec,work=_schedule(c,dim,tier)
                if not work:
                    omitted.append({'condition':key(c),'dimensions':dim});continue
                groups.append(spec)
                jobs[key(c)]=work
                for m,est in estimators.items():
                    a=forecasts[m]
                    d,L=meta[m]['d'],meta[m]['L']
                    a['condition_seconds']+=est.audit(d,L,c['intervention'],spec['complete_audit'])
                    for j in work:
                        seconds,extrapolated=est.job(d,L,j)
                        a['fit_seconds']+=seconds
                        a['extrapolated_fits']+=extrapolated
            for a in forecasts.values():
                a['forecast_hours']=1.35*(a['setup_seconds']+a['condition_seconds']+a['fit_seconds'])/3600
            valid=all(any(c['intervention']==law and c['split']=='evaluation' for c in groups) for law in LAWS)
            valid &= any(c['complete_audit'] and c['split']=='evaluation' for c in groups)
            candidate=dict(heldout_per_bin=n,tier=tier,forecasts=forecasts,core_coverage=valid)
            candidates.append(candidate)
            if valid and max(x['forecast_hours'] for x in forecasts.values())<=target:
                result=stamp(dict(schema=FORMAT,status='ready',source=source['sha256'],models=models,
                           calibrations={m:cal[m]['sha256'] for m in models},batch_size=next(iter(cal.values()))['batch_size'],
                           forecast=candidate,candidate_forecasts=candidates,forecast_factor=1.35,seconds_limit=hard*3600,
                           cases=[c for c in source['cases'] if c['id'] in chosen],conditions=groups,jobs=jobs,
                           excluded_conditions=omitted,methods=['lattice','kernel','svarm','faithful','sobol','proxyshap'],
                           has_shared_complete_order_ten=any(c['complete_audit'] and min(c['actual_d'].values())>=10 for c in groups)))
                write_once(bundle/'frozen.json',result)
                return candidate | dict(status='ready',file=str(bundle/'frozen.json'),sha256=result['sha256'],
                                        complete_order_ten=result['has_shared_complete_order_ten'])
    result=stamp(dict(schema=FORMAT,status='minimum_exceeds_target_or_missing_coverage',source=source['sha256'],candidates=candidates))
    save(bundle/'forecast-only.json',result)
    return dict(status=result['status'],smallest=candidates[-1] if candidates else None)


def main():
    p=argparse.ArgumentParser(description=__doc__); commands=p.add_subparsers(dest='op',required=True)
    ex,ca,fr=[commands.add_parser(k) for k in ('export','calibrate','freeze')]
    for arg in (ex,ca,fr):
        arg.add_argument('--bundle',required=True,type=Path)
    for arg in (ex,ca):
        arg.add_argument('--work-dir',type=Path,default=ROOT.parent/'token_decomposition_study_results')
    ex.add_argument('--pilot-dir',required=True,type=Path);ex.add_argument('--per-bin',type=int,default=8)
    ex.add_argument('--wait',action='store_true',help='Wait for a healthy running supervisor, refresh final tables, then export candidates')
    ca.add_argument('model',choices=MODELS);ca.add_argument('--device',choices=('cuda','mps','cpu'),default='cuda')
    ca.add_argument('--batch-size',type=int,default=16);ca.add_argument('--max-minutes',type=float,default=45)
    fr.add_argument('--models',choices=MODELS,nargs='+',default=list(MODELS));fr.add_argument('--target-hours',type=float,default=48)
    fr.add_argument('--hard-hours',type=float,default=72)
    a=p.parse_args()
    if a.bundle.resolve().is_relative_to(ROOT):
        p.error('Choose an output bundle outside the code checkout')
    if a.op=='export': summary=export(a.pilot_dir,a.bundle,a.work_dir,a.per_bin,a.wait)
    elif a.op=='calibrate': summary=calibrate(a.model,a.bundle,a.work_dir,a.device,a.batch_size,a.max_minutes)
    else: summary=freeze(a.bundle,a.models,a.target_hours,a.hard_hours)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
