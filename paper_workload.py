"""Outcome-blind design and cost estimates for the 48-hour token benchmark."""
from collections import defaultdict
from functools import lru_cache
import gzip
import json
from math import comb
from pathlib import Path
from statistics import median

from frontier_freeze import key, stamp
from frontier_protocol import SEED
from models import PAPER_MODELS
from frontier_store import identity, save

ROOT = Path(__file__).resolve().parent
PORTABLE = ROOT/'assets'/'paper_run'/'pilot.json.gz'
MODELS = PAPER_MODELS
METHODS = ('lattice','kernel','svarm','faithful','sobol','proxyshap')
LAWS = ('attention','deletion','all_placeholder','all_contextual','informative_placeholder','informative_contextual')
CAL_SECONDS = 2*3600
TOTAL_SECONDS = 48*3600
REPORT_SECONDS = 2*3600
EXPECTED_REPORT_SECONDS = 1800
TARGET_HOURS = 40
MARGIN = 1.35
PARAMETER_RATIOS = {'qwen2b':2.0/.8,'llama':1.23/.8,'gemma-base':2.3/.8}


def packaged():
    with gzip.open(PORTABLE,'rt') as f:
        source=json.load(f)
    digest=source.pop('sha256')
    if digest!=identity(source):
        raise ValueError('The portable pilot profile failed its checksum')
    source['sha256']=digest
    return source


def pack_pilot(source, pilot, dest):
    """Build the portable profile from the terminal pilot export. No response or passage text."""
    names=('method','table','d','order','budget','anchor_n','timing_mode','intervention')
    costs=defaultdict(list)
    for row in source['observations']:
        obs=dict(row)
        if obs['method']=='lattice':
            obs['order']=None
        costs[tuple(obs[n] for n in names)].append(row)
    fits=[]
    for group,rows in costs.items():
        times=[r['job_wall_seconds'] for r in rows]
        gpu=[r['model_seconds'] or 0 for r in rows]
        fits.append(dict(zip(names,group),gpu=median(gpu),cpu=median(max(0,x-y) for x,y in zip(times,gpu)),
                         tokens=median(r['model_tokens'] or 0 for r in rows),
                         queries=median(r['queries'] or 0 for r in rows),n=len(rows)))
    audits=[]
    for path in sorted(pilot.glob('cases/*/*/truth_cost.json')):
        condition=json.loads((path.parent/'condition.json').read_text())
        audit=json.loads(path.read_text())
        audits.append(dict(law=condition['intervention'], d=condition['d'], passage_d=condition['d_passage'], L=condition['L'],
            complete=(path.parent/'degree_floor.json').is_file(),
            gpu=audit['model_seconds'],cpu=max(0,audit['seconds']-audit['model_seconds'])))
    if not audits or not fits:
        raise ValueError('Pilot timings are missing')
    overhead=source['pilot_active_seconds']-sum(r['job_wall_seconds'] for r in source['observations'])-sum(r['cpu']+r['gpu'] for r in audits)
    cases=[{k:c[k] for k in ('id','split','passage_id','target_d','d','L_raw','gold','evidence_contrast')} |
           dict(text_sha256=_text_hash(c['text'])) for c in source['cases']]
    data=stamp(dict(schema=1,pilot_sha256=source['sha256'],pilot_active_seconds=source['pilot_active_seconds'],
        measured_jobs=len(source['observations']),measured_conditions=len(audits),overhead_seconds=max(0,overhead),
        measured_fit_inference_seconds=sum(r['model_seconds'] or 0 for r in source['observations']),
        cases=cases,conditions=source['conditions'],fits=fits,audits=audits))
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(gzip.compress(json.dumps(data,sort_keys=True,separators=(',',':')).encode(),mtime=0))


def _text_hash(text):
    from hashlib import sha256
    return sha256(text.encode()).hexdigest()


def hydrate(source,work):
    """Verify every selected public document against the original outcome-blind manifest."""
    from frontier_games import _candidates
    cases={c['id']:c for c in source['cases']}
    found={}
    for seed,split in [(SEED,'development'),(SEED+1,'evaluation')]:
        wanted={c['id'] for c in cases.values() if c['split']==split}
        for c in _candidates(work,seed):
            if c['id'] not in wanted: continue
            spec=cases[c['id']]
            if spec['text_sha256']!=_text_hash(c['text']) or spec['passage_id']!=c['passage_id'] or spec['gold']!=c['correct']:
                raise ValueError(f'Candidate disagrees with original pinned data: {c["id"]}')
            found[c['id']]=c|spec
            wanted.remove(c['id'])
            if not wanted: break
        if wanted:
            raise ValueError(f'Missing {len(wanted)} public cases; install the pinned benchmark assets')
    return stamp(dict(schema=1,profile='paper',cost_source=source['sha256'],
                      cases=[found[c['id']] for c in source['cases']],conditions=paper_conditions(source)))


def paper_conditions(source):
    conditions=list(source['conditions'])
    seen={key(c) for c in conditions}
    for c in list(conditions):
        if c['intervention']!='deletion': continue
        additions=['attention']
        if c['split']=='evaluation' and c['target_d'] in (6,8):
            additions.extend(('all_uniform','all_zipf'))
        for law in additions:
            row=dict(c,intervention=law,exact_ten=False,sensitivity=law not in LAWS)
            if key(row) not in seen:
                conditions.append(row)
                seen.add(key(row))
    return conditions


class Estimate:
    """Rescale job and evaluation cost separately. Rank or fidelity never enter a forecast."""
    def __init__(self, source, gpu, cpu, attention_factor=1.5):
        self.fits=defaultdict(list)
        for r in source['fits']:
            self.fits[r['method'],r['table']].append(r)
        self.audits=source['audits']
        self.gpu=gpu
        self.cpu=cpu
        self.attention_factor=attention_factor
        self.setup=source['overhead_seconds']/source['measured_conditions']

    @lru_cache(maxsize=260000)
    def job(self, method, table, d, r, b, anchors, mode, law):
        if law=='attention':
            g,h,_=self.job(method,table,d,r,b,anchors,mode,'deletion')
            return g*self.attention_factor,h,1
        raw=self.fits[method,table]
        if not raw:
            raise ValueError(f'Pilot measured no {method}/{table} fits')
        def distance(q):
            return (q['timing_mode']!=mode, q['intervention']!=law, abs(q['d']-d),
                    abs((q['order'] or 0)-(r or 0)), abs((q['budget'] or 0)-(b or 0)),abs(q['anchor_n']-anchors))
        dist=min(map(distance,raw))
        nearest=[q for q in raw if distance(q)==dist]
        q=nearest[0]
        if method=='lattice':
            growth=2**max(0,d-q['d']) if table=='A' else max(1,(b or 1)/(q['budget'] or 1))
        else:
            terms=lambda k,n: sum(comb(n,j) for j in range(min(n,k or 1)+1))
            growth=max(1,terms(r,d)/terms(q['order'],q['d']))
            if method in ('faithful','kernel'): growth**=1.5
        observed=median(row['gpu'] for row in nearest)
        host=median(row['cpu'] for row in nearest)
        return observed*growth*self.gpu, host*growth*self.cpu, int(any(dist))

    def cost(self, job, d, law):
        return self.job(job['method'],job['table'],d,job['order'],job['budget'],
                        job['anchor_n'],job['timing_mode'],law)

    def acquisition(self,d,L,law,complete):
        if law=='attention':
            g,h=self.acquisition(d,L,'deletion',complete)
            return g*self.attention_factor,h
        rows=[r for r in self.audits if r['law']==law]
        dist=lambda r:(r['complete']!=complete,abs(r['d']-d))
        closest=min(map(dist,rows))
        rows=[r for r in rows if dist(r)==closest]
        # Previously seen keys can hit across arms. Preserve measured warm fractions,
        # accounting for larger complete cubes and longer decode sequences.
        gpu=median(r['gpu']*max(1,L/r['L'])*(2**max(0,d-r['d']) if complete else 1) for r in rows)
        return self.gpu*gpu,self.cpu*(self.setup+median(r['cpu'] for r in rows))


def calibrated_factors(source,cal):
    refs=[r for r in source['fits'] if r['table']=='B' and r['timing_mode']=='cold']
    gpu,cpu=[],[]
    for block in cal['measurements']:
        for obs in block['rows']:
            if obs['intervention']=='attention': continue
            if not obs['model_seconds'] or not obs['queries']: continue
            near=[r for r in refs if r['method']==obs['method'] and r['budget']==obs['budget'] and r['gpu']>0 and r['queries']]
            if not near: continue
            dist=lambda r:(r['intervention']!=obs['intervention'],abs(r['d']-obs['d']),abs((r['order'] or 0)-(obs['order'] or 0)))
            target=min(map(dist,near)); near=[r for r in near if dist(r)==target]
            per_query=median(r['gpu']/r['queries'] for r in near)
            gpu.append(obs['model_seconds']/obs['queries']/per_query)
            cpu.append(max(.001,obs['job_wall_seconds']-obs['model_seconds'])/max(.001,median(r['cpu'] for r in near)))
    if not gpu: raise ValueError('No matched nonzero model timings from the calibration')
    return median(gpu), max(.5,median(cpu))


def job_stage(j):
    if j['timing_mode']=='cold' or j['seed']>0 or j['variant']!='primary': return 'frozen'
    if j['table']=='attribution' or j['table']=='A' and j['order'] in (None,1,3,10): return 'paper_core'
    if j['table']=='B' and j['budget']==128 and j['order'] in (None,1,3): return 'paper_core'
    return 'paper_curve'


def schedule(c,dim,tier,complete,cold,repeat):
    low,high=min(dim.values()),max(dim.values())
    if not 1<=low<=high<=16: return None,[]
    jobs={}
    def add(m,t,r=None,b=None,n=8,seed=0,mode='metered_replay',variant='primary'):
        j=dict(method=m,table=t,order=r,budget=b,anchor_n=n,seed=seed,timing_mode=mode,variant=variant)
        jobs[tuple(j.values())]=j
    orders=list(range(1,min(10,low)+1))
    if complete:
        add('lattice','A')
        for r in orders:
            for m in ('exact_ksii','faithful','sobol','proxyshap'): add(m,'A',r)
    # Mandatory matched savings panel, acquired early on every intervention.
    for n in (2,4,8):
        for m in METHODS:
            for r in ([None] if m=='lattice' else sorted(set((1,min(3,low))))):
                add(m,'B',r,128,n)
    spectrum=(16,32,64,128,256,512,1024,2048,4096) if tier=='extended' else (16,64,128,256,1024,4096)
    upper=(1<<low)*(1 if c['intervention'] in ('deletion','attention') else 8)
    for b in spectrum:
        if b//2>=upper: break
        for m in METHODS:
            for r in ([None] if m=='lattice' else orders): add(m,'B',r,b)
    add('interpreto_sobol','attribution',b=256)
    if repeat:
        for m in METHODS[1:]:
            for n in (2,4,8):
                for r in sorted(set((1,min(3,low)))): add(m,'B',r,128,n,seed=1)
        if complete: add('lattice','A',variant='reference_cutoff')
    if cold:
        # Standalone hardware timings at every valid order; matching replay costs are available.
        for m in METHODS:
            for r in ([None] if m=='lattice' else orders):
                add(m,'B',r,64)
                add(m,'B',r,64,mode='cold')
        if complete:
            for m in ('lattice','exact_ksii','faithful','sobol','proxyshap'):
                for r in ([None] if m=='lattice' else orders): add(m,'A',r,mode='cold')
    return c|dict(actual_d=dim,complete_audit=complete,cold_sentinel=cold,seed_repeat=repeat),list(jobs.values())


def candidate_design(bundle, geometry, per_bin, tier):
    """Use only the public split, passage strata and tokenizer geometry for allocation."""
    bins=defaultdict(list)
    for case in bundle['cases']:
        if case['split']=='evaluation':
            bins[case['target_d']].append(case)
    def dims(case,law):
        k=key(dict(case=case['id'],intervention=law))
        return {m:geometry[m][k]['d'] for m in MODELS}
    eligible={b:[case for case in rows if all(
        1<=v<=16 for law in LAWS for v in dims(case,law).values())] for b,rows in bins.items()}
    order_ten=[case for rows in eligible.values() for case in rows
               if min(dims(case,'deletion').values())>=10 and max(dims(case,'deletion').values())<=12]
    if not order_ten: raise ValueError('No common feasible, exhaustive tenth-order deletion game')
    sentinel=min(order_ten,key=lambda case:(max(dims(case,'deletion').values()),abs(case['target_d']-10),case['id']))
    b=sentinel['target_d']
    eligible[b]=[sentinel]+[c for c in eligible[b] if c!=sentinel]
    if any(len(eligible.get(b,[]))<per_bin for b in (6,8,10,12)):
        return None
    cases=[eligible[b][i] for i in range(per_bin) for b in (6,8,10,12)]
    byid={c['id']:c for c in cases}
    ordered={c['id']:i for i,c in enumerate(cases)}
    conds=sorted((c for c in paper_conditions(bundle) if c['case'] in byid),
                 key=lambda c:(c['sensitivity'],(LAWS.index(c['intervention'])-ordered[c['case']])%len(LAWS)
                               if c['intervention'] in LAWS else 0,ordered[c['case']]))
    conditions=[]; jobs={}
    for c in conds:
        case=byid[c['case']]; law=c['intervention']; d=dims(case,law)
        if c['sensitivity'] and case!=eligible[case['target_d']][0]: continue
        exact10=case==sentinel and law=='deletion'
        live=exact10 or case==eligible[6][0] and law in ('deletion','attention','all_placeholder')
        complete=max(d.values())<=8 or exact10
        repeat=not c['sensitivity'] and case==eligible[case['target_d']][0] and law==('deletion','all_placeholder','all_contextual','informative_placeholder')[(case['target_d']-6)//2]
        condition,js=schedule(dict(c,exact_ten=exact10,live=live),d,tier,complete,live,repeat)
        if condition is None: continue
        conditions.append(condition); jobs[key(c)]=js
    return dict(cases=cases,conditions=conditions,jobs=jobs,exact_ten_case=sentinel['id'],per_bin=per_bin,tier=tier)


def costing(design,geometry,estimators):
    results={}
    for model,est in estimators.items():
        gpu=cpu=0.; extrapolated=jobs=0
        for c in design['conditions']:
            k=key(c); geom=geometry[model][k]; d=geom['d']
            x,y=est.acquisition(d,geom['L'],c['intervention'],c['complete_audit'])
            gpu+=x; cpu+=y
            for j in design['jobs'][k]:
                x,y,outside=est.cost(j,d,c['intervention'])
                gpu+=x; cpu+=y
                extrapolated+=outside; jobs+=1
        results[model]=dict(model_hours=gpu/3600,host_hours=cpu/3600,extrapolated_jobs=extrapolated,jobs=jobs,
            forecast_hours=(CAL_SECONDS+EXPECTED_REPORT_SECONDS+MARGIN*(gpu+cpu))/3600)
    return results


def prior(source,per_bin=4):
    """Illustrative scenarios before CUDA calibration, using Qwen pilot geometry."""
    cases={c['id']:c for c in source['cases']}
    geom={}
    for c in paper_conditions(source):
        case=cases[c['case']]; d=case['d']; law=c['intervention']
        if law.startswith('informative'):
            records=[r for r in source['audits'] if r['law']==law and r['passage_d']==d]
            d=round(median(r['d'] for r in records))
        geom[key(c)]=dict(d=d,L=case['L_raw']+1)
    geometry=dict.fromkeys(MODELS,geom)
    design=candidate_design(source,geometry,per_bin,'compact')
    estimates=costing(design,geometry,{'qwen2b':Estimate(source,1,1)})
    bare=estimates['qwen2b']
    return dict(passages=len(design['cases']),conditions=len(design['conditions']),jobs=bare['jobs'],
                reference_inference_hours=bare['model_hours'],reference_host_hours=bare['host_hours'],
                extrapolated_jobs=bare['extrapolated_jobs'],margin=MARGIN,reserved_calibration_hours=CAL_SECONDS/3600,
                expected_reporting_hours=EXPECTED_REPORT_SECONDS/3600,
                forecast_hours={m:{str(speed):round((CAL_SECONDS+EXPECTED_REPORT_SECONDS)/3600+MARGIN*(bare['host_hours']+
                    bare['model_hours']*factor/speed),2) for speed in (1,2,4)} for m,factor in PARAMETER_RATIOS.items()})


def freeze(bundle,source,calibrations,target_hours=TARGET_HOURS):
    from models import get_model
    if not 2<target_hours<=46: raise ValueError('Target must be above 2 hours and at most 46 hours with contingency')
    geometry={}; estimators={}; calibration={}
    for model in MODELS:
        c=calibrations[model]; spec=get_model(model); meta=c['source_model']
        if (c['model']!=model or c['source']!=bundle['sha256'] or meta['model']!=spec.hub_id or
            meta['revision']!=spec.revision or not 0<c['elapsed_seconds']<=CAL_SECONDS or c['device']!='cuda'):
            raise ValueError(f'Invalid checkpoint, device, timing, or candidate manifest for {model}')
        gpu,cpu=calibrated_factors(source,c)
        ratios={b['rows'][0]['intervention']:b['truth_model_seconds']/max(1,b['truth_tokens']) for b in c['measurements']}
        attention=max(1.,ratios['attention']/ratios['deletion'])
        estimators[model]=Estimate(source,gpu,cpu,attention)
        geometry[model]=c['dimensions']
        calibration[model]=dict(sha256=c['sha256'],hardware=c['hardware'],batch_size=c['batch_size'],
            measured_seconds=c['elapsed_seconds'],checkpoint=spec.hub_id,revision=spec.revision,
            relative_inference_cost=gpu,relative_host_cost=cpu,attention_inference_multiplier=attention)
    if len({c['batch_size'] for c in calibration.values()})!=1: raise ValueError('Calibrate all models with the same batch size')
    candidates=[]
    # Prefer independent passages over finer budget resolution. Two passages per stratum is the minimum.
    for n in range(8,1,-1):
        for tier in ('extended','compact'):
            design=candidate_design(bundle,geometry,n,tier)
            if design is None: continue
            forecasts=costing(design,geometry,estimators)
            candidates.append(dict(per_bin=n,tier=tier,forecasts=forecasts))
            if max(v['forecast_hours'] for v in forecasts.values())<=target_hours:
                plan=dict(schema=1,status='ready',protocol='paper_run_v1',models=list(MODELS),
                    seconds_limit=TOTAL_SECONDS-CAL_SECONDS-REPORT_SECONDS,calibration_seconds_limit=CAL_SECONDS,
                    reporting_seconds_limit=REPORT_SECONDS,
                    total_seconds_limit=TOTAL_SECONDS,cost_source=source['sha256'],manifest_source=bundle['sha256'],
                    calibration=calibration,forecast=forecasts,forecast_margin=MARGIN,target_hours=target_hours,**design)
                return stamp(plan),candidates
    return None,candidates
