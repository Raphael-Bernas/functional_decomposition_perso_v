"""Outcome-blind allocation of complete and budgeted fits for the Mac pilot."""
from hashlib import sha256

SEED = 20261211
DIRECT = ('deletion', 'attention')
MAIN = ('deletion','all_placeholder','informative_contextual','informative_placeholder','all_contextual')
BUDGETS = tuple(2**i for i in range(4,13))


def seed_for(*items):
    return int.from_bytes(sha256(str(items).encode()).digest()[:4], 'little')


def conditions(cases):
    buckets = {d:[c for c in cases if c['target_d']==d] for d in (6,8,10,12)}
    # Interleave sizes, tasks, and interventions. Reserve an evaluation order-ten game early.
    ordered = [buckets[d][i] for i in range(4) for d in (6,10,8,12)]
    first = ordered[0]
    priority = [(first,'deletion'),(buckets[10][1],'deletion')]
    main = [(c,MAIN[(j+i)%len(MAIN)]) for j in range(len(MAIN)) for i,c in enumerate(ordered)]
    sensitivity = [(c,law) for c in (first,buckets[8][1]) for law in ('all_uniform','all_zipf')]
    seen, answer = set(), []
    for c,law in [*priority,*main,*sensitivity]:
        key = c['id'],law
        if key in seen:
            continue
        seen.add(key)
        answer.append(dict(case=c['id'], intervention=law, split=c['split'],target_d=c['target_d'],
            exact_ten=law=='deletion' and c['id'] in {buckets[10][0]['id'],buckets[10][1]['id']},
            live=(c['split']=='development' and law=='deletion' and c['target_d'] in (6,10)
                  or c['id']==buckets[6][1]['id'] and law in ('deletion','all_placeholder')),
            sensitivity=law in ('all_uniform','all_zipf')))
    return answer


def specifications(d, condition, phase):
    complete = d <= 8 or condition['exact_ten'] and d == 10
    orders = list(range(1,min(d,10)+1))
    # A full donor prefix remains in the sampled comparison; smaller prefixes are an
    # independently matched sensitivity at one common budget, including the lattice.
    def spec(method, table, order=None, budget=None, n=8, seed=0, variant='primary', mode='metered_replay'):
        return dict(method=method,table=table,order=order,budget=budget,anchor_n=n,seed=seed,
                    variant=variant,timing_mode=mode)
    if phase == 'core':
        if complete:
            yield spec('lattice','A')
        # A matched early budget immediately yields a six-method comparison on each passage.
        if complete:
            for method in ('exact_ksii','faithful','sobol','proxyshap'):
                for r in sorted(set([1,min(3,d), *([d] if condition['exact_ten'] else [])])):
                    yield spec(method,'A',r)
        for method in ('lattice','kernel','svarm','faithful','sobol','proxyshap'):
            for r in ([None] if method=='lattice' else sorted(set((1,min(3,d))))):
                yield spec(method,'B',r,64)
        if condition['live']:
            for method in ('lattice','kernel','svarm','faithful','sobol','proxyshap'):
                yield spec(method,'B',None if method=='lattice' else 1,64,mode='cold')
        yield spec('interpreto_sobol','attribution',budget=256)
    elif phase == 'frontiers':
        if complete:
            for method in ('exact_ksii','faithful','sobol','proxyshap'):
                for r in orders:
                    yield spec(method,'A',r)
        ceiling = (1<<d)*(1 if condition['intervention'] in DIRECT else 8)
        for b in BUDGETS:
            if b//2 >= ceiling:
                break
            for method in ('lattice','kernel','svarm','faithful','sobol','proxyshap'):
                for r in ([None] if method=='lattice' else orders):
                    yield spec(method,'B',r,b)
    else:
        if condition['live']:
            # True standalone wall times for each order with an empty response cache.
            # The full donor / complete reference and the budgeted protocol both have
            # matching cold sentinels. Exhaustive scoring labels are timed separately.
            if complete:
                for method in ('lattice','exact_ksii','faithful','sobol','proxyshap'):
                    for r in ([None] if method=='lattice' else orders):
                        yield spec(method,'A',r,mode='cold')
            for method in ('lattice','kernel','svarm','faithful','sobol','proxyshap'):
                for r in ([None] if method=='lattice' else orders):
                    yield spec(method,'B',r,64,mode='cold')
        if condition['split']=='development' or condition['sensitivity']:
            if complete:
                yield spec('lattice','A',variant='reference_cutoff')
            for n in (2,4,8):
                for seed in (0,1):
                    for method in ('lattice','kernel','svarm','faithful','sobol','proxyshap'):
                        if method=='lattice' and seed:
                            continue
                        for r in ([None] if method=='lattice' else sorted(set((1,min(3,d))))):
                            yield spec(method,'B',r,128,n,seed)
