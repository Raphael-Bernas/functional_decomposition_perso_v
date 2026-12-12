"""Acquire and cache benchmark labels independently of every fit."""
from pathlib import Path
import numpy as np
from frontier_analysis import Audits, probes, truth_floor
from frontier_protocol import DIRECT, seed_for, SEED
from frontier_store import arrays, save


def batch_stability(game, guard):
    """Independent numerical control. Compare the same physical IDs alone and in a mixed batch."""
    from time import monotonic
    from frontier_games import _same_shape_check
    full = (1 << game.d) - 1
    if game.intervention in DIRECT:
        probes_to_use = [full ^ (1 << i) for i in range(min(3, game.d))]
    else:
        probes_to_use = [0, full, full ^ 1]
    grouped = {}
    for key in sorted(game.physical_keys(probes_to_use)):
        grouped.setdefault(len(key), []).append(key)
    keys = max(grouped.values(), key=len)[:3]
    rows = np.stack([np.frombuffer(k, '<i4') for k in keys])
    start = monotonic()
    model = game.oracle.model.inner
    before = model.counters()
    def evaluate(points):
        views, _ = game.oracle._views(model.logits(points),False)
        return np.column_stack((views['top128_other'],views['choice_raw_probability']))
    check = _same_shape_check(rows,game.batch_size,evaluate,guard)
    after = model.counters()
    return dict(batch_size=game.batch_size, distinct_examples=len(keys),physical_ids=rows.tolist(),
                synchronized_seconds=monotonic()-start, cost={k:after[k]-v for k,v in before.items()},
                max_abs_tolerance=1.e-6,max_tv_tolerance=1.e-5,**check)


def prepare_audit(game, directory, shared, guard, complete):
    directory = Path(directory)
    import json
    stability_file = directory/'batch_stability.json'
    if not stability_file.is_file():
        save(stability_file,batch_stability(game,guard))
    stability = json.loads(stability_file.read_text())
    if stability['batch_size'] != game.batch_size or not stability['passed']:
        raise ValueError(f'Physical batch protocol failed its numerical check. See {stability_file}')
    masks, weights = probes(game.d,seed_for(SEED,game.case['id'], game.intervention),complete)
    if game.intervention in DIRECT:
        del masks['fresh']
    elif len(game.unseen_anchors):
        masks['fresh_unseen'] = masks['fresh']
    path = directory/'truth.npz'
    if not path.exists():
        meter = game.meter(guard=guard,shared=shared)
        buf = {}
        for name, ids in masks.items():
            bank = {'fresh':game.fresh_anchors,'fresh_unseen':game.unseen_anchors}.get(name,game.anchors)
            batches = [game.values(ids[i:i+48],meter,bank) for i in range(0,len(ids),48)]
            buf['y_'+name] = np.concatenate(batches)
            buf['m_'+name] = ids
        answers = game.answer_details(masks['global'],meter)
        for k,v in answers.items():
            buf['ans_'+k] = v
        val_keys = game.physical_keys(masks['validation'])
        buf['validation_queries'] = np.array(len(val_keys | {game.native_key}))
        buf['complete'] = np.array(complete)
        if complete:
            save(directory/'degree_floor.json',truth_floor(buf['y_local'],game.d))
        save(directory/'truth_cost.json',meter.counters())
        arrays(path,buf)
    with np.load(path,allow_pickle=False) as data:
        if bool(data['complete']) != complete or any(not np.array_equal(data['m_'+n],ids) for n,ids in masks.items()):
            raise ValueError('Saved audit uses a different game or selectors')
        y = {n:data['y_'+n] for n in masks}
        raw = data['ans_choice_raw']
        answer = dict(global_correct=raw.mean(axis=1).argmax(axis=1)==game.gold,
                      hybrid_correct=data['ans_choice_correct'],hybrid_y=data['ans_model_values'])
        val_q = int(data['validation_queries'])
    return Audits(game.d,masks,y,weights,answer,game.metadata['evidence_feature_indices']), val_q
