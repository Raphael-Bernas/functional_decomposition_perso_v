import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from frontier_games import FrontierGame, PhysicalMeter, _annotated_windows, _banks, _key
from scaling_eval import FitLimit


class ToyModelGame(FrontierGame):
    def evaluate_physical(self,rows):
        # Depend on sequence length and order; masking by zero and renumbering differ.
        scalars = rows @ np.arange(1,rows.shape[1]+1)
        return np.column_stack((np.repeat(scalars[:,None],129,axis=1),scalars,scalars+1.))


def toy(kind):
    a = np.array([5,1,1,9]); b = np.array([5,7,8,9]); c = np.array([5,3,4,9]);
    if kind=='deletion':
        b = np.array([5,-1,-1,9]); c = np.array([5,-1,1,9]);
    elif kind=='attention':
        b = np.array([5,-3,-3,9]); c = np.array([5,-3,1,9]);
    return ToyModelGame(SimpleNamespace(batch_size=10,model=SimpleNamespace(bos_token_id=None)),
        {'id':'toy','correct':1}, kind, (1,2),np.stack([a,b]),np.stack([c,c]),SimpleNamespace(native={}),
        {'d':2,'L_raw':4,'evidence_positions':[2],'offsets':[]},{})


def test_direct_deletion_deduplicates_distinct_masks_and_pays_native():
    g=toy('deletion'); meter=g.meter(budget=3)
    observed=g.values([0,1,2,3],meter)
    expected=np.array([5+2*9, 5+2*1+3*9, 5+2*1+3*9,5+2*1+3*1+4*9]); np.testing.assert_equal(observed[:,0],expected)
    assert len(g.physical_keys([0,1,2,3]))==3
    assert meter.counters()['queries']==meter.model_rows-meter.padded_rows==3
    assert meter.cold_tokens==4+2+3
    assert meter.model_tokens==10*(4+2+3)
    assert g.metadata['evidence_feature_indices']==[1]
    assert g.answer_details([0,3],meter)['choice_correct'].all()
    assert g.values([1],meter,g.fresh_anchors)[0,0]==observed[1,0]


def test_direct_attention_retains_repeated_token_positions_and_charges_each_distinct_mask():
    g=toy('attention')
    m=g.meter()
    observed=g.values([0,1,2,3],m)
    assert m.queries==4 and m.cold_tokens==16
    assert len(g.physical_keys([0,1,2,3]))==4
    assert not g.physical_keys([0,1,2]) & toy('deletion').physical_keys([0,1,2,3])
    assert g.unseen_anchors.shape==(0,4)
    np.testing.assert_equal(g.values([0,1,2,3],m,g.fresh_anchors),observed)
    a,_=_banks(g.recipient,g.positions,{},None,'attention',123)
    np.testing.assert_equal(a[1],g.baseline)


def test_swaps_match_analytic_finite_bank_and_do_not_spend_on_failed_batch():
    g=toy('all_placeholder'); meter=g.meter(budget=2)
    with pytest.raises(FitLimit): g.values([1,2],meter)
    assert meter.queries==meter.model_rows-meter.padded_rows==1
    single=g.values([1],meter)[0,0]
    assert single==np.mean([5+2*1+3*1+4*9,5+2*1+3*8+4*9])
    assert g.values([1],meter,1)[0,0]==5+2*1+3*1+4*9
    assert g.values([1],g.meter(),g.fresh_anchors)[0,0]!=single


def test_shared_numeric_replay_has_identical_cost_and_no_extra_real_rows():
    g=toy('deletion'); shared={}; m=g.meter(shared=shared)
    expected=g.values([0,1,2,3],m)
    r=g.meter(budget=3,shared=shared)
    np.testing.assert_equal(g.values([0,1,2,3],r),expected)
    assert m.queries==r.queries==r.replay_rows==3
    assert r.cold_tokens==m.cold_tokens
    assert r.model_rows==r.model_forwards==r.model_tokens==0
    assert set(shared)==g.physical_keys([0,1,2,3])


def test_contextual_no_substitute_stays_fixed_and_dense_prefix_has_every_editable_feature():
    class Sampler:
        def _draw(self, native,law,choices,n,rng): return rng.choice(choices,n)
    ids=np.array([4,8,9,10]); c={1:(),2:(3,4),3:(14,15)}
    a,b=_banks(ids,[1,2,3],c,Sampler(),'all_contextual',123)
    assert np.all(a[:,1]==8) and np.all(b[:,1]==8)
    np.testing.assert_equal(a[0],ids); assert np.all(a[1,2:]!=ids[2:]); assert np.all(a[:,0]==4)
    assert np.array_equal(a,_banks(ids,[1,2,3],c,Sampler(),'all_contextual',123)[0]); assert not np.array_equal(a,b)


def test_evidence_mapping_preserves_fixed_scaffold_and_coordinates():
    text='X. Warm day. Nice now. Q?'; a=text.index('Warm'); b=text.index(' Q?'); e=text.index('Nice')
    c={'id':'abc','text':text,'mutable_span':[a,b],'evidence_spans':[(e,e+4)]}
    windows=list(_annotated_windows(c)); assert windows
    for w in windows:
        assert w['text'][slice(*w['evidence_spans'][0])]=='Nice'
        assert w['text'].endswith(' Q?')
        assert w['source_evidence_fraction']==1.
    assert _key([4,-1,6])==_key([4,6]); assert _key([4,6])!=_key([6,4])


def test_fixed_batch_protocol_detects_position_dependence_and_distinguishes_singleton_drift():
    from frontier_games import _same_shape_check
    rows=np.array([[1,2],[4,2],[6,9]])
    def shape_only(x):
        return np.broadcast_to((x.sum(axis=1)+.01*len(x))[:,None],(len(x),129))
    ok=_same_shape_check(rows,4,shape_only,lambda:None)
    assert ok['passed'] and ok['max_padded_difference']==0 and ok['max_singleton_difference']>0
    def position_specific(x): return shape_only(x)+np.arange(len(x))[:,None]
    assert not _same_shape_check(rows,4,position_specific,lambda:None)['passed']
    assert _same_shape_check(rows,1,position_specific,lambda:None)['passed']


def test_unseen_donors_exclude_common_original_and_are_unique():
    g=toy('all_placeholder')
    assert len(g.unseen_anchors)==1
    assert _key(g.unseen_anchors[0]) not in {_key(a) for a in g.anchors}
    assert toy('deletion').unseen_anchors.shape==(0,4)
