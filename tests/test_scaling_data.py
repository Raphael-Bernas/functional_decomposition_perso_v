"""Geometry, sampling and intervention equivalence for the long-passage benchmark."""
from pathlib import Path
import re
from types import SimpleNamespace
import numpy as np
import pytest

from interventions import DonorSampler, calibrate_pairs
from scaling_data import (
    TARGET_LENGTHS, _pair_scores, _case, choose_cases, condition_specs,
    prepare_case, make_banks, make_partition,
)


class Tokenizer:
    all_special_ids = []
    def __init__(self):
        self.vocab = {s:i for i,s in enumerate((' ', '.', '?', '0', ',', 'the', 'this', 'cat', 'dog', '!', 'fixed'))}
    def get_vocab(self):
        return self.vocab
    def encode(self, text, **kwargs):
        if text in self.vocab: return [self.vocab[text]]
        return self(text)['input_ids']
    def __call__(self, texts, **kwargs):
        if isinstance(texts,str):
            offsets = [m.span() for m in re.finditer(r'\w+|[^\s\w]',texts)]
            return dict(offset_mapping=offsets,input_ids=[self.vocab.get(texts[a:b],0) for a,b in offsets])
        batch = [self(t) for t in texts]
        return {k:[d[k] for d in batch] for k in ('offset_mapping','input_ids')}


def test_positions_and_donor_design():
    tok = Tokenizer()
    sampler = DonorSampler(tok,np.ones(len(tok.vocab)),context_alternatives={'the':['this'],'cat':['dog']})
    api = SimpleNamespace(sampler=sampler,nlp=None)
    case = dict(text='fixed the cat! fixed',mutable_span=[6,14],evidence_spans=[(10,13)])
    pa,g = prepare_case(case,api,'all')
    pm,gm = prepare_case(case,api,'matched')
    assert pa.active==(1,2,3) and pm.active==(1,2)
    assert g['d']==gm['d']==3 and g['L_raw']==5 and g['evidence_positions']==[2]
    assert g['matched_fraction']==pytest.approx(2/3)
    with pytest.raises(ValueError,match='matched'):
        make_banks(pa,api,'coherent',19)
    for prep, law in ((pa,'uniform'),(pm,'coherent')):
        rows, audit = make_banks(prep,api,law,19,density='full_control',anchors=4)
        assert np.all(rows['anchors'][0]==prep.ids)
        assert audit['fit']['measured']['anchors']['changes_per_row'][1]==len(prep.active)
        fixed = sorted(set(range(len(prep.ids)))-set(prep.active))
        assert all(np.all(bank[:,fixed]==prep.ids[fixed]) for bank in rows.values())
    grouped,_ = make_partition(pa,api,{},'contiguous_2',None,1,16)
    assert grouped==((1,2),(3,))


def test_manifest_disjoint_and_reserved_128():
    tok=Tokenizer()
    cases=[]
    for n in TARGET_LENGTHS:
        for i in range(6):
            s=' '.join(['cat']*(n-1)+[f'dog{i}'])
            cases.append(_case('fake',f'{n}-{i}',s,s,(0,len(s)),('A','B'),0))
    manifest=choose_cases(cases,{'gemma':tok,'qwen':tok},42,[2]*6,1)
    assert len({c['passage_id'] for c in manifest})==len(manifest)==18
    assert {c['split'] for c in manifest if c['geometry']['qwen']['d']==128}=={'evaluation','calibration'}
    assert manifest==choose_cases(cases,{'gemma':tok,'qwen':tok},42,[2]*6,1)
    assert {x[2] for x in condition_specs({'target_d':8}) if x[0]=='matched'}.__len__()==16
    assert ('all','coherent','position','standard') not in condition_specs({'target_d':128})


def test_streamed_pair_grouping_matches_original():
    rng=np.random.default_rng(42)
    rows=rng.integers(10,size=(4,9))
    def f(x):
        return np.column_stack((x[:,0]*x[:,2]+2*x[:,4], x[:,1]+x[:,3]**2))
    active=(0,1,2,4,7)
    a=calibrate_pairs(rows,active,f,batch_size=4)
    b=_pair_scores(rows,active,f,4,None)
    for k in ('strength','energy','potential'):
        np.testing.assert_allclose(a[k],b[k])


def test_multirc_sentence_windows_keep_and_rebase_an_entire_evidence_set(tmp_path):
    import io
    import json
    import tarfile
    from scaling_data import _multirc_cases
    path=tmp_path/'multirc.tar.gz'
    ann=dict(annotation_id='doc:0:1',classification='True',query='What animal? || Dog',
             evidences=[[dict(docid='doc',start_token=3,end_token=5,text='the dog')]])
    files={'multirc/val.jsonl':json.dumps(ann)+'\n','multirc/test.jsonl':'',
           'multirc/docs/doc':'not relevant .\nthe dog barks .\nNext line .'}
    with tarfile.open(path,'w:gz') as archive:
        for name,value in files.items():
            raw=value.encode(); info=tarfile.TarInfo(name); info.size=len(raw)
            archive.addfile(info,io.BytesIO(raw))
    cases=list(_multirc_cases(path,42))
    assert len({c['passage_id'] for c in cases})==1
    assert any(c['text'][slice(*c['mutable_span'])]=='the dog barks .' for c in cases)
    assert all(c['text'][slice(*c['evidence_spans'][0])]=='the dog' for c in cases)
