import re

import pytest

import replication_panel as panel
from models import PAPER_MODELS


class WordTokenizer:
    """Whitespace-preserving token text, optionally with a different tokenization of a word."""
    def __init__(self, split=None):
        self.split = split
        self.vocab = {}
        self.texts = {}

    def _row(self, text):
        offsets=[]
        for m in re.finditer(r'\s*\S+',text):
            a,b=m.span()
            offsets.extend([(a,b-1),(b-1,b)] if text[a:b].strip()==self.split else [(a,b)])
        ids=[]
        for a,b in offsets:
            value=text[a:b]
            token=self.vocab.setdefault(value,len(self.vocab))
            self.texts[token]=value
            ids.append(token)
        return {'offset_mapping':offsets,'input_ids':ids}

    def __call__(self, text, **kwargs):
        if isinstance(text,str):
            return self._row(text)
        rows=[self._row(s) for s in text]
        return {k:[r[k] for r in rows] for k in ('offset_mapping','input_ids')}

    def encode(self, text, **kwargs):
        return self._row(text)['input_ids']

    def batch_decode(self, batch, **kwargs):
        return [''.join(self.texts[i] for i in row) for row in batch]


def readers():
    return {m:WordTokenizer() for m in PAPER_MODELS}


def item(task, number, length):
    passage=' '.join(f'{task}{number}w{i}' for i in range(length))
    text='Q: '+passage+' Answer:'
    return dict(id=f'id{task}{number}', passage_id=f'hash{task}{number}', source_id=f'{task}/{number}:1',
                text=text, mutable_span=[3,3+len(passage)], labels=['A','B'],
                correct=1, task=task)


def test_select_is_prefix_balanced_disjoint_and_outcome_blind(monkeypatch):
    cases=[item(t,j,d) for t in panel.TASKS for j,d in enumerate([8,9,10,16]*3)]
    old=cases[0]
    h={c['source_id']:c['source_id'] for c in cases if c['task']=='hellaswag'}
    # Two distinct HellaSwag items may describe the same source video.
    videos=[c for c in cases if c['task']=='hellaswag']
    h[videos[1]['source_id']]=h[videos[0]['source_id']]
    a, meta=panel.select_cases(cases,[old,videos[0]],readers(),h,18)
    b, _=panel.select_cases(list(reversed(cases)),[old,videos[0]],readers(),h,6)
    assert [r['id'] for r in a[:6]]==[r['id'] for r in b]
    assert [r['d'] for r in a]==[8,9,10]*6
    assert {r['task'] for r in a}==set(panel.TASKS)
    assert {r['span_kind'] for r in a}=={'whole_span','window_in_context'}
    assert len({r['source_group'] for r in a})==len(a)==18
    assert not {c['source_case_id'] for c in a} & {old['id'], videos[0]['id'],videos[1]['id']}
    assert sum(meta['composition'].values())==len(a)
    for m in PAPER_MODELS:
        projected=panel.model_cases({'cases':a},m)
        assert [r['id'] for r in projected]==[r['id'] for r in a]
        assert all(len(r['positions'])==r['d'] and len(r['choice_ids'])==2 for r in projected)
        assert all(r['deletion_text_sha256']==p['geometry']['qwen2b']['deletion_text_sha256']
                   for r,p in zip(projected,a,strict=True))


def test_common_window_avoids_mismatched_word():
    c=item('arc_easy',2,14)
    mismatch='arc_easy2w0'
    rs=readers()
    rs['llama']=WordTokenizer(split=mismatch)
    offsets={k:r(c['text'])['offset_mapping'] for k,r in rs.items()}
    options=panel._proposals(c,offsets)
    windows=options[10,'window_in_context']
    assert windows
    for span in windows:
        assert mismatch not in c['text'][slice(*span)]
    ex=dict(c,d=10,mutable_span=list(windows[0]),original_span=c['mutable_span'])
    assert panel._certify(ex,rs)[1] is None


def test_reject_when_just_one_multitoken_edit_differs():
    c=item('arc_easy',0,8)
    c.update(d=8,original_span=c['mutable_span'])
    rs=readers()
    class ContextualDecoder(WordTokenizer):
        def batch_decode(self,batch,**kwargs):
            ss=super().batch_decode(batch,**kwargs)
            return [s+'!' if 'arc_easy0w0' not in s and 'arc_easy0w2' not in s else s for s in ss]
    rs['gemma-base']=ContextualDecoder()
    assert panel._certify(c,rs)==(None,'gemma-base_deletion_text_sha256')


def test_pooled_shortfall_instead_of_duplicate_fill():
    c=item('arc_easy',11,8)
    a, meta=panel.select_cases([c,c],[],readers(),{},12)
    assert len(a)==1 and sum(meta['composition'].values())==1
    with pytest.raises(ValueError):
        panel.select_cases([],[],readers(),{},0)


def test_freeze_is_resumable_and_rejects_protocol_changes(tmp_path,monkeypatch):
    import json
    from frontier_store import save
    cases=[item('arc_easy',x,8+x) for x in range(3)]
    folder=tmp_path/'design'
    monkeypatch.setattr(panel,'historical_cases',lambda w:([],{'fixture':1}))
    monkeypatch.setattr(panel,'fetch_datasets',lambda *_:None)
    monkeypatch.setattr('assets.fetch_file',lambda *_:None)
    monkeypatch.setattr('frontier_games._candidates',lambda *_:iter(cases))
    monkeypatch.setattr(panel,'tokenizers',lambda *_:readers())
    monkeypatch.setattr(panel,'_hellaswag_documents',lambda *_:{})
    doc=panel.freeze_replication_panel(tmp_path,folder,4)
    assert doc['shortfall']==1
    monkeypatch.setattr('frontier_games._candidates',lambda *_:pytest.fail('must reuse panel'))
    assert doc==panel.freeze_replication_panel(tmp_path,folder,4)
    with pytest.raises(ValueError,match='Existing replication panel'):
        panel.freeze_replication_panel(tmp_path,folder,3)
    saved=json.loads((folder/'panel.json').read_text())
    saved['cases'][0]['text']='modified prompt'
    save(folder/'panel.json',saved)
    with pytest.raises(ValueError,match='Existing replication panel'):
        panel.freeze_replication_panel(tmp_path,folder,4)
