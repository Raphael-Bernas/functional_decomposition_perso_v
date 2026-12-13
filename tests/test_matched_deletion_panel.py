import json

import pytest
from tokenizers import Tokenizer, models as tokenizers, decoders
from transformers import PreTrainedTokenizerFast

import matched_deletion_panel as panel
from frontier_store import identity, save
from models import PAPER_MODELS, get_model


class Pieces:
    def __init__(self, chunks):
        self.chunks = chunks

    def __call__(self, text, **kwargs):
        assert ''.join(self.chunks) == text
        cuts = [0]
        for piece in self.chunks:
            cuts.append(cuts[-1] + len(piece))
        return {'input_ids': list(range(len(self.chunks))), 'offset_mapping': list(zip(cuts, cuts[1:]))}

    def batch_decode(self, batch, **kwargs):
        return [''.join(self.chunks[i] for i in row) for row in batch]


def example():
    return dict(id='sample', text='XYZabcdefghij?', mutable_span=[3,13], original_span=[3,13],
                d=8, native_span_tokens=8, L=10, positions=list(range(1,9)), choice_ids=[70,80],
                task='test', span_kind='whole_span', labels=['A','B'], correct=1)


def readers():
    same = ['ab','cd',*'efghij']
    return {name:Pieces((['XYZ'] if name=='qwen2b' else ['X','YZ'])+same+['?']) for name in PAPER_MODELS}


def test_geometry_matches_the_edits_not_just_number_of_tokens(monkeypatch):
    monkeypatch.setattr(panel, 'choice_token_ids', lambda *args: [70,80])
    case = example()
    r = readers()
    selected, excluded = panel.build_panel([case], r)
    assert len(selected) == 1 and not excluded
    geo = selected[0]['geometry']
    assert geo['gemma-base']['positions'] == list(range(2,10))
    assert geo['gemma-base']['deletion_text_sha256'] == geo['qwen2b']['deletion_text_sha256']
    r['gemma-base'] = Pieces(['X','YZ','a','bcd',*'efghij','?'])
    assert panel.build_panel([case], r) == ([], [dict(case='sample', d=8, span_kind='whole_span',
                                                      reasons={'gemma-base':'different_deleted_text'})])


def test_fast_tokenizer_batch_decodes_exact_grid():
    vocab = {piece:i for i,piece in enumerate('abcdefgh?')}
    core = Tokenizer(tokenizers.BPE(vocab=vocab, merges=[]))
    core.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=core)
    case = dict(example(), text='abcdefgh?', mutable_span=[0,8], original_span=[0,8], labels=['a','b'])
    geom, reason = panel.geometry(case,tok)
    assert reason is None and geom['positions'] == list(range(8))
    assert geom['deletion_text_sha256'] == identity([''.join(c for k,c in enumerate('abcdefgh') if m & (1<<k))+'?'
                                                    for m in range(256)])


def test_reference_is_frozen_only_after_qwen_and_shared_between_targets(tmp_path, monkeypatch):
    source = tmp_path/'runs/deletion-extended-v1/qwen2b'
    row = example()
    todo = dict(row, id='unstarted')
    cases = [row,todo]
    h = identity(cases)
    save(source/'queue.json', dict(cases=cases, sha256=h))
    save(source/'protocol.json', dict(model=get_model('qwen2b').manifest(), seeds=[0,1], queue_sha256=h))
    save(source/'progress.json', dict(stage='complete', completed=1))
    save(source/'clock.json', dict(status='running'))
    save(source/'cases/sample/done.json', dict(case='sample', d=8, seeds=[0,1]))
    dest = tmp_path/'runs/deletion-matched-v1'
    with pytest.raises(ValueError,match='completed pinned Qwen'):
        panel.frozen_matched_queue(tmp_path, dest/'llama', 'llama')
    save(source/'clock.json', dict(status='time_limit', active=False))
    save(source/'progress.json', dict(stage='fitting all methods', completed=0))
    sealed, _ = panel.completed_source(source)
    assert [c['id'] for c in sealed] == ['sample']
    save(source/'clock.json', dict(status='complete'))
    save(source/'progress.json', dict(stage='complete', completed=1))
    monkeypatch.setattr(panel, 'choice_token_ids', lambda *args: [70,80])
    monkeypatch.setattr(panel, 'tokenizers', lambda work: readers())
    first = panel.frozen_matched_queue(tmp_path,dest/'llama','llama')
    monkeypatch.setattr(panel, 'tokenizers', lambda work: pytest.fail('must reuse frozen common panel'))
    other = panel.frozen_matched_queue(tmp_path,dest/'gemma-base','gemma-base')
    assert first['panel_sha256'] == other['panel_sha256']
    assert [r['id'] for r in other['cases']] == ['sample']
    assert (dest/'design/panel.json').is_file()
    m = json.loads((dest/'design/panel.json').read_bytes())
    m['cases'][0]['text'] += '!'
    save(dest/'design/panel.json', m)
    with pytest.raises(ValueError,match='Frozen matched panel'):
        panel.frozen_matched_queue(tmp_path,dest/'gemma-base','gemma-base')
