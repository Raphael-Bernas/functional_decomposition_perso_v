from frontier_store import identity, save
from deletion_extended_panel import frozen_llama_queue


class LetterTokenizer:
    def __call__(self, texts, **kwargs):
        return {'offset_mapping': [[(i, i+1) for i in range(len(t))] for t in texts]}


def test_llama_uses_matched_spans_and_own_token_positions(tmp_path, monkeypatch):
    monkeypatch.setattr('deletion_extended_panel.choice_token_ids', lambda *args: (5, 6))
    def row(d, size, i):
        return dict(id=str(i), text='Q'+'x'*size+'A', d=d, positions=list(range(d)),
                    mutable_span=[1, 1+size], original_span=[1, 1+size], native_span_tokens=size,
                    L=100, task='arc_easy', span_kind='whole_span', labels=['A','B'], correct=1)
    rows = [row(8, 8, 0), row(9, 9, 1), row(10, 10, 2), row(8, 7, 3)]
    folder = tmp_path/'runs/deletion-extended-v1'
    source = {'cases':rows,'sha256':identity(rows)}
    save(folder/'qwen2b/queue.json',source)
    llama = frozen_llama_queue(tmp_path, folder/'llama', LetterTokenizer())
    assert llama['reference_sha256']==source['sha256']
    assert [r['id'] for r in llama['cases']]==['0','1','2']
    assert llama['skipped']=={'different_token_count':1}
    for ref, case in zip(rows, llama['cases']):
        assert ref['mutable_span']==case['mutable_span'] and ref['d']==case['d']
        assert case['positions']==list(range(1,case['d']+1))
        assert case['L']==len(case['text'])
    assert frozen_llama_queue(tmp_path, folder/'llama', None)==llama
