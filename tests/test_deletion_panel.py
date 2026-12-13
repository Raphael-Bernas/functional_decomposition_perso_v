import pytest

from deletion_panel import case_keys, eligible_cases, select


class Tokenizer:
    def __init__(self, lengths):
        self.lengths = lengths

    def __call__(self, texts, **kwargs):
        return {'offset_mapping': [[(i, i+1) for i in range(self.lengths[text])] for text in texts]}


def case(label, *, document='X', task='arc_easy'):
    return {'id': label, 'correct': 0, 'task': task, 'source_id': document + ':1',
            'text': label, 'mutable_span': [0,len(label)], 'passage_id': label}


def test_cross_tokenizer_filter_and_exclusions():
    data = [case('old000000'), case('new000001'), case('new000002'), case('new000003')]
    lengths = {c['text']: 8 for c in data}
    models = {'a':Tokenizer(lengths), 'b':Tokenizer(lengths | {'new000003':9}), 'c':Tokenizer(lengths)}
    eligible = list(eligible_cases(data, models))
    excluded = {'passages':set(), 'spans':{case_keys(data[0])['spans']}, 'multirc_docs':set()}
    result = select(eligible, 2, excluded)
    assert {r['id'] for r in result} == {'new000001','new000002'}
    assert all(len(r['geometry']) == 3 and r['d'] == 8 for r in result)


def test_one_passage_per_multirc_document_and_order_invariance():
    data = [case('00000001', task='multirc'), case('00000002', task='multirc'), case('00000003')]
    excluded = {'passages':set(), 'spans':set(), 'multirc_docs':set()}
    assert select(data, 2, excluded) == select(data[::-1], 2, excluded)
    with pytest.raises(ValueError, match='Only 2'):
        select(data, 3, excluded)
    assert len(select(data, 3, excluded, minimum=2)) == 2
