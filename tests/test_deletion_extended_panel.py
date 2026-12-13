from deletion_extended_panel import DIMENSIONS, ranked_queue, subspan


def case(text, d, kind):
    return dict(id=text, passage_id=text, source_id=text, task='arc_easy', text=text,
                mutable_span=[0,len(text)], d=d, span_kind=kind, correct=0)


def test_native_and_context_window_use_exact_token_offsets():
    text = ' '.join('why' for _ in range(13))
    offsets = [(i,i+3) for i in range(0,len(text),4)]
    item = case(text,0,'')
    native = subspan(dict(item,mutable_span=[0,offsets[7][1]]),offsets)
    win = subspan(item, offsets)
    assert native['d'] == 8 and native['span_kind']=='whole_span'
    assert win['d'] in DIMENSIONS and win['span_kind']=='window_in_context'
    l,h=win['mutable_span']
    assert len(win['positions']) == win['d'] == len(text[l:h].split())
    assert win==subspan(item,offsets)


def test_schedule_excludes_prior_benchmarks_and_preserves_native_priority():
    rows = [case(f'text {d} {k} {j}', d,k) for k in ('whole_span','window_in_context') for d in DIMENSIONS for j in range(2)]
    excluded = dict(passages={rows[0]['passage_id']},spans=set(),multirc_docs=set())
    selected = ranked_queue(rows,excluded,9)
    assert selected==ranked_queue(reversed(rows),excluded,9)
    assert [c['d'] for c in selected]==list(DIMENSIONS)*3
    assert all(c['span_kind']=='whole_span' for c in selected[:3])
    assert len({c['passage_id'] for c in selected})==9 and rows[0] not in selected
