from types import SimpleNamespace

import numpy as np
import pytest
import torch

from compare_game import DonorGame
from fair_oracle import (FairDonorGame, FairRowOracle, choose_batch_protocol,
                         fixed_prompt_oracle)
from model import PromptOracle
from scaling_eval import FitLimit, RowOracle


@pytest.mark.parametrize('shape,grouping', [
    ((8, 3, 74), 'fixed'),
    ((4, 4, 132), 'wide'),
    ((3, 2, 70), 'overlap'),
    ((2, 3, 9), 'constant'),
])
def test_donor_packing_keeps_physical_batches_and_exact_means(shape, grouping):
    a, n, length = shape
    rng = np.random.default_rng(746)
    all_rows = rng.integers(-30000, 30000, (a+n, length))
    if grouping == 'constant':
        all_rows[:] = all_rows[0]
    if grouping == 'fixed':
        all_rows[:, 8:] = all_rows[0, 8:]
    groups = [(p,) for p in range(length)] if grouping == 'wide' else [(0, 1), (2,), (6, 8)]
    if grouping == 'overlap':
        groups.append((0, 2))
    bits = rng.integers(2, size=(19, len(groups))).astype(bool)
    packed, outputs = [], []
    for game_type in (DonorGame, FairDonorGame):
        batches = []
        def score(rows):
            batches.append(rows.copy())
            return rows[:, [0, 2, 7]].astype(np.float32) / 17
        game = game_type(all_rows[:a], all_rows[a:], groups, score)
        outputs.append(game(bits))
        packed.append(batches)
        assert len(game.queried) == len(set(np.packbits(bits, axis=1).view(
            np.dtype((np.void, (len(groups) + 7) // 8))).ravel().tolist()))
    for old, new in zip(*packed, strict=True):
        np.testing.assert_array_equal(old, new)
    np.testing.assert_array_equal(*outputs)


def test_single_cache_projection_replay_and_other_targets():
    logits = torch.randn(9, 300, generator=torch.Generator().manual_seed(15))
    calls = []
    def lookup(rows):
        calls.append(tuple(rows[:, 0]))
        return logits[rows[:, 0]]
    def counters():
        return dict(model_rows=sum(map(len,calls)), model_forwards=len(calls),
                    model_seconds=0., model_tokens=sum(map(len,calls)))
    model = SimpleNamespace(device='cpu', vocab=300, logits=lookup, counters=counters,
                            tokenizer=SimpleNamespace(decode=str))
    rows = np.array([3, 2, 2, 0, 5, 6, 7, 3, 1])[:, None]
    prompt = PromptOracle(model, rows[0], [1, 299], 0,
                          targets={'top128_other', 'choice_raw_probability', 'entropy'})
    old = RowOracle(prompt, 3, 100)
    exp = old(rows)
    steps = calls[1:].copy()
    before_new = len(calls)
    new = FairRowOracle(prompt, 3)
    got = new(rows)
    np.testing.assert_array_equal(exp, got)
    assert calls[before_new:] == steps
    assert new.cost(1)['model_rows'] == 7
    assert new.cost(1)['model_batches'] == 3
    assert not prompt.cache
    new(rows[::-1])
    assert calls[before_new:] == steps
    replay = FairRowOracle(prompt, 3, replay=new.table)
    np.testing.assert_array_equal(replay(rows), exp)
    assert replay.cost(1)['model_rows'] == 0
    for name in ('choice_raw_probability', 'entropy'):
        expected = RowOracle(prompt, 3, 50, target=name)(rows)
        np.testing.assert_array_equal(FairRowOracle(prompt, 3, target=name)(rows), expected)
    with pytest.raises(FitLimit):
        FairRowOracle(prompt, 3, limit=1)(rows)


@pytest.mark.parametrize('bad_at,size', [(10,4),(4,2),(2,1)])
def test_fixed_shape_probe_and_physical_charging(bad_at,size):
    source = torch.randn(10, 290, generator=torch.Generator().manual_seed(7))
    calls = []
    def lookup(rows):
        calls.append(len(rows))
        value = source[rows[:, 0]].clone()
        if len(rows) >= bad_at:
            value[:, 0] += torch.arange(len(rows))
        return value
    def counters():
        return dict(model_rows=sum(calls), model_forwards=len(calls),
                    model_tokens=sum(calls)*3, model_seconds=0.)
    model = SimpleNamespace(device='cpu', vocab=290, logits=lookup, counters=counters,
                            tokenizer=SimpleNamespace(decode=str))
    rows = np.array([[i,1,2] for i in range(5)])
    prompt = PromptOracle(model, rows[0], [1,3], 0,
                          targets={'top128_other','choice_raw_probability'})
    decision = choose_batch_protocol(prompt, rows, 4)
    batch = decision['batch_size']
    assert batch == size
    assert [entry['batch_size'] for entry in decision['checks']] == [n for n in (4,2,1) if n>=size]
    assert decision['checks'][-1]['passed']
    stable = fixed_prompt_oracle(prompt,batch)
    reference = stable.evaluate('top128_other',rows)
    calls_before_choices = len(calls)
    assert stable.evaluate('choice_raw_probability',rows).shape == (5,2)
    assert len(calls) == calls_before_choices
    for form in (prompt, stable):
        meter = FairRowOracle(form,batch,fixed_batch=True)
        np.testing.assert_array_equal(meter(rows), reference)
        counts = meter.cost(3)
        assert counts['unique_inputs']==5
        assert counts['model_rows']==int(np.ceil(5/size))*size
        assert counts['padding_rows']==counts['model_rows']-5
        assert counts['model_tokens']==3*counts['model_rows']


def test_rejects_nonrepeatable_singletons():
    counter = 0
    def unstable(rows):
        nonlocal counter
        counter += 1
        return torch.full((len(rows),180), float(counter))
    fake = SimpleNamespace(model=SimpleNamespace(logits=unstable),top=torch.arange(128))
    def views(logits, full):
        from fair_oracle import _top128
        return {'top128_other':_top128(logits, fake.top)}, None
    fake._views = views
    with pytest.raises(RuntimeError, match='not reproducible'):
        choose_batch_protocol(fake,np.array([[1],[2]]),4)
