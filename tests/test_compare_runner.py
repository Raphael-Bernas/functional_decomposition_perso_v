"""CPU-only CLI smoke and resume test with a deterministic 140-token fake checkpoint."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def test_comparison_resumes_each_method_and_writes_final_report(tmp_path, monkeypatch, capsys):
    pytest.importorskip('shapiq')
    import torch

    import adapter
    import assets
    import compare
    import compare_game
    import compare_interpreto
    import dataset
    import model
    import run as persistence

    # This scheduler test runs offline. The Interpreto integration is tested against its wheel separately.
    monkeypatch.setattr(compare_interpreto, 'prepare_interpreto', lambda: None)
    monkeypatch.setattr(compare_interpreto, 'write_interpreto_report', lambda *args, **kwargs: None)

    class TinyTokenizer:
        @staticmethod
        def encode(text, **_):
            return list(map(ord, text))

        def __call__(self, text, **_):
            return SimpleNamespace(input_ids=self.encode(text), offset_mapping=[(i,i+1) for i in range(len(text))])

        @staticmethod
        def decode(token):
            return chr(32 + token % 90)

    class TinyLM:
        vocab = 140
        device = 'cpu'
        tokenizer = TinyTokenizer()

        def __init__(self, *_):
            self.rows = self.batches = 0

        def logits(self, points):
            self.rows += len(points)
            self.batches += 1
            q = torch.as_tensor(points.sum(axis=1), dtype=torch.float64)[:, None]
            cols = torch.arange(self.vocab, dtype=torch.float64)[None, :]
            return torch.cos(q * .37 - cols * .1) + torch.sin(q * .23 + cols * .07)

        def counters(self):
            return dict(model_rows=self.rows, model_forwards=self.batches, model_seconds=0.)

    class TinyAdapter:
        def __init__(self, *_):
            self.sampler = SimpleNamespace(restrict=lambda _prepared, banks, _partition: banks)

        def prepare(self, formatted, *_):
            start = formatted.mutable_span[0]
            return SimpleNamespace(active=tuple(range(start,start+3)), ids=np.array(TinyTokenizer.encode(formatted.text)))

        def bank(self, p, law, profile, seed):
            rng = np.random.default_rng(seed)
            banks = {}
            for role in ('anchors','holdout','calibration'):
                rows = np.tile(p.ids, (profile[role],1))
                rows[:, p.active] += rng.integers(0, 3, size=(len(rows), len(p.active)))
                banks[role] = rows
            banks['anchors'][0] = p.ids
            return banks, {'seed':seed}

        def groups(self, p, *_):
            return tuple((i,) for i in p.active), {}

    example = dataset.Example('arc_easy','test','cpu-fixture','Which object rolls?',('Ball','Cube'),0)
    fake_file = tmp_path/'data'/'wikitext_train.parquet'
    fake_file.parent.mkdir()
    fake_file.write_bytes(b'local-fixture')
    monkeypatch.setattr(assets, 'prepare_model', lambda *_:None)
    monkeypatch.setattr(assets, 'prepare_data', lambda *_:None)
    monkeypatch.setattr(assets, 'checkpoint_info', lambda *_: ('tiny', {'revision':'test'}))
    monkeypatch.setattr(dataset, 'load_examples', lambda *_:[example])
    monkeypatch.setattr(dataset, 'source_manifest', lambda *_:{'test':{'matches_pinned_source':True}})
    monkeypatch.setattr(adapter,'wordnet_path',lambda:fake_file)
    monkeypatch.setattr(adapter,'ExperimentInterventions',TinyAdapter)
    monkeypatch.setattr(model,'NextTokenModel',TinyLM)
    real_version = compare.metadata.version
    monkeypatch.setattr(compare.metadata,'version',lambda package:'test' if package in ('en-core-web-sm', 'spacy') else real_version(package))

    out = tmp_path/'results'
    args = ['compare.py','qwen','--device','cpu','--dtype','float32','--profile','smoke',
            '--work-dir',str(tmp_path),'--run-dir',str(out)]
    monkeypatch.setattr(sys,'argv',args)
    write = persistence.save_json

    def interrupt_after_checkpoint(path, obj):
        write(path,obj)
        if 'partial' in path.parts:
            raise RuntimeError('simulated interruption after durable checkpoint')

    monkeypatch.setattr(persistence,'save_json',interrupt_after_checkpoint)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        compare.main()
    assert json.loads((out/'progress.json').read_text())['status'] == 'failed'
    partials = list(out.glob('cases/*/partial/*/*.json'))
    assert len(partials) == 1
    saved = json.loads(partials[0].read_text())
    monkeypatch.setattr(persistence,'save_json',write)
    original_fit = compare_game.fit_method
    def guard_duplicate(method,order,*args,**kwargs):
        assert (method,order) != (saved['method'],saved['order'])
        return original_fit(method,order,*args,**kwargs)
    monkeypatch.setattr(compare_game,'fit_method',guard_duplicate)
    compare.main()
    assert not list(out.glob('cases/*/partial/*'))
    jobs = list(out.glob('cases/*/jobs/*.json'))
    assert len(jobs)==1
    content = json.loads(jobs[0].read_text())
    assert len(content['rows']) == len(compare_game.METHODS)*3
    assert len({(row['method'],row['order']) for row in content['rows']})==len(content['rows'])
    persisted = next(row for row in content['rows'] if (row['method'],row['order'])==(saved['method'],saved['order']))
    assert all(persisted[k]==v for k,v in saved.items())
    assert (out/'report'/'report.pdf').read_bytes().startswith(b'%PDF')
    # Resume in the crash window after final job commit and before scratch cleanup.
    partials[0].parent.mkdir(parents=True)
    write(partials[0], saved)
    def already_finished_model(*_):
        pytest.fail('A completed run loaded an LM again')
    monkeypatch.setattr(model, 'NextTokenModel', already_finished_model)
    compare.main()
    assert not partials[0].parent.exists()
    capsys.readouterr()
    monkeypatch.setattr(sys,'argv',args+['--status'])
    compare.main()
    status = json.loads(capsys.readouterr().out)
    assert (status['status'],status['jobs_completed'],status['jobs_total']) == ('complete',1,1)
