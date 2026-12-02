import json
import os
from pathlib import Path

import pytest

from assets import checkpoint_info, digest
from models import get_model
import study


@pytest.mark.parametrize('name', ['gemma', 'meta-llama/Llama-3.2-1B-Instruct'])
def test_single_model_uses_the_full_plan_and_its_own_result_directory(tmp_path, monkeypatch, name):
    import assets
    import spacy.util

    spec = get_model(name)
    calls = []
    monkeypatch.setattr(spacy.util, 'is_package', lambda name: True)
    monkeypatch.setattr(assets, 'prepare_model', lambda path, spec: calls.append((path, spec)))
    monkeypatch.setattr(assets, 'prepare_data', lambda *_: None)
    monkeypatch.setattr(study, 'launch', lambda argv: calls.append(dict(zip(argv[::2], argv[1::2]))) or 0)
    monkeypatch.delenv('NLTK_DATA', raising=False)
    monkeypatch.setattr(study.Path, 'home', lambda: tmp_path / 'home')

    assert study.main([name, '--work-dir', str(tmp_path), '--device', 'cpu', '--batch-size', '8']) == 0
    assert len(calls) == 2
    assert calls[0] == (tmp_path / 'models' / spec.slug, spec)
    assert calls[1]['--model'] == spec.slug
    assert calls[1]['--batch-size'] == '8'
    assert Path(calls[1]['--config']).name == 'study.json'
    assert Path(calls[1]['--results-dir']) == tmp_path / 'runs' / f'{spec.slug}-study'
    assert Path(os.environ['NLTK_DATA']) == tmp_path / 'home/.cache/token-decomposition-study/lexicons'


def test_snapshot_provenance_detects_other_model_and_changed_tokenizer(tmp_path):
    spec = get_model('gemma')
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', *spec.weights):
        (tmp_path / name).write_text('{}')
    info = spec.manifest() | {'files': {name: digest(tmp_path / name)
                                      for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json')}}
    (tmp_path / 'revision.json').write_text(json.dumps(info))
    assert checkpoint_info(tmp_path, verify_weights=False) == (spec, info)
    with pytest.raises(ValueError, match='does not match'):
        checkpoint_info(tmp_path, 'llama', verify_weights=False)
    with pytest.raises(ValueError, match='Checksum failed'):
        checkpoint_info(tmp_path)
    (tmp_path / 'tokenizer.json').write_text('[]')
    with pytest.raises(ValueError, match='tokenizer files changed'):
        checkpoint_info(tmp_path, verify_weights=False)
