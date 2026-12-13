import json

import pytest

import extended_deletion as driver
from deletion_extended_plan import RunWindow, HARD_SECONDS, prior_seconds
from models import get_model


@pytest.mark.parametrize('arguments,expected', [([], 'qwen2b'), (['--model', 'llama'], 'llama')])
def test_supervisor_forwards_model_and_uses_its_own_run(tmp_path, monkeypatch, arguments, expected):
    calls = []

    def bounded(command, clock, duration, lock):
        calls.append((command, clock, duration))
        assert not lock.closed
        return 0

    monkeypatch.setattr(driver, 'bounded', bounded)
    assert driver.main(['--work-dir', str(tmp_path), *arguments]) == 0
    command, clock, duration = calls.pop()
    assert command[command.index('--model') + 1] == expected
    assert command[command.index('--work-dir') + 1] == str(tmp_path)
    assert clock == tmp_path/'runs/deletion-extended-v1'/expected/'clock.json'
    assert duration == HARD_SECONDS
    assert driver.run_folder(tmp_path) != driver.run_folder(tmp_path, 'llama')


def test_llama_prior_is_model_specific(tmp_path):
    (tmp_path/'report').mkdir()
    (tmp_path/'proxyshap').mkdir()
    spec = get_model('llama')
    (tmp_path/'report/counts.json').write_text(json.dumps(dict(model=spec.hub_id, revision=spec.revision,
                                                               planned_passages=48, scored_passages=48)))
    (tmp_path/'clock.json').write_text(json.dumps(dict(seconds=240, status='complete')))
    (tmp_path/'proxyshap/progress.json').write_text(json.dumps(dict(stage='complete', fits=384)))
    assert prior_seconds(tmp_path, 'llama') == 5
    assert prior_seconds(tmp_path, 'qwen2b') is None
    assert RunWindow(HARD_SECONDS, 'llama').decision(8, {}, 5, now=0)['source'] == 'previous_llama_run'
