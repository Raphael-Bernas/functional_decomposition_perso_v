import json

import pytest

from deletion_extended_plan import HARD_SECONDS, RunWindow, prior_seconds
from models import get_model


def test_governor_uses_cumulative_time_and_scientific_work_only():
    window = RunWindow(100 + HARD_SECONDS)
    times = {8: [45, 50, 55, 60], 9: [180, 190]}
    early = window.decision(8, times, now=100)
    assert early['start'] and early['elapsed_seconds'] == 0
    assert early['estimated_seconds'] == 52.5
    near = window.decision(9, times, now=100 + 7 * 3600 - 20)
    assert not near['start'] and near['reason'] == 'stopping_here_is_closer_to_target'
    assert near['observed_cases_at_d'] == 2
    # A resumed worker on a new monotonic origin still counts previously spent time.
    restarted = RunWindow(3000 + 1.1 * 3600).decision(9, times, now=3000)
    assert restarted['elapsed_seconds'] == pytest.approx(6.9 * 3600)
    assert restarted['start']
    at_target = window.decision(8, times, now=100 + 7 * 3600)
    assert not at_target['start'] and at_target['reason'] == 'target_reached'


def test_measure_new_dimensions_on_device_before_trusting_the_prior():
    window = RunWindow(HARD_SECONDS)
    prior = window.decision(8, {}, 15, now=0)
    assert prior['estimated_seconds'] == 30
    assert prior['source'] == 'previous_qwen_run'
    assert window.decision(8, {}, now=0)['source'] == 'unmeasured_startup_prior'
    seen = {8: [10, 10, 10], 9: [50, 50]}
    cold = window.decision(10, seen, prior8=40000, now=5 * 3600)
    assert cold['estimated_seconds'] == 250 and cold['start']
    assert cold['source'] == 'extrapolated_from_measured_dimension'
    slow = window.decision(10, {10: [3000]}, now=5.75 * 3600)
    assert slow['start']
    impractical = window.decision(10, {10: [8000]}, now=5.75 * 3600)
    assert not impractical['start']
    assert 'hard_time' in impractical['reason']
    with pytest.raises(ValueError):
        window.decision(8, {8: [float('nan')]}, now=0)


def test_short_run_prior_verifies_revision_and_completion(tmp_path):
    root = tmp_path / 'old'
    (root/'report').mkdir(parents=True)
    (root/'proxyshap').mkdir()
    spec = get_model('qwen2b')
    (root/'report/counts.json').write_text(json.dumps(dict(model=spec.hub_id,
        revision=spec.revision, planned_passages=48, scored_passages=48)))
    (root/'clock.json').write_text(json.dumps(dict(seconds=240, status='complete')))
    assert prior_seconds(root) is None
    (root/'proxyshap/progress.json').write_text(json.dumps(dict(stage='complete', fits=384)))
    assert prior_seconds(root) == 5
    (root/'clock.json').write_text(json.dumps(dict(seconds=240, status='failed')))
    assert prior_seconds(root) is None
