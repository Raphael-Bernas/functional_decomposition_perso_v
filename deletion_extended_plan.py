"""Outcome-blind timing policy for the 6–8 hour deletion extension."""
import json
import math
import statistics
import time
from pathlib import Path

from models import get_model

MIN_SECONDS = 6 * 3600
TARGET_SECONDS = 7 * 3600
HARD_SECONDS = 8 * 3600
REPORT_RESERVE_SECONDS = 10 * 60
DIMENSIONS = (8, 9, 10)


def prior_seconds(short_root, model_key='qwen2b'):
    """Return one-seed wall seconds per passage from a completed, identified short run of the same model.

    The figure includes setup, inference, fitting and the ProxySHAP supplement. It
    initializes the first forecast only. A partial or absent old run is never a
    source of a misleading zero-cost measurement.
    """
    root = Path(short_root)
    spec = get_model(model_key)
    try:
        counts = json.loads((root / 'report/counts.json').read_text())
        clock = json.loads((root / 'clock.json').read_text())
        proxy = json.loads((root / 'proxyshap/progress.json').read_text())
        elapsed = float(clock['seconds'])
        passages = int(counts['planned_passages'])
        eligible = int(counts['scored_passages'])
        if (counts['model'] == spec.hub_id and counts['revision'] == spec.revision
                and clock['status'] == 'complete' and proxy['stage'] == 'complete'
                and passages > 0 and eligible == passages and int(proxy['fits']) == 8 * eligible
                and 0 < elapsed and math.isfinite(elapsed)):
            return elapsed / passages
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def _forecast(d, observations, prior8, model_key):
    if d not in DIMENSIONS:
        raise ValueError(f'No frozen timing policy for dimension {d}')
    times = {key: values for key, values in observations.items() if values}
    for key, values in times.items():
        if key not in DIMENSIONS or any(not math.isfinite(t) or t <= 0 for t in values):
            raise ValueError('Each completed passage timing must be finite and positive.')
    if d in times:
        values = sorted(times[d])
        expected = statistics.mean(values)
        p90 = values[math.ceil(.90 * len(values)) - 1]
        # Cover slow passages and the uncertainty of a very small on-device sample.
        upper = max(expected, p90) * (1.50 if len(values) < 4 else 1.25)
        return expected, upper, 'measured_same_dimension'
    if times:
        # First visit to this dimension. Estimate its cost from the closest
        # measured dimension. Both collection and CPU fitting are included.
        nearest = min(times, key=lambda measured: (abs(measured - d), measured))
        observed_factors = [statistics.mean(times[k+1]) / statistics.mean(times[k])
                            for k in DIMENSIONS[:-1] if k in times and k+1 in times]
        growth = max(2.0, statistics.median(observed_factors)) if observed_factors else 4.0
        expected = statistics.mean(times[nearest]) * growth**(d-nearest)
        return expected, expected * 2, 'extrapolated_from_measured_dimension'
    if prior8 is not None and (not math.isfinite(prior8) or prior8 <= 0):
        raise ValueError('Short-run prior must be positive finite seconds per passage.')
    # The short run fits one estimator seed; the extension fits two and collects
    # a single truth grid. Doubling the entire cost is an initial allowance.
    expected = (max(1., 2 * prior8) if prior8 is not None else 120.) * 4**(d-8)
    prior_name = 'qwen' if model_key == 'qwen2b' else model_key
    source = f'previous_{prior_name}_run' if prior8 is not None else 'unmeasured_startup_prior'
    return expected, expected * 2, source


class RunWindow:
    """Use the watchdog's cumulative deadline, including work before a restart.

    The outer process must use paper_run.bounded with HARD_SECONDS. Pass the
    deadline returned by paper_run.child_watchdog. Call decision before the next
    passage in a frozen sequence. A unit spans collection and all requested fits.
    """

    def __init__(self, hard_end, model_key='qwen2b'):
        self.hard_end = hard_end
        self.model_key = model_key

    def decision(self, d, durations_by_d, prior8=None, *, now=None):
        expected, guarded, source = _forecast(d, durations_by_d, prior8, self.model_key)
        remaining = max(0., self.hard_end - (time.monotonic() if now is None else now))
        elapsed = max(0., HARD_SECONDS - remaining)
        target_remaining = max(0., TARGET_SECONDS - elapsed)
        if elapsed >= TARGET_SECONDS:
            reason = 'target_reached'
        elif guarded + REPORT_RESERVE_SECONDS > remaining:
            reason = 'insufficient_hard_time_for_next_passage_and_report'
        elif elapsed >= MIN_SECONDS and expected / 2 >= target_remaining:
            reason = 'stopping_here_is_closer_to_target'
        else:
            reason = 'continue'
        return dict(start=reason == 'continue', reason=reason, dimension=d,
                    estimated_seconds=expected, guarded_seconds=guarded,
                    observed_cases_at_d=len(durations_by_d.get(d, ())), source=source,
                    elapsed_seconds=elapsed, target_remaining_seconds=target_remaining,
                    hard_remaining_seconds=remaining, report_reserve_seconds=REPORT_RESERVE_SECONDS)
