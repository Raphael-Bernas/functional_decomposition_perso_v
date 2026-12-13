"""Fair accounting when two different deletion masks produce identical token sequences."""
import csv
from importlib.metadata import version

import numpy as np
import pytest

from deletion_core.fit import fit_case
from deletion_core.estimators import affordable
from frontier_store import arrays, save


def test_non_nested_draws_can_make_a_larger_design_affordable():
    keys = np.arange(32)
    validation = np.arange(12, 21)
    # 11 through 19 design rows all overspend because they share too few
    # validation queries. The size-20 design includes every validation row.
    def draw(n):
        if n == 20:
            return np.r_[np.arange(10), validation, 31], None
        return np.arange(n), None

    def price(n):
        return len(np.unique(keys[np.r_[validation, 31, draw(n)[0]]]))

    assert price(10) == price(20) == 20
    assert all(price(n) > 20 for n in range(11, 20))
    assert affordable(20, keys, validation, draw) == 20


def test_overlapping_physical_edits_are_charged_once_and_unseen_is_common(tmp_path):
    pytest.importorskip('shapiq')
    if version('shapiq') != '1.4.1':
        pytest.skip('Comparators use shapiq==1.4.1')
    rng = np.random.default_rng(42)
    folder = tmp_path / 'cases' / 'repeated-tokens' / 'deletion'
    intact = [5, 5, 5, 5, 5, 5, 5, 5, 99]
    masks = np.arange(256)
    n_kept = np.array([int(m).bit_count() for m in masks])
    anchors = [intact, [-1]*8+[99], *[
        [token if bit >> j & 1 else -1 for j,token in enumerate(intact[:8])] + [99]
        for bit in (3, 73, 89, 217, 14, 111)]]
    save(folder/'intervention.json', dict(anchors=anchors, positions=list(range(8)), baseline=anchors[1]))
    lookup = rng.dirichlet(np.ones(129), size=9)
    val = rng.choice(masks, size=128)
    arrays(folder/'truth.npz',dict(complete=True, m_local=masks, y_local=lookup[n_kept],
                                   physical_ids=n_kept, m_validation=val, y_validation=lookup[n_kept[val]]))
    fit_case(folder)
    with (folder/'fits.csv').open() as stream:
        fits = list(csv.DictReader(stream))
    assert len(fits) == 48
    with np.load(folder/'charged_inputs.npz') as charged:
        for fit in fits:
            paid = charged[f"{fit['method']}_{fit['budget']}"]
            assert len(np.unique(paid)) == len(paid) == int(fit['queries']) <= 9
            assert 8 in paid and int(fit['common_unseen_n']) == 0
            assert float(fit['common_unseen_mass']) == 0 and not fit['common_unseen_r2']
            if fit['method'] in ('kernel','faithful','sobol','svarm'):
                assert len(paid) == 9
                assert float(fit['audit_r2']) == pytest.approx(1., abs=1e-6)
