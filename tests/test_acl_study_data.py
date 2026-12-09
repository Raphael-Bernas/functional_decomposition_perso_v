import json
from itertools import product
import math

import numpy as np
import pytest
from acl_study_data import (
    ASSET,
    GRAMMAR,
    PLANTED,
    LEXICONS,
    build_manifest,
    materialize,
    published_effects,
)


def test_frozen_panel_sizes_splits_and_rows():
    cases = build_manifest()
    assert len(cases) == len({c["case_id"] for c in cases}) == 512
    assert len({word for row in LEXICONS for word in row}) == 3 * len(LEXICONS)
    assert len([c for c in cases if c["panel"] == "grammar" and c["split"] == "test"]) == 140
    assert len([c for c in cases if c["panel"] == "planted" and c["split"] == "test"]) == 196
    assert len([c for c in cases if c["panel"] == "published" and c["split"] == "test"]) == 42
    assert len([c for c in cases if c["split"] == "replication"]) == 86
    clusters = {}
    for c in cases:
        clusters.setdefault(c["split"], set()).add(c["cluster"])
        data = materialize(c)
        n = math.prod(c["shape"])
        assert len(data["prompts"]) == len(set(data["prompts"])) == n
        assert len(c["slots"]) == len(c["shape"])
        if c["panel"] == "published":
            assert data["gold"] is None and not c["answer_words"]
            assert len(data["targets"]) == n and len(set(data["targets"])) == 1
            assert all(t.startswith(" ") for t in data["targets"])
        else:
            assert len(data["gold"]) == n and set(data["gold"]) == {0, 1}
            assert data["targets"] is None and len(c["answer_words"]) == 2
    for a, b in [("calibration", "test"), ("test", "replication")]:
        assert clusters[a].isdisjoint(clusters[b])


def ideal_maximal_terms(y):
    """Independent exact product-law functional ANOVA of a finite truth table."""
    nonzero = set()
    for bits in product(range(2), repeat=y.ndim):
        if not any(bits):
            continue
        residual = y.astype(float)
        for axis, active in enumerate(bits):
            marginal = residual.mean(axis=axis, keepdims=True)
            residual = residual - marginal if active else marginal
        if np.max(np.abs(residual)) > 1e-10:
            nonzero.add(frozenset(i for i, on in enumerate(bits) if on))
    return {s for s in nonzero if not any(s < t for t in nonzero)}


@pytest.mark.parametrize("family", GRAMMAR + PLANTED)
def test_stated_interaction_order_matches_the_whole_ideal_function(family):
    for c in (c for c in build_manifest() if c["family"] == family and c["block"] in (0, 4, 17)):
        y = np.array(materialize(c)["gold"]).reshape(c["shape"])
        maxima = ideal_maximal_terms(y)
        assert maxima == {frozenset(s) for s in c["gold_groups"]}
        assert max(map(len, maxima)) == c["target_order"]
        if family.startswith("parity"):
            assert y.mean() == 0.5
        if family.startswith("conjunction"):
            assert y.mean() == 2.0 ** (-c["target_order"])


def test_source_tests_have_correct_sign_and_native_condition():
    cube = np.full((2,) * 4, 100.0)
    cube[:, :, :, 0] = np.array([[7.0, 2.0], [3.0, 1.0]])[:, :, None]
    garden = published_effects({"family": "npz_ambig"}, cube)
    assert garden["extended"] == {"pass": True, "margin": 3.0}
    cube[:, :, :, 0] = np.array([[5.0, 4.0], [1.0, 2.0]])[:, :, None]
    npi = published_effects({"family": "npi"}, cube)
    assert npi["object_relative"] == {"pass": True, "margin": 3.0}
    cube[0, :, 0, 0], cube[1, :, 0, 0] = [3.0, 8.0], [2.0, 9.0]
    assert published_effects({"family": "fgd_filled"}, cube)["depth3"] == {
        "pass": True,
        "margin": 1.0,
    }
    assert published_effects({"family": "fgd_gap"}, cube)["depth4"] == {"pass": True, "margin": 1.0}
    cube[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        published_effects({"family": "npi"}, cube)


def test_published_fixture_contains_only_known_text_material():
    asset = json.loads(ASSET.read_text())
    assert asset["revision"] == "2f42038477a9f03ab66f308a963ed49864cd8111"
    assert len(asset["upstream_sha256"]) == 8
    expected = [
        "I know what our mother said her friend remarked that the park attendant reported your friend threw",
        "into the trash can",
    ]
    assert asset["cases"]["fgd_gap"]["1"][0] == expected
    assert asset["cases"]["fgd_filled"]["1"][0] == [expected[0], "the plastic"]
