"""Frozen finite edit games for the Qwen linguistic and high-order audit.

Every row is a complete text. Coordinates are in itertools.product (C) order.
Gold interactions describe the stimulus rule. They are never model measurements.
"""

from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import random

# Three disjoint occupational stems per block. The grammar and ballot games in
# a block are related and must stay together when splitting/resampling.
LEXICONS = tuple(
    tuple(row.split())
    for row in """
carpenter dentist sculptor
journalist geologist tailor
florist mechanic architect
librarian plumber curator
chemist cobbler pianist
electrician historian conductor
biologist potter accountant
geographer welder director
surgeon cartographer bookbinder
beekeeper analyst choreographer
researcher custodian philosopher
arborist engraver optician
illustrator composer pharmacist
therapist jeweler blacksmith
woodworker programmer ecologist
translator astronomer navigator
appraiser auditor magician
weaver butler cleric
veterinarian courier technician
physicist typist diver
engineer herbalist violinist
archivist installer detective
broadcaster conservationist naturalist
interpreter mediator guitarist
forester stonemason playwright
stylist pathologist restaurateur
mathematician clockmaker auctioneer
counselor glassblower hygienist
barrister biographer lyricist
nutritionist locksmith drummer
filmmaker horticulturist copywriter
archaeologist comedian animator
""".strip().splitlines()
)
CALIBRATION_BLOCKS = 4
GRAMMAR = ("attraction", "coordination", "embedded", "reflexive", "nested")
# Each order scenario is an independently identifiable family. For the balanced
# Boolean parity rule the *only* nonconstant Walsh term has the declared order.
PLANTED = ("single", "conjunction3", "conjunction5", "parity3", "parity5", "parity6", "routing3")
PUB_AXES = {
    "npz_ambig": ("verb frame", "comma", "modifier", "connective"),
    "npz_obj": ("overt object", "comma", "modifier", "connective"),
    "npi": ("matrix negation", "embedded negation", "relative clause type", "relative pronoun"),
    "fgd_gap": ("complementizer", "embedding depth", "matrix frame", "discourse opener"),
    "fgd_filled": ("complementizer", "embedding depth", "matrix frame", "discourse opener"),
}
ASSET = Path(__file__).with_name("assets") / "acl_study" / "syntaxgym.json"


def _grammar_info(family):
    slots = ["head noun", "link", "second noun", "time", "place", "adjective"]
    if family == "nested":
        slots = ["head noun", "first link", "middle noun", "second link", "inner noun", "time"]
    # Inclusion-maximal nonconstant groups of the ideal response on the whole grid.
    groups = {
        "attraction": [[0]],
        "coordination": [[0, 1]],
        "embedded": [[0, 1], [1, 2]],
        "reflexive": [[0, 1], [1, 2]],
        "nested": [[0, 1, 3], [1, 2, 3], [3, 4]],
    }
    return slots, groups[family]


def _ballot_roles(block):
    return [f"{rank} {name}" for name in LEXICONS[block] for rank in ("lead", "deputy")]


def _active(family, block):
    order = list(range(6))
    # Each source & test lexical block uses a different, reproducible layout.
    # Hidden to the decomposition solver. The natural-language instruction must
    # of course identify whose ballots count so the requested task is solvable.
    random.Random(386041 + block * 1457 + PLANTED.index(family) * 3391).shuffle(order)
    if family == "routing3":
        first, second, left, right, otherwise = order[:5]
        return order[:5], [
            sorted((first, second, left)),
            sorted((first, second, right)),
            sorted((first, otherwise)),
        ]
    size = 1 if family == "single" else int(family[-1])
    return order[:size], [sorted(order[:size])]


@lru_cache(maxsize=1)
def _published():
    return json.loads(ASSET.read_text())["cases"]


def build_manifest():
    cases = []
    for block in range(len(LEXICONS)):
        split = "calibration" if block < CALIBRATION_BLOCKS else "test"
        cluster = f"lex-{block:02d}"
        for family in GRAMMAR + PLANTED:
            if family in GRAMMAR:
                slots, groups = _grammar_info(family)
                panel, shape = "grammar", [3] * 6
                words = [" himself", " herself"] if family == "reflexive" else [" is", " are"]
            else:
                slots = _ballot_roles(block)
                _, groups = _active(family, block)
                panel, shape, words = "planted", [2] * 6, [" No", " Yes"]
            cases.append(
                dict(
                    case_id=f"{panel}-{family}-{block:02d}",
                    panel=panel,
                    family=family,
                    block=block,
                    cluster=cluster,
                    split=split,
                    slots=slots,
                    shape=shape,
                    answer_words=words,
                    gold_groups=groups,
                    target_order=max(map(len, groups)),
                )
            )
    for family, items in _published().items():
        for number in items:
            block = int(number)
            if family.startswith("npz"):
                cluster = f"garden-{block:02d}"
            elif family == "npi":
                cluster = f"npi-{(block - 1) % 19 + 1:02d}"  # paired lexical templates
            else:
                cluster = f"fgd-{block:02d}"
            prospective = family.startswith("fgd_")
            cases.append(
                dict(
                    case_id=f"syntaxgym-{family}-{block:02d}",
                    panel="published",
                    family=family,
                    block=block,
                    cluster=cluster,
                    split="test" if prospective else "replication",
                    slots=list(PUB_AXES[family]),
                    shape=[2] * 4,
                    answer_words=[],
                    gold_groups=[],
                    target_order=None,
                )
            )
    return cases


def _noun(stem, rotation):
    plural = stem + ("es" if stem.endswith(("s", "ch", "sh", "x", "z")) else "s")
    majority = rotation % 2
    forms = [(stem, 0), (plural, 1), ("retired " + (plural if majority else stem), majority)]
    return [forms[(i + rotation) % 3] for i in range(3)]


def _relative(stem, rotation):
    majority = rotation % 2
    forms = [
        (stem + "'s father", 0),
        (stem + "'s mother", 1),
        (stem + ("'s aunt" if majority else "'s uncle"), majority),
    ]
    return [forms[(i + rotation) % 3] for i in range(3)]


def _grammar(case):
    block, family = case["block"], case["family"]
    h, m, inner = LEXICONS[block]
    form = _relative if family == "reflexive" else _noun
    heads, middles, inners = form(h, block), form(m, block + 1), _noun(inner, block)
    times = ("This afternoon", "Last Friday", "Earlier today")
    places = ("reception", "the assembly", "the ceremony")
    adjectives = ("quiet", "tall", "friendly")
    links = {
        "attraction": ("behind", "across from", "ahead of"),
        "coordination": ("next to", "and", "alongside"),
        "embedded": ("beside", "who said", "who heard that"),
        "reflexive": ("standing near", "who greeted", "said that"),
        "nested": ("near", "beside", "who said"),
    }
    prompts, gold = [], []
    for a, b, c, d, e, f in product(range(3), repeat=6):
        head, hn = heads[a]
        mid, mn = middles[c]
        phrase = f"the {head} {links[family][b]} the {mid}"
        if family == "nested":
            last, ln = inners[e]
            second = ("near", "next to", "who heard that")[d]
            prompt = f"{times[f]}, {phrase} {second} the {last}"
            label = ln if d == 2 else mn if b == 2 else hn
        else:
            prompt = f"{times[d]} at {places[e]}, the {adjectives[f]} " + phrase[4:]
            if family == "reflexive":
                prompt += " introduced"
                label = mn if b == 2 else hn
            elif family == "embedded":
                label = mn if b != 0 else hn
            elif family == "coordination":
                label = int(hn or b == 1)
            else:
                label = hn
        prompts.append(prompt)
        gold.append(label)
    return dict(prompts=prompts, gold=gold, targets=None)


def _ballot(case):
    family, block = case["family"], case["block"]
    roles = _ballot_roles(block)
    active, _ = _active(family, block)
    names = ["the " + roles[i] for i in active]
    if family == "single":
        rule = f"The motion passes exactly when {names[0]} votes yes."
    elif family == "routing3":
        chair, deputy, left, right, other = names
        rule = (
            f"If {chair} votes no, {other} decides the result. If {chair} votes yes, "
            f"{left} decides when {deputy} votes yes and {right} decides when {deputy} votes no. "
            "The deciding voter must vote yes for the motion to pass."
        )
    else:
        listed = ", ".join(names[:-1]) + ", and " + names[-1]
        condition = (
            "every one of the listed voters votes yes"
            if family.startswith("conjunction")
            else "an odd number of the listed voters vote yes"
        )
        rule = f"The listed voters are {listed}. The motion passes exactly when {condition}."
    prompts, gold = [], []
    for bits in product(range(2), repeat=6):
        ballot = "; ".join(f"{r}: {('no', 'yes')[bit]}" for r, bit in zip(roles, bits))
        prompt = (
            f"{rule}\nRecorded votes: {ballot}.\nDid the motion pass? Answer Yes or No.\nAnswer:"
        )
        if family == "single":
            label = bits[active[0]]
        elif family == "routing3":
            chair, deputy, left, right, other = active
            label = bits[(left if bits[deputy] else right) if bits[chair] else other]
        elif family.startswith("parity"):
            label = sum(bits[i] for i in active) % 2
        else:
            label = int(all(bits[i] for i in active))
        prompts.append(prompt)
        gold.append(label)
    return dict(prompts=prompts, gold=gold, targets=None)


def materialize(case):
    if case["panel"] == "grammar":
        return _grammar(case)
    if case["panel"] == "planted":
        return _ballot(case)
    if case["panel"] != "published":
        raise ValueError(f"Unknown panel {case['panel']}")
    rows = _published()[case["family"]][str(case["block"])]
    return dict(prompts=[p for p, _ in rows], gold=None, targets=[" " + t for _, t in rows])


def published_effects(case, scores):
    """Signed native effects in nats and source inequality decisions on a 4-factor cube.

    Positive margin follows the published prediction. The NP/Z margin is a
    difference of differences; its pass also requires two directional checks.
    FGD has two different regions and hence two scoring games. Both must pass
    for the original conjunction, matching item number and depth across games.
    """
    import numpy as np

    score = np.asarray(scores, dtype=float).reshape((2,) * 4)
    if not np.isfinite(score).all():
        raise ValueError("Published regions require 16 finite surprisal values")
    family = case["family"]
    result = {}
    if family.startswith("npz") or family == "npi":
        labels = (
            ("base", "extended")
            if family.startswith("npz")
            else ("subject_relative", "object_relative")
        )
        for i, key in enumerate(labels):
            a, b, c, d = score[:, :, i, 0].reshape(-1)
            if family == "npi":
                margin = b - c
                passed = c < a and d < b and c < b
            else:
                margin = (a - b) - (c - d)
                passed = a > b and a > c and margin > 0
            result[key] = {"margin": float(margin), "pass": bool(passed)}
    elif family in ("fgd_gap", "fgd_filled"):
        direction = 1 if family == "fgd_filled" else -1
        for i in (0, 1):
            wh, that = score[:, i, 0, 0]
            delta = direction * (wh - that)
            result[f"depth{3 + i}"] = {"margin": float(delta), "pass": bool(delta > 0)}
    else:
        raise ValueError(f"No published predictions for {family}")
    return result
