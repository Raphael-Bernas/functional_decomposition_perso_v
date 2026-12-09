"""Rebuild the bundled text-only subset from the pinned upstream test_suites/json directory."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re

REVISION = "2f42038477a9f03ab66f308a963ed49864cd8111"
SUITES = (
    "npz_ambig",
    "npz_ambig_mod",
    "npz_obj",
    "npz_obj_mod",
    "npi_src_any",
    "npi_orc_any",
    "fgd-embed3",
    "fgd-embed4",
)
# Original Git blob identifiers from the pinned revision.
BLOBS = {
    "npz_ambig": "ce6aa4e7068904e0d948e9edd167d9d3837f486e",
    "npz_ambig_mod": "078b67aa4dc95dec67eab87daa84d48722ea1794",
    "npz_obj": "c9e41fc50ceaafcd43c5c5d21550a45d82816fc9",
    "npz_obj_mod": "11bca043f6180a75bd1ce30a9577f92681d9997e",
    "npi_src_any": "0c5336dd2bf9e04bc8ee31e3e85d00289aab1a29",
    "npi_orc_any": "c0682ece7a3d4a2d73e0f01fa13b9f8dbb893213",
    "fgd-embed3": "58132951b16d27f6651f4b250be39d556698294c",
    "fgd-embed4": "78c80325092f84ffe01f5731b34eb0ccfeae5a11",
}


def contents(cond):
    return [region["content"] for region in cond["regions"]]


def garden(tables, item_id, family):
    entries = {}
    for mod in (0, 1):
        for cond in tables[family + ("_mod" if mod else "")][item_id]["conditions"]:
            name = cond["condition_name"]
            control = int(name.startswith(("unambig", "obj_")))
            comma = int(name.endswith("_comma"))
            r = contents(cond)
            opening, subject = re.fullmatch(r"(.*?)(\s+the\s+.*)", r[0], re.I).groups()
            alternative = next(word for word in ("When", "While", "As") if word != opening)
            for k, word in enumerate((opening, alternative)):
                prefix = " ".join(s for s in [word + subject, r[1] + r[2], *r[3 : 4 + mod]] if s)
                entries[control, comma, mod, k] = [prefix, r[4 + mod]]
    return entries


def polarity(tables, item_id):
    entries = {}
    for kind, suite in enumerate(("npi_src_any", "npi_orc_any")):
        for cond in tables[suite][item_id]["conditions"]:
            main, embedded = [int(x == "neg") for x in cond["condition_name"].split("_")]
            r = contents(cond)
            assert r[2] == "that" and r[7] == "any"
            for k, relative in enumerate(("that", "who")):
                entries[main, embedded, kind, k] = [" ".join(r[:2] + [relative] + r[3:7]), r[7]]
    return entries


def filler_gap(tables, item_id, probe):
    entries = {}
    for depth, src in enumerate(("fgd-embed3", "fgd-embed4")):
        for cond in tables[src][item_id]["conditions"]:
            comp, gap = cond["condition_name"].split("_")
            if (gap == "gap") != (probe == "gap"):
                continue
            r = contents(cond)
            index = 6 if gap == "gap" else 5
            for frame, main in enumerate((r[0], "The interview established")):
                for opener, intro in enumerate(("", "For example, ")):
                    body = " ".join(s for s in [main, *r[1:index]] if s)
                    if intro and not body.startswith("I "):
                        body = body[0].lower() + body[1:]
                    entries[int(comp == "that"), depth, frame, opener] = [intro + body, r[index]]
    return entries


def build(source, destination):
    tables, hashes = {}, {}
    for suite in SUITES:
        data = (source / (suite + ".json")).read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest()
        if blob != BLOBS[suite]:
            raise ValueError(f"{suite} differs from upstream commit {REVISION}")
        hashes[suite] = hashlib.sha256(data).hexdigest()
        tables[suite] = {i["item_number"]: i for i in json.loads(data)["items"]}
    panels = {}
    for family, ids, func in [
        ("npz_ambig", tables["npz_ambig"], lambda i: garden(tables, i, "npz_ambig")),
        ("npz_obj", tables["npz_obj"], lambda i: garden(tables, i, "npz_obj")),
        ("npi", tables["npi_src_any"], lambda i: polarity(tables, i)),
        ("fgd_gap", tables["fgd-embed3"], lambda i: filler_gap(tables, i, "gap")),
        ("fgd_filled", tables["fgd-embed3"], lambda i: filler_gap(tables, i, "filled")),
    ]:
        panels[family] = {}
        for item in ids:
            cells = func(item)
            assert len(cells) == 16 and len({p for p, _ in cells.values()}) == 16
            assert len({t for _, t in cells.values()}) == 1
            panels[family][item] = [cells[x] for x in itertools.product(range(2), repeat=4)]
    payload = dict(revision=REVISION, upstream_sha256=hashes, cases=panels)
    destination.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Pinned upstream test_suites/json directory")
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    build(args.source, args.destination)
