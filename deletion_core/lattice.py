"""Replay InterQAt on complete physical token-deletion games.

The search sees only the hybrid token sequences it requests. The validation
set is charged once as a union with purchased inputs. The complete cube is
used to score each predictor after its coefficients have been computed.
"""
import json
from time import perf_counter

import numpy as np

from frontier_lattice import run_lattice


FRACTIONS_16 = (4, 6, 8, 10, 12, 14, 15, 16)


def compact(row):
    return row[row != -1].astype("<i4", copy=False).tobytes()


class PhysicalDeletionGame:
    def __init__(self, truth, recipient, positions, baseline):
        self.truth = truth
        self.ids = []
        self.lookup = {}
        self.paid = {}
        self.representatives = []
        self.rows = 0
        for mask in range(len(truth)):
            active = [p for i, p in enumerate(positions) if mask & (1 << i)]
            row = baseline.copy()
            row[active] = recipient[active]
            key = compact(row)
            physical_id = self.lookup.setdefault(key, len(self.lookup))
            if physical_id == len(self.representatives):
                self.representatives.append(mask)
            elif not np.array_equal(truth[self.representatives[physical_id]], truth[mask]):
                raise ValueError("Two identical physical prompts have different model responses")
            self.ids.append(physical_id)
        self(recipient[None, :])

    def __call__(self, rows):
        self.rows += len(rows)
        physical = [self.lookup[compact(row)] for row in rows]
        self.paid.update(dict.fromkeys(physical))
        return self.truth[[self.representatives[i] for i in physical]]


def game_path(folder, search_runner=run_lattice):
    metadata = json.loads((folder / "intervention.json").read_text())
    bank = np.asarray(metadata["anchors"], dtype="<i4")
    positions = metadata["positions"]
    baseline = np.asarray(metadata["baseline"], dtype="<i4")
    d = len(positions)
    if not np.all(baseline[positions] == -1):
        raise ValueError("Expected deletion intervention")
    with np.load(folder / "truth.npz") as data:
        truth = np.asarray(data["y_local"], dtype=float)
        validation = data["m_validation"]
        if not bool(data["complete"]) or not np.array_equal(data["m_local"], np.arange(2**d)):
            raise ValueError("Exact audit requires a complete ordered game")
        np.testing.assert_array_equal(data["y_validation"], truth[validation])
    game = PhysicalDeletionGame(truth, bank[0], positions, baseline)
    cube = np.arange(len(truth))
    degree = np.array([int(m).bit_count() for m in cube])
    weights = np.stack([np.bincount(validation, minlength=len(cube))/len(validation),
                        .8**degree * .2**(d-degree), np.full(len(cube), 1/len(cube))])
    variance = np.array([w @ np.square(truth - w @ truth).sum(axis=1) for w in weights])
    if np.min(variance) < 1e-20:
        raise ValueError(f"{folder} has undefined local R²")
    validation_ids = {game.ids[int(m)] for m in validation}
    pred = {name: np.zeros_like(truth) for name in ("centered", "original")}
    terms = {}
    records = []
    max_order = 0
    active_support = []

    def record(method, values, nterms, order, cost, total, kind, event):
        err = truth - values
        valid, audit, uniform = 1 - weights @ np.square(err).sum(axis=1)/variance
        local_tv = .5 * (weights[1] @ np.abs(err).sum(axis=1))
        records.append(dict(case=folder.parent.name, law="deletion", d=d, method=method,
                            full_grid_queries=len(game.lookup), terms=nterms, order=order,
                            fit_queries=cost, total_queries=total, block_kind=kind,
                            validation_r2=valid, audit_r2=audit, uniform_r2=uniform, local_tv=local_tv,
                            anchor_mse=event.get("anchor_mse"), anchor_variance=event.get("anchor_variance"),
                            search_replay_seconds=event.get("search_replay_seconds", 0.)))

    for method in pred:
        record(method, truth[-1], 0, 0, 1, 1, "intact", {})

    def checkpoint(block, forward_coef, event):
        nonlocal max_order, diagnostic_seconds
        cb_start = perf_counter()
        event["search_replay_seconds"] = cb_start - search_start - diagnostic_seconds
        for mask, a in zip(block, forward_coef):
            mask = int(mask)
            complement = len(truth)-1-mask
            physical_id = game.ids[complement]
            if physical_id not in game.paid:
                raise RuntimeError("The centered readout requested an unpaid response")
            rev = truth[game.representatives[physical_id]].copy()
            sub = mask
            while sub:
                sub = (sub-1) & mask
                rev -= terms[sub]
            terms[mask] = rev
            active_support.append(mask)
            is_active = cube & mask == mask
            pred["original"][is_active] += a
            pred["centered"][is_active[::-1]] += rev
            max_order = max(max_order, mask.bit_count())
        cost = len(game.paid)
        assert event["cost"]["queries"] == cost
        total = cost + len(validation_ids.difference(game.paid))
        for method, yhat in pred.items():
            record(method, yhat, len(terms)-1, max_order, cost, total, "paid-block", event)
        diagnostic_seconds += perf_counter() - cb_start

    diagnostic_seconds = 0.
    search_start = perf_counter()
    search = search_runner(bank, bank[0], [(i,) for i in positions], game, mode="deletion",
                         baseline=baseline, epsilon=1e-12, batch_size=16,
                         counters=lambda: {"queries": len(game.paid)}, on_checkpoint=checkpoint)
    if search["status"] not in ("epsilon", "frontier_exhausted"):
        raise RuntimeError(search["status"])
    assert active_support == search["support"]
    trace = dict(support=np.asarray(active_support, dtype=int), original=search["coefficients"],
                 centered=np.stack([terms[mask] for mask in active_support]),
                 physical_ids=np.asarray(game.ids, dtype=int),
                 paid_ids_in_order=np.array(list(game.paid), dtype=int),
                 validation_masks=validation, search_status=search["status"],
                 threshold_stops=json.dumps(search["threshold_stops"]))
    return records, trace


def select(records, budgets=None):
    size = records[0]["full_grid_queries"]
    schedule = ([(0, 1)] + [(n, max(1, n*size//16)) for n in FRACTIONS_16]
                if budgets is None else [(None, b) for b in budgets])
    result = []
    for numerator, budget in schedule:
        for method in ("original", "centered"):
            affordable = [r for r in records if r["method"] == method and r["total_queries"] <= budget]
            best_valid = max(r["validation_r2"] for r in affordable)
            candidates = [r for r in affordable if r["validation_r2"] >= best_valid-1e-8]
            best = min(candidates, key=lambda r: (r["order"], r["terms"], r["total_queries"],
                                                   -r["validation_r2"]))
            spent = max(r["total_queries"] for r in affordable)
            result.append(dict(best, fraction=numerator/16 if numerator else None,
                               budget=budget, selection_queries=spent))
    return result
