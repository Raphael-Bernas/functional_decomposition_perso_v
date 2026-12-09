"""Finite, 129-category ARC game with one vector-valued lattice per reference bank.

Column 128 is OTHER. All 128 token IDs were frozen at the intact input. Truth
and fits share binary slot definitions, C-order row IDs and recipient sentences.
"""

from functools import partial
from importlib.metadata import version
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from acl_study_methods import _hybrids, _layout, _rank_metrics
from compare_shap import InvalidEstimate, SHAPIQ_VERSION, UnidentifiableDesign, _values
from compare_shap_sampled import fit_sampled_ksii
from fair_lattice import fit_lattice
from metrics import PROBABILITY_TOLERANCE, _simplex
from scaling_methods import _decode


SHAPE = (2,) * 6


def _validated_ids(ids):
    arr = np.asarray(ids)
    if (
        arr.ndim != 1
        or arr.dtype.kind not in "iu"
        or not len(arr)
        or len(np.unique(arr)) != len(arr)
        or np.any((arr < 0) | (arr >= 64))
    ):
        raise ValueError("Expected distinct integer sentence IDs in [0,64)")
    return arr.astype(int)


def _energy_by_order(coeff, orders):
    # Over recipients, average the squared Euclidean norm of each component.
    energies = np.square(coeff).sum(axis=-1).mean(axis=-1)
    energies[0] = 0.0
    total = float(energies.sum())
    shares = (
        (np.bincount(orders, weights=energies, minlength=7) / total).tolist()
        if total > 1e-14
        else [None] * 7
    )
    return total, shares, energies


def _walsh(table, chars):
    return ((chars @ table.reshape(len(chars), -1)) / len(chars)).reshape(table.shape)


def _trace_r2(prediction, truth):
    denominator = (np.square(truth - truth.mean(axis=0)).sum(axis=-1)).mean()
    error = np.square(truth - prediction).sum(axis=-1).mean()
    return float(1 - error / denominator) if denominator > 1e-14 else None


def _quality(prediction, truth):
    p = prediction.reshape(-1, 129)
    t = truth.reshape(-1, 129)
    simplex = np.stack([_simplex(row) for row in p])
    normalized = np.maximum(0.0, t)
    normalized /= normalized.sum(axis=1, keepdims=True)
    fit = {
        "r2": _trace_r2(prediction, truth),
        "raw_half_l1": float(np.abs(p - t).sum(axis=1).mean() / 2),
        "tv": float(np.abs(simplex - normalized).sum(axis=1).mean() / 2),
        "invalid_probability_fraction": float(
            (
                (p.min(axis=1) < -PROBABILITY_TOLERANCE)
                | (np.abs(p.sum(axis=1) - 1) > PROBABILITY_TOLERANCE)
            ).mean()
        ),
    }
    for key, width in [("", 129), ("explicit_", 128)]:
        predicted = np.argsort(-p[:, :width], axis=1, kind="stable")
        actual = np.argsort(-t[:, :width], axis=1, kind="stable")
        fit[key + "winner_agreement"] = float((predicted[:, 0] == actual[:, 0]).mean())
        actual_rank = np.argsort(actual, axis=1)
        for k in (3, 5, 10, 32):
            fit[f"{key}top{k}_overlap"] = float(
                (np.take_along_axis(actual_rank, predicted[:, :k], axis=1) < k).mean()
            )
    fit["truth_other_winner_fraction"] = float((t.argmax(axis=1) == 128).mean())
    return fit


def _fit(method, values, layout, donors, recipients, seed, shapiq):
    rows, weights, masks, bits, _, _ = layout
    ids = _hybrids(layout, donors, recipients)
    # Use independent caches. All 129 coordinates of a new raw sentence incur one input.
    seen = np.zeros(len(rows), dtype=bool)
    cache = np.empty_like(values)
    batches = 0

    def pay(indices):
        nonlocal batches
        indices = np.asarray(indices, int)
        pending = np.unique(indices[~seen[indices]])
        if len(pending):
            cache[pending] = values[pending]
            seen[pending] = True
            batches += 1
        return cache[indices]

    def game(selected):
        keys = np.asarray(selected, int) @ (1 << np.arange(6))
        return pay(ids[keys]).mean(axis=2)

    start = perf_counter()
    pred = None
    if method == "lattice":
        _, info = fit_lattice(
            rows[donors],
            rows[recipients],
            [(j,) for j in range(6)],
            lambda r: pay(r @ weights),
            [],
            include_coefficients=True,
            return_predictions=False,
        )
        pred = _decode(info["support"], info["coefficients"], masks)
        row = {
            k: info[k]
            for k in [
                "status",
                "epsilon",
                "reference_cutoff",
                "converged",
                "support",
                "max_order",
                "paid_terms",
                "expanded_nodes",
                "computed_nodes",
            ]
        }
    elif method == "kernel2":
        row = {"requested_order": 2, "selector_budget": 48}
        estimator = SimpleNamespace(KernelSHAPIQ=partial(shapiq.KernelSHAPIQ, pairing_trick=True))
        try:
            support, coef, meta = fit_sampled_ksii(
                "shapiq_kernel", game, 6, 2, 48, seed, estimator, _values
            )
        except (InvalidEstimate, UnidentifiableDesign) as err:
            row.update(status="unidentifiable", reason=str(err))
        else:
            pred = _decode(support, coef, masks)
            row.update(
                status="ok",
                support=support.tolist(),
                sampled_masks=meta["sampled_masks"],
                max_order=2,
                paid_terms=len(support) - 1,
            )
    elif method == "empirical_grid":
        pred = game(bits)
        row = {"status": "ok", "max_order": 6, "paid_terms": 63}
    else:
        raise ValueError("Unknown vector method")
    row.update(
        method=method,
        fit_seconds=perf_counter() - start,
        raw_ids=np.flatnonzero(seen).tolist(),
        unique_inputs=int(seen.sum()),
        request_batches=batches,
        timing_mode="stored_response_replay",
    )
    return pred, row


def analyze_vector(values, donor_ids, recipient_ids, seed):
    """Return JSON-ready vector reconstruction scores on all selectors and disjoint donors.

    R² uses summed squared errors over the 129 coordinates and centers each
    recipient separately. Rankings use raw fitted scores with stable ties. TV
    uses Euclidean simplex projection. The audit is independent of every fit.
    """
    import shapiq

    if version("shapiq") != SHAPIQ_VERSION:
        raise RuntimeError(f"This study validates shapiq=={SHAPIQ_VERSION}")
    raw = np.asarray(values, dtype=float)
    if (
        raw.shape != (64, 129)
        or not np.isfinite(raw).all()
        or raw.min() < -PROBABILITY_TOLERANCE
        or np.max(np.abs(raw.sum(axis=1) - 1)) > PROBABILITY_TOLERANCE
    ):
        raise ValueError("Expected 64 finite 129-category probability laws")
    donors, recipients = _validated_ids(donor_ids), _validated_ids(recipient_ids)
    if np.isin(donors, recipients).any():
        raise ValueError("Donors and recipients must be disjoint")
    held = np.setdiff1d(np.arange(64), np.r_[donors, recipients])
    if not len(held):
        raise ValueError("At least one independent audit donor is required")
    layout = _layout(SHAPE)
    _, weights, masks, bits, order, chars = layout
    with threadpool_limits(limits=1, user_api="blas"):
        # The bit-mask numerical order is different from C-order raw sentence IDs.
        variance, shares, raw_energy = _energy_by_order(
            _walsh(raw[(bits @ weights), None, :], chars), order
        )
        if not np.isclose(variance, raw.var(axis=0).sum(), rtol=2e-10, atol=1e-13):
            raise ArithmeticError("Raw vector ANOVA does not reconstruct trace variance")
        fresh = raw[_hybrids(layout, held, recipients)].mean(axis=2)
        empirical = raw[_hybrids(layout, donors, recipients)].mean(axis=2)
        _, fresh_shares, fresh_energy = _energy_by_order(_walsh(fresh, chars), order)
        fits = []
        for name in ("lattice", "kernel2", "empirical_grid"):
            pred, row = _fit(name, raw, layout, donors, recipients, int(seed), shapiq)
            if pred is not None:
                for label, t in [("fresh", fresh), ("empirical", empirical)]:
                    row.update({label + "_" + k: v for k, v in _quality(pred, t).items()})
                co = _walsh(pred, chars)
                _, pred_shares, pred_energy = _energy_by_order(co, order)
                row["surrogate_order_shares"] = pred_shares
                row["rank_by_order"] = _rank_metrics(pred_energy, fresh_energy, masks, order, [])
                row["projected_fresh_r2_by_order"] = [
                    _trace_r2(
                        (
                            chars[:, order <= k] @ co[order <= k].reshape((order <= k).sum(), -1)
                        ).reshape(pred.shape),
                        fresh,
                    )
                    for k in range(1, 7)
                ]
            fits.append(row)
    return {
        "seed": int(seed),
        "donor_ids": donors.tolist(),
        "recipient_ids": recipients.tolist(),
        "fresh_donor_ids": held.tolist(),
        "truth": {
            "raw_trace_variance": variance,
            "raw_order_shares": shares,
            "raw_order3plus_fraction": sum(shares[3:]) if shares[0] is not None else None,
            "raw_term_energy": raw_energy.tolist(),
            "fresh_order_shares": fresh_shares,
        },
        "rows": fits,
    }
