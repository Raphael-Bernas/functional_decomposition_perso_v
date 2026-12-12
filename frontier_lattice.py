"""Local-frontier readout of the original anchored search for one intact prompt."""

import numpy as np

from fair_lattice import fit_lattice
from frontier_protocol import DIRECT
from lattice import _token_rows


def run_lattice(anchors, recipient, groups, evaluate, *, mode="swap", baseline=None,
                epsilon=.05, reference_cutoff=False, batch_size=16, counters=None,
                deadline=None, on_checkpoint=None, monitor_epsilons=(.10, .05, .01)):
    """Search the supplied anchor prefix and pay for a frozen recipient predictor.

    The driver supplies the same ordered anchors[:2], [:4], or [:8] to all arms.
    In swap games the predictor averages over these anchors. For deletion and
    fixed-position attention masking the search still uses diverse anchor rows,
    and the paid recipient coefficients use their unique all-absent baseline. Both go through evaluate(),
    so a cold physical meter charges the distinct inputs needed for either.

    Native loss always refers to the search bank. `threshold_stops` gives the
    costs of separate natural stops while replaying their common tighter path.
    Only tolerances at least epsilon can be observed on this run. A flat bank
    has no defined normalized score. `paid_blocks` are ordered support prefixes,
    usable for post-hoc scoring at any physical budget without further fitting.
    """
    a = _token_rows(anchors)
    x = _token_rows(np.asarray(recipient).reshape(1, -1))
    if mode not in ("swap", *DIRECT):
        raise ValueError(f"Unknown intervention {mode!r}")
    donors = None
    if mode in DIRECT:
        if baseline is None:
            raise ValueError(f"{mode} needs the all-absent recipient baseline")
        donors = _token_rows(np.asarray(baseline).reshape(1, -1))
        if not np.any(np.all(a == donors, axis=1)) or not np.any(np.all(a == x, axis=1)):
            raise ValueError(f"The {mode} bank must contain the intact and all-absent rows")
    elif baseline is not None:
        raise ValueError("Swap readouts use the supplied anchor bank as their donors")

    def notify(masks, values, event):
        on_checkpoint(masks, values[:, 0], event)

    _, info = fit_lattice(
        a, x, groups, evaluate, [], epsilon=epsilon, reference_cutoff=reference_cutoff,
        batch_size=batch_size, counters=counters, deadline=deadline,
        on_checkpoint=notify if on_checkpoint else None,
        include_coefficients=True, return_predictions=False, recipient_donors=donors,
        monitor_epsilons=[tol for tol in monitor_epsilons if tol >= epsilon],
    )
    if "coefficients" in info:
        info["coefficients"] = info["coefficients"][:, 0]
    else:
        info["coefficients"] = np.empty((0, 0), dtype=np.float64)
    variance = info["anchor_variance"]
    info.update(mode=mode, search_anchors=len(a), readout_donors=len(donors) if donors is not None else len(a),
                anchor_sse=None if info["anchor_mse"] is None else len(a)*info["anchor_mse"],
                anchor_sst=None if variance is None else len(a)*variance,
                native_loss=None if not variance or info["anchor_mse"] is None else info["anchor_mse"]/variance)
    return info


def predict_lattice(support, coefficients, masks, *, order=None):
    """Decode a paid support prefix without accessing the oracle."""
    coefficients = np.asarray(coefficients)
    if coefficients.ndim != 2 or len(coefficients) != len(support) or not len(coefficients):
        raise ValueError("A paid intercept and a coefficient vector per subset are required")
    if support[0] != 0:
        raise ValueError("The first term must be the intercept")
    masks = [int(m) for m in masks]
    result = np.zeros((len(masks), coefficients.shape[1]), dtype=coefficients.dtype)
    for start in range(0, len(support), 128):
        ids = [i for i in range(start, min(start + 128, len(support)))
               if order is None or int(support[i]).bit_count() <= order]
        if ids:
            subsets = [int(support[i]) for i in ids]
            use = np.array([[(term & mask) == term for term in subsets] for mask in masks],
                           dtype=coefficients.dtype).reshape(len(masks), len(ids))
            result += use @ coefficients[ids]
    return result
