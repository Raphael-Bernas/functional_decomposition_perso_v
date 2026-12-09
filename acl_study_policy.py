"""Select a fixed Kernel order on source lexicons, evaluate it on held-out lexicons."""

import pandas as pd


def calibrated_orders(frame):
    if frame.empty:
        return pd.DataFrame()
    choices = frame[frame.method.isin([f"kernel{k}" for k in range(1, 6)])].copy()
    result = []
    for (panel, family), group in choices.groupby(["panel", "family"]):
        calibration = group[group.split == "calibration"]
        test = group[group.split == "test"]
        if calibration.case_id.nunique() < 2 or test.empty:
            continue
        valid = calibration[(calibration.status == "ok") & calibration.fresh_r2.notna()]
        expected = len(calibration[["case_id", "seed"]].drop_duplicates())
        by = valid.groupby("method").agg(
            n=("case_id", "size"), r2=("fresh_r2", "mean"), cost=("unique_inputs", "mean")
        )
        by = by[by.n == expected]
        if by.empty:
            continue
        eligible = by[by.r2 >= by.r2.max() - 0.01]
        method = eligible.sort_values(["cost", "r2"], ascending=[True, False], kind="stable").index[
            0
        ]
        col = ["case_id", "cluster", "seed", "fresh_r2", "fresh_mae", "unique_inputs", "status"]
        selected = test[test.method == method][col]
        lat = frame[
            (frame.panel == panel) & (frame.family == family) & (frame.method == "lattice")
        ][col]
        merged = selected.merge(
            lat, on=["case_id", "cluster", "seed"], suffixes=("_kernel", "_lattice")
        )
        merged = merged.assign(
            family=family,
            panel=panel,
            kernel_method=method,
            source_cases=calibration.case_id.nunique(),
            source_uncached_sum_inputs=calibration.unique_inputs.sum(),
            selection_source_r2=by.loc[method, "r2"],
        )
        result.append(merged)
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()
