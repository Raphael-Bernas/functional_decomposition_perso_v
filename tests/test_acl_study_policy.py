import pandas as pd
import pytest

from acl_study_policy import calibrated_orders


def test_order_selection_is_independent_of_held_out_scores_and_costs():
    rows = []
    for split, cases in [("calibration", ("source_a", "source_b")), ("test", ("new",))]:
        for case in cases:
            for seed in (1, 2):
                # Kernel2 is slightly more accurate on the source, but kernel1
                # is within .01 R² and cheaper. Kernel3 lacks one source fit.
                for method, score, cost in [
                    ("kernel1", 0.79, 10),
                    ("kernel2", 0.797, 20),
                    ("kernel3", 0.99, 2),
                    ("lattice", 0.75, 4),
                ]:
                    if case == "source_b" and seed == 2 and method == "kernel3":
                        continue
                    rows.append(
                        dict(
                            panel="grammar",
                            family="nested",
                            split=split,
                            case_id=case,
                            cluster=case,
                            seed=seed,
                            status="ok",
                            method=method,
                            fresh_r2=score,
                            fresh_mae=0.03,
                            unique_inputs=cost,
                        )
                    )
    frame = pd.DataFrame(rows)
    original = calibrated_orders(frame)
    # Give kernel2 a huge apparent advantage on every held-out observation.
    held = frame.split.eq("test")
    frame.loc[held & frame.method.eq("kernel1"), ["fresh_r2", "unique_inputs"]] = [-4.0, 200]
    frame.loc[held & frame.method.eq("kernel2"), ["fresh_r2", "unique_inputs"]] = [1.0, 1]
    changed = calibrated_orders(frame)
    for result in (original, changed):
        assert result.kernel_method.tolist() == ["kernel1", "kernel1"]
        assert set(result.case_id) == {"new"}
        assert result.source_cases.tolist() == [2, 2]
        assert result.selection_source_r2.tolist() == pytest.approx([0.79, 0.79])
    assert changed.fresh_r2_kernel.tolist() == [-4.0, -4.0]
    assert changed.unique_inputs_kernel.tolist() == [200, 200]
