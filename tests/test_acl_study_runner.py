from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import acl_study as runner
from acl_study_oracle import CaseOracle
from acl_study_qa import materialize_qa, spans


class Tokenizer:
    def __call__(self, texts, **kwargs):
        return {"input_ids": [[ord(c) for c in text] for text in texts]}


class Model:
    tokenizer = Tokenizer()

    def logits(self, rows):
        return torch.stack(
            [torch.arange(140, dtype=torch.float64) * (0.001 * (r[-1] % 7 + 1)) for r in rows]
        )


class TestRunner(unittest.TestCase):
    def test_choice_and_vector_target(self):
        case = dict(
            panel="qa", case_id="t", answer_words=["A", "B", "C", "D"], gold_index=2, intact_index=1
        )
        m = Model()
        o = CaseOracle(m, case, dict(prompts=["xxx", "yyyy"], gold=None, targets=None), 4)
        a = o.score([0, 1], details=True)
        logits = m.logits([[120], [121]])
        np.testing.assert_allclose(a["values"], logits[:, [65, 66, 67, 68]].softmax(1)[:, 2])
        np.testing.assert_allclose(a["top128_other"].sum(1), 1, atol=2e-6)
        np.testing.assert_allclose(
            a["top128_other"][:, :128], logits.softmax(1)[:, a["top128_ids"]], rtol=1e-6
        )

    def test_critical_region(self):
        m = Model()
        o = CaseOracle(
            m,
            dict(panel="published", case_id="t"),
            dict(prompts=["abc", "def"], gold=None, targets=["xy", "z"]),
            4,
        )
        a = o.score([1, 0])
        logp = m.logits([[102], [99], [120]]).log_softmax(1)
        np.testing.assert_allclose(a, [-logp[0, 122], -logp[1, 120] - logp[2, 121]])

    def test_aligned_qa_no_label_assumed_on_hybrids(self):
        c = dict(
            slots=spans("Which of these six animals usually lives in water?"),
            alternative=["[...]"] * 6,
            choices=["A", "B", "C", "D"],
        )
        out = materialize_qa(c)
        self.assertEqual(len(set(out["prompts"])), 64)
        self.assertIsNone(out["gold"])
        self.assertIn("usually lives in water?", out["prompts"][-1])

    def test_config_immutability_and_time_forecast(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p = out / "fixed.json"
            runner.fixed(p, {"x": 1})
            runner.fixed(p, {"x": 1})
            with self.assertRaises(ValueError):
                runner.fixed(p, {"x": 2})
            held = [dict(case_id="c", panel="qa", family="f", shape=[2] * 6)]
            runner.save(
                out / "live" / "c" / "sample.json",
                dict(mode="multi", method="lattice", seconds=0.25),
            )
            fc = runner.forecast_timings(out, held, [1, 2], ["lattice"], 100)
            self.assertEqual(fc["predicted_case_banks_within_clock"], 2)
            self.assertEqual(
                runner.forecast_timings(out, held, [1, 2], ["lattice"], 0.001)[
                    "predicted_case_banks_within_clock"
                ],
                0,
            )

    def test_closed_run_does_not_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            runner.save(
                out / "clock.json", dict(status="budget_reached", seconds=88, limit_seconds=100)
            )
            with patch(
                "acl_study.subprocess.Popen", side_effect=AssertionError("unexpected launch")
            ):
                self.assertEqual(runner.supervise(SimpleNamespace(hours=100 / 3600), out), 0)


if __name__ == "__main__":
    unittest.main()
