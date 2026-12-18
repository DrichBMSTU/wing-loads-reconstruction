import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from wingloads.data import assemble, read_records
from wingloads.demo import demo_batches, example_record
from wingloads.metrics import score_groups, score_trace, summarize
from wingloads.models import fit_predict, out_of_fold


class MetricTests(unittest.TestCase):
    def test_delayed_peak_and_first_tie(self):
        result = score_trace([1, 4, 4, 2], [1, 2, 4, 3], [0, 1, 0, 0])
        self.assertAlmostEqual(result["rmse"], np.sqrt(5 / 4))
        self.assertEqual(result["maneuver_rmse"], 2)
        self.assertEqual(result["at_peak"], -0.5)
        self.assertEqual(result["max_gap"], 0)

    def test_signed_measured_maximum_is_denominator_for_both_errors(self):
        result = score_trace([-9, 4, 2], [-9, 3, 6], [0, 0, 0])
        self.assertEqual(result["at_peak"], -0.25)
        self.assertEqual(result["max_gap"], 0.5)

    def test_nonpositive_measured_maximum(self):
        for peak in (0, -1):
            with self.subTest(peak=peak), self.assertRaisesRegex(ValueError, "positive measured"):
                score_trace([-3, peak], [-1, 2], [0, 1])

    def test_macro_average_and_missing_coverage(self):
        rows = [score_trace([2], [1], [0]), score_trace([4, 4, 4], [7, 7, 7], [1, 1, 0])]
        summary = summarize(pd.DataFrame(rows))
        self.assertEqual(summary.rmse, 2)
        self.assertEqual(summary.peak_mae, (1 / 2 + 3 / 4) / 2)
        self.assertEqual(summary.max_mae, (1 / 2 + 3 / 4) / 2)
        self.assertEqual(summary.maneuver_groups, 1)
        self.assertEqual(summary.maneuver_rmse, 3)
        self.assertTrue(np.isnan(rows[0]["maneuver_rmse"]))

    def test_invalid_prediction(self):
        with self.assertRaises(ValueError):
            score_trace([1, 2], [1], [0, 0])
        with self.assertRaises(ValueError):
            score_trace([1], [np.nan], [1])


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev, cls.test = demo_batches()

    def test_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, "both sides"):
            fit_predict(self.dev, self.dev, "ridge")

    def test_grouped_cv(self):
        for folds in (None, 3):
            p = out_of_fold(self.dev, "ridge", folds=folds, weight=30)
            self.assertTrue(np.isfinite(p).all())
            self.assertEqual(p.shape, self.dev.y.shape)

    def test_demo_fit_and_holdout_coverage(self):
        for model in ("ridge", "demo"):
            scores = score_groups(self.test, fit_predict(self.dev, self.test, model))
            self.assertEqual(len(scores), 3)
            self.assertEqual(scores.maneuver_rmse.count(), 2)
            self.assertTrue(np.isfinite(scores.rmse).all())

    def test_holdout_labels_cannot_affect_fitting(self):
        from dataclasses import replace

        hidden = replace(self.test, y=np.zeros_like(self.test.y), maneuver=~self.test.maneuver)
        np.testing.assert_allclose(fit_predict(self.dev, hidden, "ridge", weight=30),
                                   fit_predict(self.dev, self.test, "ridge", weight=30))

    def test_archive_roundtrip_and_schema(self):
        with tempfile.TemporaryDirectory() as root:
            data = example_record(9, n=60)
            dest = Path(root) / "toy.npz"
            np.savez(dest, **data, sample=np.r_[0:30, 50:80])
            batch = assemble(read_records(Path(root)))
            np.testing.assert_array_equal(batch.y, data.moment)
            self.assertTrue(np.isnan(batch.x.iloc[30].alpha_rate))
            np.savez(dest, **data, extra=np.ones(60))
            with self.assertRaises(ValueError):
                list(read_records(Path(root)))
