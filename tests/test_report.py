"""Keep the written conclusions consistent with the distributed error summaries."""

import unittest

import numpy as np
import pandas as pd

from study.report import development_table, holdout_table, load, refit_table


class EvidenceTests(unittest.TestCase):
    def test_group_coverage_and_direction(self):
        frames = {name: pd.DataFrame.from_dict(records, orient="index")
                  for name, records in load()["paired"]["original_units"].items()}
        cat, ridge = frames["CatBoost"], frames["Ridge"]
        self.assertEqual(list(cat.index), list("ABCD"))
        self.assertTrue(cat.index.equals(ridge.index))
        self.assertTrue(cat.maneuver_rmse.isna().equals(ridge.maneuver_rmse.isna()))
        self.assertEqual(cat.maneuver_rmse.count(), 2)
        self.assertTrue((cat.at_peak < 0).all())
        self.assertTrue((cat.rmse < ridge.rmse).all())
        # A predicted maximum cannot be smaller than the prediction at the true peak.
        for scores in frames.values():
            self.assertTrue((scores.max_gap >= scores.at_peak).all())

    def test_reported_error_reductions(self):
        study = load()
        table = holdout_table(study)
        np.testing.assert_array_equal(table.loc["CatBoost"].round(2), [1.66, 2.29, 3.69, 2.93])
        np.testing.assert_array_equal(table.loc["Ridge"].round(2), [3.62, 5.56, 6.04, 4.47])
        rmse = table["Record RMSE"]
        self.assertEqual(round(100 * (1 - rmse.CatBoost / rmse.Ridge), 1), 54.1)
        cat = development_table(study).loc["CatBoost"]
        self.assertEqual(round(100 * (1 - cat.engineered / cat.direct), 1), 10.8)

    def test_scaling_comparison_is_separate_from_portable_refit(self):
        study = load()
        paired = refit_table(study)
        np.testing.assert_array_equal(paired["Record RMSE"].round(3), [1.660, 1.644, 1.584])
        ridge = refit_table(study, model="Ridge")
        np.testing.assert_allclose(ridge.iloc[0], ridge.iloc[1], atol=1e-4)
        scores = development_table(study).engineered
        gains = 100 * (1 - scores.drop("Ridge") / scores.Ridge)
        self.assertEqual(round(gains.min(), 1), 52.7)
        self.assertEqual(round(gains.max(), 1), 53.8)
