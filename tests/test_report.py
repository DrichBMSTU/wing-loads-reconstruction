"""Keep the written conclusions consistent with the distributed error summaries."""

import unittest

import numpy as np
import pandas as pd

from study.report import development_table, holdout_table, load, refit_table


class EvidenceTests(unittest.TestCase):
    def test_development_peak_scores_and_model_selection_are_distinct(self):
        dev = load()["development"]
        base, weighted = dev["weight_check"]["peak_mae"]
        self.assertEqual(round(100 * (1 - weighted / base), 1), 1.5)
        self.assertNotIn("peak_mae", dev["border_check"])
        self.assertEqual(dev["border_check"]["pooled_rmse"], [1.8671, 1.8462])
        self.assertEqual(dev["border_refit"]["pooled_rmse"], [1.8574, 1.843])
        standard, refined = dev["border_refit"]["peak_mae"]
        self.assertEqual(round(100 * (1 - refined / standard), 1), 12.1)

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
        np.testing.assert_array_equal(table.loc["CatBoost"].round(2), [1.66, 2.29, 2.55, 2.00])
        np.testing.assert_array_equal(table.loc["Ridge"].round(2), [3.62, 5.56, 4.33, 3.22])
        catboost = study["paired"]["original_units"]["CatBoost"]
        np.testing.assert_array_equal(
            [round(catboost[g]["at_peak"], 2) for g in "ABCD"], [-0.90, -5.49, -0.45, -3.37]
        )
        self.assertEqual(round(catboost["A"]["max_gap"], 2), 0.39)
        rmse = table["Record RMSE"]
        self.assertEqual(round(100 * (1 - rmse.CatBoost / rmse.Ridge), 1), 54.1)
        cat = development_table(study).loc["CatBoost"]
        self.assertEqual(round(100 * (1 - cat.engineered / cat.direct), 1), 10.8)

    def test_scaling_comparison_is_separate_from_portable_refit(self):
        study = load()
        paired = refit_table(study)
        np.testing.assert_array_equal(paired["Record RMSE"].round(3), [1.660, 1.644, 1.584])
        np.testing.assert_array_equal(paired["MAE at peak"].round(3), [2.550, 2.556, 2.723])
        np.testing.assert_array_equal(paired["MAE of maxima"].round(3), [2.003, 1.545, 1.710])
        ridge = refit_table(study, model="Ridge")
        np.testing.assert_allclose(ridge.iloc[0], ridge.iloc[1], atol=1e-4)
        scores = development_table(study).engineered
        gains = 100 * (1 - scores.drop("Ridge") / scores.Ridge)
        self.assertEqual(round(gains.min(), 1), 52.7)
        self.assertEqual(round(gains.max(), 1), 53.8)
