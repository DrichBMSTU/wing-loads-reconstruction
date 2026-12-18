import unittest

import numpy as np
import pandas as pd

from wingloads.demo import example_record
from wingloads.metrics import score_trace
from wingloads.scaling import fit_scales, nondimensionalize


class ScalingTests(unittest.TestCase):
    def test_pooled_reference_and_unclipped_holdout(self):
        a = example_record(1, n=100)
        b = example_record(2, n=200)
        a["moment"] = -np.arange(100)
        b["moment"] = np.arange(100, 300)
        refs = fit_scales([a, b])
        self.assertAlmostEqual(refs.moment, np.quantile(np.arange(300), .95))
        held = example_record(5, n=100)
        held["moment"] = -2 * refs.moment
        scaled = nondimensionalize(held, refs)
        np.testing.assert_allclose(scaled.moment, -2)
        pd.testing.assert_series_equal(held.normal_load, scaled.normal_load)
        self.assertAlmostEqual(refs.moment, np.quantile(np.arange(300), .95))

    def test_sparse_channel_fallback_and_missing_data(self):
        frame = example_record(1, n=100)
        frame["slat"] = 0.0
        frame.loc[2, "slat"] = -3.0
        frame.loc[3, "alpha"] = np.nan
        refs = fit_scales([frame])
        self.assertEqual(refs.slat, 3.0)
        self.assertTrue(np.isnan(nondimensionalize(frame, refs).loc[3, "alpha"]))
        with self.assertRaises(ValueError):
            fit_scales([frame.assign(slat=0)])

    def test_rescaling_changes_rmse_but_preserves_relative_peak_errors(self):
        y = np.array([3., 9., 7., -4.])
        pred = np.array([4., 7., 8., -3.])
        mask = [False, True, True, False]
        ref = 8.3
        original = score_trace(y, pred, mask)
        scaled = score_trace(y / ref, pred / ref, mask)
        for key in ("rmse", "maneuver_rmse"):
            self.assertAlmostEqual(scaled[key], original[key] / ref)
        for key in ("at_peak", "max_gap"):
            self.assertAlmostEqual(scaled[key], original[key])
