import unittest

import numpy as np
import pandas as pd

from wingloads.data import assemble
from wingloads.demo import example_record
from wingloads.features import CHANNELS, features, maneuver_mask


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.trace = example_record(4, n=64)
        self.x = self.trace.drop(columns="moment")

    def test_feature_contract(self):
        direct = features(self.x, engineered=False)
        extra = features(self.x)
        self.assertEqual(list(direct), list(CHANNELS))
        self.assertEqual(extra.shape, (64, 47))
        self.assertTrue(extra.columns.is_unique)
        np.testing.assert_allclose(extra.weight_load, self.x.weight * self.x.normal_load, rtol=1e-6)
        np.testing.assert_allclose(extra.q_aileron_l, self.x.dynamic_pressure * self.x.aileron_l,
                                   rtol=1e-6)
        self.assertAlmostEqual(extra.alpha_mean20.iloc[20], self.x.alpha.iloc[:20].mean(), places=6)
        self.assertTrue(extra.alpha_mean20.iloc[:20].isna().all())
        self.assertAlmostEqual(extra.alpha_lag4.iloc[4], self.x.alpha.iloc[0], places=6)

    def test_future_changes_do_not_change_past_inputs(self):
        changed = self.x.copy()
        changed.iloc[32:] += 10
        pd.testing.assert_frame_equal(features(self.x).iloc[:32], features(changed).iloc[:32])

    def test_new_history_after_gap_and_at_group_boundary(self):
        x = self.x.drop(index=31)
        f = features(x)
        self.assertTrue(f.loc[32:35, "normal_load_lag4"].isna().all())
        self.assertTrue(f.loc[32:51, "normal_load_mean20"].isna().all())
        self.assertTrue(np.isnan(f.loc[32, "alpha_rate"]))
        pair = assemble([("one", self.trace), ("two", self.trace)])
        self.assertTrue(np.isnan(pair.x.iloc[64].alpha_lag4))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            features(self.trace)
        with self.assertRaises(ValueError):
            features(self.x.assign(group=1))
        with self.assertRaises(ValueError):
            features(self.x.iloc[::-1])
        with self.assertRaises(ValueError):
            features(self.x.iloc[[0, 0]])
        with self.assertRaises(ValueError):
            assemble([("same", self.trace), ("same", self.trace)])

    def test_centered_window_stays_within_segment_and_is_never_an_input(self):
        load = pd.Series(np.ones(40))
        load.iloc[[0, 30]] = [1.5, .5]  # Strict threshold.
        load.iloc[15] = 1.6
        np.testing.assert_array_equal(np.flatnonzero(maneuver_mask(load)), np.arange(7, 24))
        self.assertFalse(maneuver_mask(load.drop(index=16))[16:].any())
        current = features(self.x.iloc[:40].assign(normal_load=load)).high_load
        np.testing.assert_array_equal(np.flatnonzero(current), [15])
