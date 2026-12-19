"""Independent sorted-grid reference, edge handling and no-label mode choice."""
from dataclasses import replace
import unittest

import numpy as np

from RAP.density_metrics import DensityConfig, evaluate_density, score_maps, summarize
from RAP.evaluate_density import method_forecasts


class DensityTests(unittest.TestCase):
    def setUp(self):
        self.config = DensityConfig(grid_min_m=-2, grid_max_m=2, resolution_m=1,
                                    area_search_max=1, batch_positions=3)

    def test_hdr_and_rank_match_full_stable_sort_including_ties(self):
        rng = np.random.default_rng(7)
        maps = rng.integers(0, 5, (33, 4, 4)).astype(float)
        maps[0] = 0
        truth = rng.uniform(-2.5, 2.5, (33, 2))
        actual = score_maps(maps, truth, self.config)
        for i, point in enumerate(truth):
            if (point < -2).any() or (point >= 2).any() or maps[i].sum() == 0:
                self.assertFalse(actual["hdr_hit"][i].any())
                self.assertEqual(actual["rank"][i], 17)
                continue
            col, row = np.floor(point+2).astype(int)
            flat = maps[i].ravel()
            index = row*4+col
            order = np.argsort(-flat, kind="stable")
            positive = flat[index] > 0
            rank = int(np.flatnonzero(order == index)[0])+1
            self.assertEqual(actual["rank"][i], rank if positive else 17)
            mass = np.cumsum(flat[order])/flat.sum()
            for j, q in enumerate((.05, .1, .2)):
                end = np.searchsorted(mass, q)
                self.assertEqual(actual["hdr_hit"][i, j], positive and index in order[:end+1])

    def test_gaussian_density_normalization_nll_and_outside_mass(self):
        config = DensityConfig(grid_min_m=-5, grid_max_m=5, resolution_m=.1)
        paths = np.zeros((1, 1, 1, 2))
        result = evaluate_density(paths, np.ones((1, 1)), np.zeros((1, 1, 2)), [.5], config)
        sigma = 1.05
        expected = np.log(2*np.pi*sigma**2)+(.05**2+.05**2)/(2*sigma**2)
        self.assertAlmostEqual(result["nll"][0, 0], expected, places=12)
        self.assertAlmostEqual(result["grid_mass_quadrature"][0, 0], 1, places=5)
        self.assertLess(result["outside_mass"][0, 0], 1e-5)

    def test_outside_gt_retained_floor_penalty_and_area_unreached(self):
        paths = np.zeros((1, 1, 2, 2))
        truth = np.array([[[-2, -2], [2, 0]]], float)
        result = evaluate_density(paths, np.ones((1, 1)), truth, [.5, 1.], self.config)
        summary = summarize(result, self.config)
        self.assertEqual(summary["num_positions"], 2)
        self.assertEqual(summary["gt_out_of_grid_count"], 1)
        self.assertAlmostEqual(result["nll"][0, 1], -np.log(1e-12))
        self.assertIsNone(summary["area_at_95_recall"])
        self.assertEqual(summary["recall_at_reported_or_max_area"], .5)

    def test_area_uses_ceil_cell_count_and_reports_physical_area(self):
        maps = np.arange(16, 0, -1, dtype=float).reshape(1, 4, 4)
        scores = score_maps(maps, np.array([[-1.5, -1.5]]), self.config)
        scores["outside_mass"] = np.zeros(1)
        value = summarize(scores, self.config)
        self.assertEqual(value["area_at_95_recall"], .001)
        self.assertEqual(value["area_at_95_recall_m2"], 1.)

    def test_multimodal_weights_and_batch_size_do_not_change_results(self):
        paths = np.array([[[[0, 0], [1, 0]], [[2, 1], [-1, 2]]]], float)
        truth = np.zeros((1, 2, 2))
        p = np.array([[.8, .2]])
        a = evaluate_density(paths, p, truth, [.5, 1.], self.config)
        b = evaluate_density(paths, p, truth, [.5, 1.], replace(self.config, batch_positions=1))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        # Independently calculate mixture density at the GT cell centre.
        means = paths[0, :, 0]
        expected = sum(w*np.exp(-np.sum((np.array([.5, .5])-mu)**2)/(2*1.05**2))
                       /(2*np.pi*1.05**2) for w, mu in zip(p[0], means))
        self.assertAlmostEqual(a["nll"][0, 0], -np.log(expected), places=12)

    def test_decimal_area_boundary_does_not_add_a_spurious_cell(self):
        config = DensityConfig()
        scores = {"hdr_hit": np.ones((1, 3), bool), "rank": np.array([180]),
                  "nll": np.zeros(1), "gt_in_grid": np.ones(1, bool),
                  "outside_mass": np.zeros(1), "grid_mass_quadrature": np.ones(1)}
        value = summarize(scores, config)
        self.assertAlmostEqual(value["area_at_95_recall"], .018)
        self.assertEqual(value["area_at_95_recall_m2"], 45.)

    def test_mode_choice_uses_probability_and_cv_uses_history_only(self):
        history = np.zeros((1, 7, 2))
        history[0, :, 0] = np.arange(-6, 1)*.5*2
        data = {"trajectories_xy": np.arange(120).reshape(1, 6, 10, 2),
                "mode_probabilities": np.array([[.01, .01, .01, .95, .01, .01]])}
        methods = method_forecasts(data, history, 1)
        np.testing.assert_array_equal(methods["top1"][0][0, 0], data["trajectories_xy"][0, 3])
        np.testing.assert_allclose(methods["cv"][0][0, 0, :, 0], np.arange(1, 11))
        self.assertEqual(methods["top1"][1][0, 0], 1)

    def test_bad_probability_and_config_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_density(np.zeros((1, 1, 1, 2)), [[.5]], np.zeros((1, 1, 2)), [.5], self.config)
        with self.assertRaises(ValueError):
            replace(self.config, resolution_m=.3)


if __name__ == "__main__":
    unittest.main()
