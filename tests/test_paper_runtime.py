"""The clean publication runtime exercises the selected common configuration."""
import json
from pathlib import Path
import unittest
import numpy as np
from DWA.config import DWAConfig, CostWeights, NavigationPolicy, load_config
from DWA.controller import Controller, ScenePrediction
from DWA.scenarios import make_scenario
from RAP.risk_field import RiskConfig
from Trajectory.v2.contract import FUTURE_OFFSETS_S
from Trajectory.v2.dataset import scene_names

ROOT = Path(__file__).resolve().parents[1]

class PaperRuntime(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((ROOT / "configs/paper_navigation.json").read_text())
        self.config = DWAConfig(**self.spec["controller"])
        self.policy = NavigationPolicy(**self.spec["policy"])
        self.weights = CostWeights(**self.spec["weights"])
        self.risk = RiskConfig(**self.spec["risk"])

    def test_default_config_is_final_paper_setting(self):
        c, w = load_config()
        self.assertEqual(c.to_dict(), self.config.to_dict())
        self.assertEqual(w.to_dict(), self.weights.to_dict())
        self.assertEqual((w.goal, w.heading, w.speed, w.risk), (.7, 0., .3, 8.))
        self.assertEqual((self.risk.buffer_base_m, self.risk.buffer_growth_m_per_s, self.risk.mode_temperature), (.5, .05, 1.))
        self.assertFalse(self.policy.guide_enabled)
        self.assertTrue(self.policy.full_rollout_workspace)

    def test_direct_controller_and_risk_defaults_match_selected_configuration(self):
        # The default constructor and the explicit paper config must agree.
        self.assertEqual(CostWeights().to_dict(), self.weights.to_dict())
        self.assertEqual(NavigationPolicy().to_dict(), self.policy.to_dict())
        self.assertEqual(RiskConfig(), self.risk)
        for method in ("original", "current", "top1", "multimodal"):
            c = Controller(method)
            self.assertEqual(c.weights.to_dict(), self.weights.to_dict())
            self.assertEqual(c.policy.to_dict(), self.policy.to_dict())
            self.assertEqual(c.risk_config, self.risk)
            defaults = c.config.to_dict()
            expected = self.config.to_dict()
            self.assertEqual(tuple(defaults.pop("workspace")), tuple(expected.pop("workspace")))
            self.assertEqual(defaults, expected)

    def test_identical_modes_equal_top1_and_multimodal_risk(self):
        # A deliberately synthetic forecast, not a trained-model experiment.
        case = make_scenario("crossing_vehicle", 5000, "confirmation")
        obs = case.observed_snapshots(self.config)[0]
        velocity = (obs.history_scene_xy[:, -1] - obs.history_scene_xy[:, -2]) / .5
        path = obs.current_scene_xy[:, None] + velocity[:, None] * FUTURE_OFFSETS_S[None, :, None]
        paths = np.repeat(path[:, None], 6, axis=1)
        pred = ScenePrediction(obs.time_s, obs.target_ids, paths, np.full((len(obs.target_ids), 6), 1/6), FUTURE_OFFSETS_S)
        state, goal = np.array(case.start), np.array(case.goal)
        def controller(m):
            return Controller(m, self.config, self.weights, self.risk, self.policy)
        top = controller("top1").plan(state, goal, obs, pred)
        multi = controller("multimodal").plan(state, goal, obs, pred)
        np.testing.assert_array_equal(top.feasible_mask, multi.feasible_mask)
        np.testing.assert_allclose(top.candidate_costs["risk"], multi.candidate_costs["risk"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(top.command, multi.command, atol=1e-10, rtol=0)
        self.assertEqual(top.candidate_count, 231)

    def test_training_api_does_not_expose_official_holdout(self):
        with self.assertRaises(ValueError):
            scene_names("official_val_holdout")

if __name__ == "__main__":
    unittest.main()
