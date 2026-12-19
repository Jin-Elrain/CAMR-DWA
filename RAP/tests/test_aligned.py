"""Geometry, multimodal fusion, time coverage and independent risk formulas."""
from dataclasses import replace
import unittest
import numpy as np
from RAP.geometry import footprint_clearance
from RAP.risk_field import RiskField,RiskConfig
from RAP.reference import clearance,risk

def inputs(n=1):
    return dict(current_scene_xy=np.zeros((n,2)),target_ids=np.array([f"t{i}" for i in range(n)]),
                agent_type=np.ones(n,dtype=int),target_size_wlh=np.tile([.6,.6,1.7],(n,1)),
                current_yaw_rad=np.zeros(n),robot_radius_m=.3)

def prediction(n=1):
    return {"trajectories_scene_xy":np.zeros((n,6,12,2)),
            "mode_probabilities":np.full((n,6),1/6),"future_offsets_s":np.arange(1,13)*.5}

class RiskTests(unittest.TestCase):
    def test_rectangle_signed_distance_rotation(self):
        size=[1.8,4.5,1.5]
        self.assertAlmostEqual(float(footprint_clearance([0,0],[0,0],0,0,size,.3)),-1.2)
        self.assertAlmostEqual(float(footprint_clearance([0,2],[0,0],0,0,size,.3)),.8)
        self.assertLess(float(footprint_clearance([0,2],[0,0],np.pi/2,0,size,.3)),0)

    def test_edge_reference_matches_many_poses(self):
        rng=np.random.default_rng(42)
        points=rng.normal(size=(1000,2))*3
        yaw=rng.normal(size=1000)
        for kind in (0,1):
            a=footprint_clearance(points,[.5,.4],yaw,kind,[1.8,4.5,1.5],.3)
            b=clearance(points,[.5,.4],yaw,kind,[1.8,4.5,1.5],.3,.3)
            np.testing.assert_allclose(a,b,atol=1e-12)

    def test_entity_overlap_peak_one(self):
        for method in ("current","top1","multimodal"):
            field=RiskField(prediction(),**inputs(),method=method)
            self.assertAlmostEqual(float(field.query([0,0],1)),1)

    def test_cross_agent_complement_product(self):
        single=RiskField(prediction(),**inputs(),method="current")
        double=RiskField(prediction(2),**inputs(2),method="current")
        r=float(single.query([2,0],1))
        self.assertAlmostEqual(float(double.query([2,0],1)),1-(1-r)**2)
        self.assertLess(float(double.query([2,0],1)),min(1,2*r))

    def test_top1_uses_probability_not_future_label(self):
        pred=prediction()
        pred["trajectories_scene_xy"][0,1]=[10,0]
        pred["mode_probabilities"][0]=[.05,.75,.05,.05,.05,.05]
        field=RiskField(pred,**inputs(),method="top1")
        self.assertGreater(float(field.query([10,0],3)),.99)
        self.assertLess(float(field.query([0,0],3)),.01)

    def test_multimodal_weighted_kernel(self):
        pred=prediction()
        pred["trajectories_scene_xy"][0,1:]=[10,0]
        pred["mode_probabilities"][0]=[.4,.12,.12,.12,.12,.12]
        r=float(RiskField(pred,**inputs()).query([0,0],3))
        self.assertAlmostEqual(r,.4,places=8)

    def test_t0_identical_and_current_no_predictor(self):
        pred=prediction()
        pred["trajectories_scene_xy"][0]=[5,0]
        points=np.array([[0,0],[2,0],[4,1]])
        current=RiskField.from_current_observations(**inputs())
        for method in ("top1","multimodal"):
            np.testing.assert_allclose(RiskField(pred,**inputs(),method=method).query(points,0),current.query(points,0),atol=1e-12)

    def test_integral_and_mean_are_separate(self):
        field=RiskField.from_current_observations(**inputs())
        scores=field.score_trajectories(np.zeros((1,31,2)),np.arange(31)*.1)
        self.assertAlmostEqual(scores["integrated_risk_s"][0],3)
        self.assertAlmostEqual(scores["mean_risk"][0],1)

    def test_query_age_and_coverage(self):
        pred=prediction()
        pred["trajectories_scene_xy"][0,:,:,0]=pred["future_offsets_s"]
        field=RiskField(pred,**inputs(),generated_at_s=1,query_time_s=1.4)
        self.assertAlmostEqual(float(field.query([1.4,0],1)),1)
        short={**pred,"trajectories_scene_xy":pred["trajectories_scene_xy"][:,:,:6],
               "future_offsets_s":pred["future_offsets_s"][:6]}
        with self.assertRaises(ValueError): RiskField(short,**inputs(),generated_at_s=1,query_time_s=1.4)

    def test_query_broadcast_bounds_and_empty(self):
        field=RiskField(prediction(),**inputs())
        self.assertEqual(field.query(np.zeros((3,4,2)),np.arange(4)*.5).shape,(3,4))
        with self.assertRaises(ValueError): field.query([0,0],-1)
        with self.assertRaises(ValueError): field.query([0,0],3.1)
        self.assertEqual(float(RiskField(prediction(0),**inputs(0)).query([0,0],1)),0)

    def test_independent_risk_all_methods(self):
        rng=np.random.default_rng(8)
        pred=prediction(2)
        pred["trajectories_scene_xy"]=rng.normal(size=(2,6,12,2))
        metadata=inputs(2)
        metadata["agent_type"]=np.array([0,1])
        metadata["target_size_wlh"][0]=[1.8,4.5,1.5]
        metadata["current_yaw_rad"][0]=.8
        points=rng.normal(size=(4,31,2))*2
        times=np.arange(31)*.1
        for method in ("current","top1","multimodal"):
            actual=RiskField(pred,**metadata,method=method).query(points,times)
            expected=risk(points,times,pred,metadata["current_scene_xy"],metadata["current_yaw_rad"],
                          metadata["agent_type"],metadata["target_size_wlh"],.3,RiskConfig(),method)
            np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_invalid_probabilities_and_geometry(self):
        pred=prediction()
        pred["mode_probabilities"][0,0]=.5
        with self.assertRaises(ValueError): RiskField(pred,**inputs())
        with self.assertRaises(ValueError): RiskConfig(buffer_growth_m_per_s=-1)

if __name__=="__main__":
    unittest.main()
