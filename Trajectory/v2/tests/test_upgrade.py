import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

from Trajectory.v2.contract import (PROJECT_ROOT, FRAME, MODEL_VERSION, FUTURE_OFFSETS_S, HISTORY_OFFSETS_S,
                                    scene_to_agent, agent_to_scene, state_features, observation_inputs, scene_predictions)
from Trajectory.v2.models import SingleTrajectoryTransformer, MultiTrajectoryTransformer, InteractionTransformer, RecurrentPredictor
from Trajectory.v2.metrics import multimodal_loss, evaluate, selection_key
from Trajectory.v2.dataset import balanced_sampler, TrajectoryDataset
from Trajectory.v2.experiment import grid
from Trajectory.v2.training import default_config, cv_predict
from Trajectory.v2.prepare import materialize_scene, target_reason
from Trajectory.data.prepare_v1 import SceneView
from DWA.controller import Observations
from DWA.prediction import model_inputs, Predictor, HistoryBuffer
from RAP.archive import load_prediction_archive, field_for_snapshot


def inputs_fixture(n=3):
    history=np.zeros((n,7,2),np.float64)
    history[:,:,0]=np.arange(n)[:,None]*10+HISTORY_OFFSETS_S[None]
    history[:,:,1]=np.arange(n)[:,None]
    return observation_inputs(history,history[:,-1],np.arange(n)*.3,np.arange(n)%2,[f"a{i}" for i in range(n)])


def tensor_inputs(inputs):
    return {key:torch.as_tensor(value) for key,value in inputs.items()}


def output_fixture(paths):
    b,k=paths.shape[:2]
    return {"trajectories_xy":paths,"mode_logits":np.zeros((b,k),np.float32),"mode_probabilities":np.full((b,k),1/k,np.float32)}


class GeometryTests(unittest.TestCase):
    def test_heading_y_forward_and_batched_round_trip(self):
        np.testing.assert_allclose(scene_to_agent(np.array([[4.,2.]]),[3.,2.],0),[[0.,1.]],atol=1e-12)
        rng=np.random.default_rng(3)
        origins=rng.normal(size=(4,2)); yaw=np.array([0.,np.pi/2,-np.pi/2,.72])
        for shape in ((4,7,2),(4,6,10,2),(4,8,7,2)):
            points=rng.normal(size=shape)
            np.testing.assert_allclose(agent_to_scene(scene_to_agent(points,origins,yaw),origins,yaw),points,atol=1e-12)

    def test_global_rotation_and_translation_invariance(self):
        history=np.random.default_rng(1).normal(size=(3,7,2)); origin=history[:,-1]; yaw=np.array([.1,.8,-1.])
        theta=.63; rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        shift=np.array([9.,-3.])
        first=observation_inputs(history,origin,yaw,[0,1,0],["a","b","c"])
        second=observation_inputs(history@rotation.T+shift,origin@rotation.T+shift,yaw+theta,[0,1,0],["a","b","c"])
        for key in ("target_history_features","neighbor_history_features"):
            np.testing.assert_allclose(first[key],second[key],atol=2e-6)

    def test_displacements_first_point_and_stationary_direction(self):
        xy=np.zeros((7,2),np.float32); xy[:,0]=np.arange(7)*2
        features=state_features(xy)
        np.testing.assert_array_equal(features[:,2:4],np.tile([2,0],(7,1)))
        np.testing.assert_array_equal(features[:,4:6],np.tile([1,0],(7,1)))
        tiny=xy*1e-5
        self.assertFalse(state_features(tiny)[:,4:].any())
        self.assertFalse(state_features(np.zeros((7,2)))[:,2:].any())

    def test_nearest_eight_with_50m_radius_and_incomplete_exclusion(self):
        history=np.zeros((12,7,2)); history[:,:,0]=np.arange(12)[:,None]*5
        ids=np.array([f"a{i:02d}" for i in range(12)])
        history[1]=np.nan
        inputs=observation_inputs(history,history[:,-1],np.zeros(12),np.zeros(12,int),ids)
        self.assertEqual(inputs["neighbor_mask"][0].sum(),8)
        np.testing.assert_allclose(inputs["neighbor_history_xy"][0,:,-1,1],np.arange(2,10)*5)
        boundary=np.zeros((3,7,2)); boundary[1,:,0]=50; boundary[2,:,0]=50.001
        within=observation_inputs(boundary,boundary[:,-1],[0,0,0],[0,0,0],["target","edge","beyond"])
        self.assertEqual(within["neighbor_mask"][0].sum(),1)
        tie=np.zeros((3,7,2)); tie[1,:,0]=1; tie[2,:,0]=-1
        chosen=observation_inputs(tie,tie[:,-1],[0,0,0],[0,0,1],["target","z","a"])
        np.testing.assert_array_equal(chosen["neighbor_type"][0,:2],[1,0])

    def test_history_buffer_rejects_gaps_and_never_interpolates(self):
        buffer=HistoryBuffer(np.array(["p"]),np.array([1]),np.ones((1,3)))
        for t in np.arange(0,3.01,.5):
            buffer.append(float(t),[[t,0]],[.1])
        np.testing.assert_allclose(buffer.snapshot().history_scene_xy[0,:,0],np.arange(0,3.01,.5))
        missing=HistoryBuffer(np.array(["p"]),np.array([1]),np.ones((1,3)))
        for t in (0.,1.,1.5,2.,2.5,3.):
            missing.append(t,[[t,0]],[0])
        with self.assertRaisesRegex(ValueError,"not interpolated"):
            missing.snapshot()


class ModelAndMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_networks_shape_gradients_padding_and_save_reload(self):
        inputs=tensor_inputs(inputs_fixture())
        for model in (SingleTrajectoryTransformer(width=32,heads=4,feedforward=128,temporal_layers=1,agent_layers=1,dropout=0.),
                      MultiTrajectoryTransformer(width=32,heads=4,feedforward=128,temporal_layers=1,agent_layers=1,dropout=0.),
                      RecurrentPredictor("GRU",hidden_size=16,dropout=0.),RecurrentPredictor("LSTM",hidden_size=16,dropout=0.)):
            model.eval(); output=model(inputs)
            paths=output["trajectories_xy"] if isinstance(output,dict) else output
            self.assertEqual(paths.shape,(3,6,10,2) if isinstance(output,dict) else (3,10,2))
            self.assertTrue(torch.isfinite(paths).all())
            paths.square().mean().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()))
            perturbed={key:value.clone() for key,value in inputs.items()}
            perturbed["neighbor_history_features"][~inputs["neighbor_mask"]]=float("nan")
            perturbed["neighbor_type"][~inputs["neighbor_mask"]]=999
            other=model(perturbed)
            torch.testing.assert_close(paths,other["trajectories_xy"] if isinstance(other,dict) else other)
            with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as tmp:
                path=Path(tmp)/"state.pt"; torch.save(model.state_dict(),path)
                model.load_state_dict(torch.load(path,weights_only=True)); replay=model(inputs)
                torch.testing.assert_close(paths,replay["trajectories_xy"] if isinstance(replay,dict) else replay)

    def test_no_neighbors_and_k1_metrics_equivalence(self):
        inputs=tensor_inputs(inputs_fixture(1))
        single=SingleTrajectoryTransformer(width=32,heads=4,feedforward=128,temporal_layers=1,agent_layers=1,dropout=0.)
        self.assertTrue(torch.isfinite(single(inputs)).all())
        future=np.zeros((2,10,2)); history=np.zeros((2,7,2)); kinds=np.array([0,1])
        prediction=np.ones_like(future)
        scalar=evaluate(prediction,future,history,kinds)
        multimode=evaluate(output_fixture(prediction[:,None]),future,history,kinds)
        self.assertEqual(scalar,multimode)

    def test_ade_match_differs_from_fde_and_only_winner_gets_regression(self):
        paths=torch.full((2,6,10,2),10.)
        paths[:,0]=0; paths[:,0,-1,0]=5
        paths[:,1]=0; paths[:,1,:,0]=1
        paths.requires_grad_(); logits=torch.zeros(2,6,requires_grad=True)
        loss=multimodal_loss({"trajectories_xy":paths,"mode_logits":logits},torch.zeros(2,10,2),.5)
        torch.testing.assert_close(loss["winner"],torch.zeros(2,dtype=torch.long))
        loss["loss"].backward()
        self.assertGreater(float(paths.grad[:,0].abs().sum()),0)
        self.assertEqual(float(paths.grad[:,1:].abs().sum()),0)
        self.assertGreater(float(logits.grad.abs().sum()),0)
        ties=torch.zeros(2,6,10,2)
        self.assertTrue((multimodal_loss({"trajectories_xy":ties,"mode_logits":logits.detach()},torch.zeros(2,10,2),.5)["winner"]==0).all())

    def test_miss_quantifiers_whole_candidate_and_strict_two_meter_boundary(self):
        paths=np.zeros((2,6,10,2),np.float32)
        for k in range(6):
            paths[:,k,k,0]=3
        future=np.zeros((2,10,2)); history=np.zeros((2,7,2)); kinds=np.array([0,1])
        m=evaluate(output_fixture(paths),future,history,kinds)["all"]
        self.assertEqual(m["endpoint_miss_rate_2_6"],0)
        self.assertEqual(m["path_miss_rate_2_6"],1)
        self.assertAlmostEqual(m["minade_6_m"],.3)
        paths[:,:,-1,0]=2
        self.assertEqual(evaluate(output_fixture(paths),future,history,kinds)["all"]["endpoint_miss_rate_2_6"],0)
        paths[:,:,-1,0]=2.001
        self.assertEqual(evaluate(output_fixture(paths),future,history,kinds)["all"]["endpoint_miss_rate_2_6"],1)

    def test_top1_uses_probability_and_minima_are_independent(self):
        paths=np.full((2,6,10,2),10.,np.float32)
        paths[:,0]=0; paths[:,0,-1,0]=5
        paths[:,1]=0; paths[:,1,:,0]=1
        output=output_fixture(paths); output["mode_logits"][:,1]=10
        e=np.exp(output["mode_logits"]-output["mode_logits"].max(1,keepdims=True))
        output["mode_probabilities"]=e/e.sum(1,keepdims=True)
        m=evaluate(output,np.zeros((2,10,2)),np.zeros((2,7,2)),np.array([0,1]))["all"]
        self.assertEqual(m["top1_ade_m"],1)
        self.assertAlmostEqual(m["minade_6_m"],.5)
        self.assertEqual(m["minfde_6_m"],1)

    def test_balance_and_shared_search_grid(self):
        kinds=np.array([0]*9000+[1]*1000)
        sampler=balanced_sampler(kinds,7)
        sampled=kinds[list(sampler)]
        self.assertEqual(len(sampled),len(kinds))
        self.assertLess(abs(sampled.mean()-.5),.03)
        single,multi=grid("transformer_single"),grid("transformer_multi")
        self.assertEqual((len(single),len(multi)),(9,27))
        shape=lambda c:(c["width"],c["heads"],c["temporal_layers"],c["agent_layers"],c["feedforward"])
        self.assertEqual({shape(c) for c in single},{shape(c) for c in multi})

    def test_cv_uses_all_seven_positions(self):
        history=np.zeros((1,7,2)); history[0,:,1]=HISTORY_OFFSETS_S*2
        np.testing.assert_allclose(cv_predict(history)[0,:,1],FUTURE_OFFSETS_S*2)


class IntegrationTests(unittest.TestCase):
    def test_materialization_excludes_missing_neighbors_and_invalid_target_yaw(self):
        categories={"target":"vehicle.car","far":"human.pedestrian.adult","missing":"vehicle.car"}
        samples=[{"timestamp":i*500000,"token":f"s{i}"} for i in range(17)]
        annotations=[]
        for i in range(17):
            row={"target":{"translation":[i,0,0],"size":[2,4,1],"rotation":[1,0,0,0]},
                 "far":{"translation":[40,0,0],"size":[.6,.6,1.7],"rotation":[1,0,0,0]}}
            if i!=2:
                row["missing"]={"translation":[1,0,0],"size":[2,4,1],"rotation":[1,0,0,0]}
            annotations.append(row)
        view=SceneView("fixture","location",samples,annotations,[True]*17)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as tmp:
            path=Path(tmp)/"scene.npz"; materialize_scene(view,categories,path)
            with np.load(path,allow_pickle=False) as a:
                row=int(np.flatnonzero(a["instance_token"]=="target")[0])
                self.assertEqual(a["neighbor_instance_token"][row,0],"far")
                self.assertEqual(a["neighbor_mask"][row].sum(),1)
                self.assertEqual(a["target_history_features"].shape[1:],(7,6))
                hist=np.stack((a["target_history_scene_xy"][row],a["neighbor_history_scene_xy"][row,0]))
                obs=Observations(3.,np.array(["target","far"]),np.array([0,1]),np.ones((2,3)),np.zeros(2),hist,HISTORY_OFFSETS_S)
                online=model_inputs(obs)
                for field in ("target_history_features","neighbor_history_features","neighbor_mask","neighbor_type"):
                    np.testing.assert_array_equal(online[field][0],a[field][row])
        annotations[6]["target"]["rotation"]=[float("nan")]*4
        self.assertEqual(target_reason(view,6,"target"),"invalid_current_yaw")

    def test_actual_mini_offline_online_parity_and_label_isolation(self):
        dataset=TrajectoryDataset("mini")
        self.assertFalse(any("future" in field for field in dataset.inputs))
        for i in (0,len(dataset)//2,len(dataset)-1):
            mask=dataset.inputs["neighbor_mask"][i]
            # Reconstruct scene coordinates from the exact chosen observed histories.
            origin=dataset.metadata["origin_scene_xy"][i]; yaw=dataset.metadata["current_yaw_rad"][i]
            local=np.concatenate((dataset.inputs["target_history_xy"][i,None],dataset.inputs["neighbor_history_xy"][i,mask]))
            history=agent_to_scene(local,origin,yaw)
            n=len(history); ids=np.array([f"id{j}" for j in range(n)])
            kinds=np.r_[dataset.inputs["agent_type"][i],dataset.inputs["neighbor_type"][i,mask]]
            obs=Observations(0.,ids,kinds,np.ones((n,3)),np.r_[yaw,np.zeros(n-1)],history,HISTORY_OFFSETS_S)
            online=model_inputs(obs)
            np.testing.assert_allclose(online["target_history_features"][0],dataset.inputs["target_history_features"][i],atol=1e-5)
            np.testing.assert_allclose(online["neighbor_history_features"][0],dataset.inputs["neighbor_history_features"][i],atol=1e-5)

    def test_archive_to_risk_rotation_without_decompressing_truth(self):
        paths=np.zeros((1,6,10,2)); paths[:,:,:,1]=2
        output=output_fixture(paths); origin=np.array([[3.,4.]]); yaw=np.array([np.pi/2])
        scene=scene_predictions(output,origin,yaw)
        np.testing.assert_allclose(scene["trajectories_scene_xy"][0,0,0],[3,6],atol=1e-12)
        fields={**output,"origin_scene_xy":origin,"current_yaw_rad":yaw,"coordinate_frame":np.asarray(FRAME),
                "schema_version":np.asarray(2),"model_version":np.asarray(MODEL_VERSION),"checkpoint_sha256":np.asarray("a"*64),
                "timestamp_us":np.array([1]),"target_size_wlh":np.array([[.6,.6,1.7]]),"original_category":np.array(["human.pedestrian.adult"]),
                "sample_id":np.array(["instance_sample"]),"instance_token":np.array(["instance"]),"sample_token":np.array(["sample"]),
                "scene_name":np.array(["scene"]),"agent_type":np.array([1]),"future_offsets_s":FUTURE_OFFSETS_S,
                "ground_truth_xy":np.array([object()],dtype=object)}
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as tmp:
            path=Path(tmp)/"prediction.npz"; np.savez_compressed(path,**fields)
            archive=load_prediction_archive(path)
            self.assertNotIn("ground_truth_xy",archive)
            field=field_for_snapshot(archive,np.array([0]),robot_radius_m=.3,method="multimodal")
            self.assertAlmostEqual(float(field.query(np.array([[3.,6.]]),np.array([.5]))[0]),1.)

    def test_missing_formal_selection_does_not_fall_back(self):
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as tmp:
            with self.assertRaisesRegex(FileNotFoundError,"不会自动加载旧权重"):
                Predictor(selection_path=Path(tmp)/"absent.json",device="cpu")

    def test_formal_cpu_guards_before_dataset_access(self):
        from Trajectory.v2.training import run
        from Trajectory.v2.experiment import run_experiment
        with patch("torch.cuda.is_available", return_value=False), patch("Trajectory.v2.training.TrajectoryDataset") as loader:
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                run("transformer_multi")
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                run_experiment()
            loader.assert_not_called()


if __name__=="__main__":
    unittest.main()
