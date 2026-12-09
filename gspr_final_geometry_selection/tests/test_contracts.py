"""CPU synthetic acceptance of the experiment operators and independent contracts."""
from collections import Counter
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from gspr_observation_guided_center_reconstruction.targets import anchor_targets, traceable_slots
from gspr_final_geometry_selection.adapter import Adapter, POLICY, register, tensor_hashes
from gspr_final_geometry_selection.analyze import decide
from gspr_final_geometry_selection.common import HERE, REPO, read
from gspr_final_geometry_selection.geometry_losses import partition, supervision
from gspr_final_geometry_selection.official_baseline_train import OfficialRuntime, choose_earliest
from gspr_final_geometry_selection.scheduler import Supervisor, parse_cards


CFG = dict(height=2,width=3,stride=2,origin_xy=[0.,0.],step_xy=[1.,1.],offset_m=3.,
           foreground_prior=0.05, initial_gain=0.25, seed=20261017, geometry_seed_offset=137)


class Stub(nn.Module):
    def __init__(self):
        super().__init__()
        self.scatter = SimpleNamespace(ny=4,nx=6,num_bev_features=64)
        self.shared = nn.Linear(3,4)


class ScopeTests(unittest.TestCase):
    def test_explicit_flags_and_shared_head_initialization(self):
        expected={j:{"scope":s,"feedback":f} for j,(s,f) in POLICY.items()}
        self.assertEqual(expected,read(HERE/"config.json")["match"])
        initial={}
        for job in POLICY:
            model=Stub()
            shared=tensor_hashes(model)
            before=torch.get_rng_state().clone()
            register(model,job,CFG,CFG)
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            self.assertEqual(shared,tensor_hashes(model))
            self.assertEqual(hasattr(model,"og_feedback"),job!="J2")
            self.assertFalse(hasattr(model.og_vote,"project"))
            self.assertFalse(hasattr(model.og_vote,"refine"))
            initial[job] = (tensor_hashes(model,"og_vote."),tensor_hashes(model,"og_feedback."))
        self.assertEqual(initial["J2"][0],initial["J3"][0])
        self.assertEqual(initial["J3"],initial["J4"])

    def collect(self,job,scope,active,x,lengths):
        torch.manual_seed(42)
        model=Stub()
        register(model,job,CFG,CFG)
        capture=Adapter(model,CFG,torch.ones(1,dtype=torch.bool),geometry_scope=scope,feedback_enabled=active)
        capture.voxels={"voxel_coords":None}
        capture.point=None
        record=torch.tensor(lengths)
        with patch("gspr_final_geometry_selection.adapter.evidence_grid",
                   return_value=torch.ones(len(x),4,2,3)):
            capture.mix(None,(x,record),None)
        return capture,model

    def test_mixed_single_and_multi_scene_and_feedback_off(self):
        x=torch.Generator().manual_seed(61)
        data=torch.randn(4,64,2,3,generator=x)
        j2,_=self.collect("J2","all",False,data,[1,3])
        j3,_=self.collect("J3","all",True,data,[1,3])
        j4,_=self.collect("J4","ego",True,data,[1,3])
        self.assertEqual([len(s["vote"]["logits"]) for s in j2.scenes],[1,3])
        self.assertEqual([len(s["vote"]["logits"]) for s in j3.scenes],[1,3])
        self.assertEqual([len(s["vote"]["logits"]) for s in j4.scenes],[1,1])
        self.assertIsNone(j2.inject(None,(data,)))
        xyz,=j3.inject(None,(data,))
        self.assertTrue(torch.equal(xyz,j4.inject(None,(data,))[0]))
        self.assertTrue(torch.equal(xyz[[0,2,3]],data[[0,2,3]]))
        self.assertGreater(float((xyz[1]-data[1]).abs().sum()),0)
        off,_=self.collect("J3",None,False,data,[1,3])
        no_geometry,_=self.collect("J3",None,True,data,[1,3])
        self.assertIsNone(off.inject(None,(data,)))
        self.assertTrue(torch.equal(no_geometry.inject(None,(data,))[0],xyz))
        self.assertTrue(all("vote" not in r for r in no_geometry.scenes))

    def test_swapping_peers_preserves_labels_and_feedback(self):
        data=torch.randn(3,64,2,3)
        source,_=self.collect("J3","all",True,data,[3])
        swapped,_=self.collect("J3","all",True,data[[0,2,1]],[3])
        torch.testing.assert_close(source.scenes[0]["out"],swapped.scenes[0]["out"])
        torch.testing.assert_close(source.scenes[0]["vote"]["logits"][[0,2,1]],swapped.scenes[0]["vote"]["logits"])

    def test_auxiliary_reads_pre_feedback_and_has_no_feedback_gradient(self):
        inputs=torch.randn(3,64,2,3,requires_grad=True)
        cap,model=self.collect("J3","all",True,inputs,[3])
        loss=cap.scenes[0]["vote"]["logits"].square().mean()
        fb=tuple(model.og_feedback.parameters())
        self.assertTrue(all(g is None for g in torch.autograd.grad(loss,fb,allow_unused=True,retain_graph=True)))
        live=torch.autograd.grad(cap.scenes[0]["out"].square().sum(),fb,allow_unused=True)
        self.assertTrue(all(g is not None and g.abs().sum()>0 for g in live))


def view(labels,preds,boxes,name):
    n=len(labels)
    logits=torch.zeros(n,1,2,3,requires_grad=True)
    off=torch.zeros(n,2,2,3)
    for i,coords in enumerate(preds):
        off[i,0,0,:len(coords)]=torch.tensor(coords)
    off.requires_grad_()
    side=dict(rosters=[str(i) for i in range(n)],conditions=["fog"]*n,ids=[name]*len(boxes),
              boxes=np.asarray(boxes,dtype=float).reshape(-1,7),
              student=[dict(owner=np.asarray(y,dtype=int),cell=np.arange(len(y)),added_only=np.zeros(len(y),bool),fallback=False) for y in labels])
    return dict(source=torch.zeros(n,64,2,3),out=logits.sum(),vote=dict(logits=logits,offsets=off)),side


class LossTests(unittest.TestCase):
    def test_focal_global_valid_anchor_mean(self):
        g,s=view([[0,-1,-2],[-1,-1]],[[0,0,0],[0,0]],[[.5,.5,0,2,1,2,0]],"target")
        v,stats=supervision([g],[s],CFG,"all")
        expected=.25*float(torch.log(torch.tensor(2.0)))*((.25+3*.75)/4)
        self.assertAlmostEqual(float(v["foreground"]),expected,places=7)
        self.assertEqual((stats["fg_positive"],stats["fg_negative"],stats["anchors_ignored"]),(1,3,1))

    def test_target_balanced_cross_vehicle_and_distinct_scenes(self):
        box=[[.5,.5,0,2,1,2,0]]
        a,sa=view([[0,0],[0]],[[0,2],[3]],box,"same-id")
        b,sb=view([[0]],[[1.5]],box,"same-id")
        val,_=supervision([a,b],[sa,sb],CFG,"all")
        # A has three anchors at errors 0, 3 and 3 m; B has one at 1.5 m.
        self.assertAlmostEqual(float(val["offset"]),(.5/3+.0625)/2,places=7)
        self.assertAlmostEqual(float(partition([a,b],[sa,sb],CFG,"peer")["offset"]),.25,places=7)

    def test_no_positives_and_all_ignored(self):
        a,s=view([[-1,-1]],[[0,0]],[],"absent")
        values,_=supervision([a],[s],CFG,"ego")
        self.assertEqual(float(values["offset"]),0)
        self.assertGreater(float(values["foreground"]),0)
        s["student"][0]["owner"][:]=-2
        values,_=supervision([a],[s],CFG,"ego")
        self.assertEqual(float(values["foreground"]),0)
        self.assertEqual(float(values["offset"]),0)

    def test_native_fallback_ambiguity_and_noise(self):
        x=np.array([[0.5,0.5,0.,0.4]],np.float32)
        features=dict(voxel_features=x.reshape(1,1,4),voxel_coords=np.array([[0,0,0]]),
                      voxel_num_points=np.array([1]))
        box=np.array([[.5,.5,0,2,1,2,0]])
        self.assertTrue(traceable_slots(features,x).all())
        self.assertFalse(traceable_slots(features,np.repeat(x,2,axis=0)).any())
        self.assertFalse(traceable_slots(features,x,True).any())
        for labels, rectangles, exclude, fallback, expected in (
            ([[0]],box,[],False,-1),([[1]],box,[],False,0),([[-1]],box,[],False,-2),
            ([[1]],np.repeat(box,2,axis=0),[],False,-2),([[1]],box,box,False,-2),
            ([[1]],box,[],True,-2),
        ):
            result=anchor_targets(features,np.asarray(labels),rectangles,exclude,CFG,fallback)
            self.assertEqual(result["owner"].tolist(),[expected])

    def test_unreachable_offset_excluded(self):
        a,s=view([[0]],[[0]],[[4.0,.5,0,2,1,2,0]],"target")
        val,counts=supervision([a],[s],CFG,"ego")
        self.assertEqual(float(val["offset"]),0)
        self.assertEqual(counts["out_of_range"],1)


class BaselineTests(unittest.TestCase):
    def test_official_20_epoch_contract(self):
        c=read(HERE/"FINAL_20E_COMMON_CONTRACT.json")
        self.assertEqual((c["train_frames"]//c["batch_size"],c["epochs"]*c["steps_per_epoch"]),(1010,20200))
        self.assertEqual((c["workers"],c["prefetch_factor"]),(16,4))
        self.assertEqual(c["scheduler"]["milestones"],[10,15])
        self.assertEqual(Counter(c["draw_order"]),{"clean":3,"fog":2,"snow":2})
        self.assertEqual(choose_earliest([dict(epoch=20,clean_O_AP70=.7),dict(epoch=7,clean_O_AP70=.7)])["epoch"],7)

    def test_bare_factory_uses_official_model(self):
        import yaml
        upstream=REPO/"v2xr_official_repro/upstream"
        yaml_path=upstream/"opencood/hypes_yaml/V2X-R/LiDAR/V2XR_attfuse.yaml"
        cfg=yaml.safe_load(yaml_path.read_text(encoding="utf8"))
        cfg["model"]["args"]["point_pillar_scatter"]["grid_size"]=[704,200,1]
        sys.path.insert(0,str(upstream))
        try:
            from opencood.models.point_pillar_intermediate import PointPillarIntermediate
            model=OfficialRuntime.make(SimpleNamespace(train_hypes=cfg))
        finally:
            sys.path.pop(0)
        self.assertIs(type(model),PointPillarIntermediate)
        self.assertEqual(len(model.backbone.fuse_modules),3)
        self.assertFalse(any(k.startswith(("gspr.","og_")) for k in model.state_dict()))

    def test_actual_historical_t2_draw_has_no_fallback(self):
        sys.path.insert(0,str(REPO/"gspr_e01"))
        try:
            from gspr_e01.adapters import retrieve_tree, select_path
        finally:
            sys.path.pop(0)
        src=REPO/"v2xr_official_repro/upstream/opencood/data_utils/datasets/opv2v/basedataset.py"
        self.assertTrue(retrieve_tree(src.read_text(encoding="utf8")).body)
        p="test_scene/123/frame.pcd"
        actual=[select_path(p,i,"T2") for i in range(7)]
        self.assertEqual(actual,[p.replace(".pcd","_fog_0.060.pcd")]*2+
                         [p.replace(".pcd","_snow_2.5_2.0.pcd")]*2+[p]*3)
        with self.assertRaises(ValueError):
            select_path(p,7,"T2")

    def test_scheduler_defaults_and_bad_card_lists(self):
        self.assertEqual(parse_cards("4,5,6,7"),{"J2":4,"J3":5,"J4":6,"J0":7})
        self.assertEqual(parse_cards("7,6,5,4")["J2"],7)
        for v in ("4,5,6","4,5,5,7","-1,4,5,6"):
            with self.assertRaises(ValueError):
                parse_cards(v)

    def test_no_unjustified_model_upgrade(self):
        from gspr_final_geometry_selection.analyze import PAIRS
        contrast={w:{k:dict(pooled_pp=0.,net_fp=0,positive_scenes=0) for k in PAIRS} for w in ("clean","fog","snow")}
        self.assertEqual(decide(contrast,read(HERE/"config.json"))["recommended"],"R4")
        contrast["snow"]["J2-R4"]=dict(pooled_pp=.7,net_fp=-7,positive_scenes=5)
        self.assertEqual(decide(contrast,read(HERE/"config.json"))["recommended"],"J2")

    def test_failed_baseline_does_not_gate_matched_chain(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            ctl = Supervisor(Path(tmp),False)
            with patch.object(ctl,"launch",side_effect=lambda phase,job,*_: 1 if job=="J0" else 0) as call:
                self.assertEqual(ctl.chain("J0",7,"all"),1)
                self.assertEqual(ctl.chain("J3",5,"all"),0)
            self.assertEqual([a.args for a in call.call_args_list],[("preflight","J0"),
                             ("smoke","J3",5),("smoke-eval","J3",5),("run","J3",5),("eval","J3",5)])
            self.assertEqual(ctl.states["run-J0"]["exit"],125)

    def test_training_workers_match_both_runner_signatures(self):
        from pathlib import Path
        from gspr_final_geometry_selection import finetune, official_baseline_train, scheduler

        root = Path("unused-output")
        with (patch.object(scheduler, "gpu", autospec=True),
              patch.object(scheduler, "checked", return_value=True),
              patch("gspr_joint_degradation_diagnostics.common.checked_complete", autospec=True),
              patch.object(finetune, "run", autospec=True) as matched,
              patch.object(official_baseline_train, "run", autospec=True) as official):
            for phase in ("smoke", "run"):
                for job in ("J2", "J3", "J4"):
                    scheduler.worker(SimpleNamespace(worker=phase, job=job), root, None, None, True)
                    matched.assert_called_with(root, job, smoke=phase == "smoke", resume=True)
                scheduler.worker(SimpleNamespace(worker=phase, job="J0"), root, None, None, False)
                official.assert_called_with(root, smoke=phase == "smoke", resume=False)
            self.assertEqual(matched.call_count, 6)
            self.assertEqual(official.call_count, 2)

    def test_matched_mode_excludes_j0_and_preserves_card_mapping(self):
        import tempfile
        from pathlib import Path
        from contextlib import nullcontext
        from gspr_final_geometry_selection import scheduler

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            "os.environ", {"TASK":"matched", "MODE":"all", "GPU_LIST":"4,5,6,7", "RESUME":"0"}
        ):
            root = Path(tmp)
            with (patch.object(scheduler, "locations", return_value=(root,None,None)),
                  patch.object(sys, "argv", ["scheduler"]),
                  patch.object(scheduler, "lock", return_value=nullcontext()),
                  patch.object(scheduler.signal, "signal"),
                  patch.object(scheduler.signal, "getsignal", return_value=scheduler.signal.SIG_IGN),
                  patch.object(scheduler, "source_id", return_value="test-source"),
                  patch.object(scheduler.Supervisor, "launch", return_value=0),
                  patch.object(scheduler.Supervisor, "chain", return_value=0) as chain):
                self.assertEqual(scheduler.main(), 0)
            self.assertEqual({x.args[:3] for x in chain.call_args_list},
                             {("J2",4,"all"),("J3",5,"all"),("J4",6,"all")})

    def test_final_imports_sealed_j0_and_detects_tampering(self):
        import tempfile
        from pathlib import Path
        from gspr_final_geometry_selection.analyze import final, index
        from gspr_final_geometry_selection.common import WEATHER, identity, write
        from scorw_diagnostics.core import text

        with tempfile.TemporaryDirectory() as tmp:
            orig, root = Path(tmp)/"j0", Path(tmp)/"matched"
            frames, fixed = [["s",str(i)] for i in range(829)], {"gt":"fixture"}
            write(root/"RUN_CONTRACT.json",dict(source="new",full=frames,history=dict(fixed=fixed)))
            write(orig/"J0_TRAINING_HISTORY.json",dict(total_updates=20200,best_clean=18,
                  epochs=[dict(epoch=i) for i in range(1,21)]))
            write(orig/"FINAL_20E_COMMON_CONTRACT.json",dict(status="verified",source="old"))
            for filename, phase, epoch in (("J0_EPOCH20_FULL_RESULTS.json","epoch20",20),
                                           ("J0_BEST_CLEAN_RESULTS.json","best_clean",18)):
                req = dict(variant="J0",scope=phase,epoch=epoch,code="old",frame_keys=frames,
                           fixed=fixed,conditions=list(WEATHER))
                scores = {w:{"base":{"F":{"0.7":{"GT":6224}}}} for w in WEATHER}
                write(orig/filename,dict(contract=dict(request=req,id=identity(req)),scores=scores))
            for filename in ("J0_INITIALIZATION_REPORT.json","J0_T2_SAMPLING_AUDIT.json","J0_COMPLEXITY_REPORT.json"):
                write(orig/filename,{})
            text(orig/"J0_FINAL_REPORT.md","# J0\n\nCompleted baseline\n")
            index(orig,"J0_REPORT_INDEX.json",[p.name for p in sorted(orig.iterdir())])
            before = {p.name:p.read_bytes() for p in orig.iterdir()}
            text(root/"MODEL_SELECTION_REPORT.md","# Matched\n\nModel selection\n")
            index(root,"MATCHED_REPORT_INDEX.json",["MODEL_SELECTION_REPORT.md"])
            with patch.dict("os.environ",{"J_J0_RESULT_ROOT":str(orig)}):
                final(root)
                self.assertEqual(before,{p.name:p.read_bytes() for p in orig.iterdir()})
                self.assertIn("Completed baseline",(root/"FINAL_REPORT.md").read_text(encoding="utf8"))
                self.assertIn("reused_j0/J0_REUSE.json",read(root/"REPORT_INDEX.json")["outputs"])
                text(orig/"J0_FINAL_REPORT.md","corrupt\n")
                with self.assertRaisesRegex(ValueError,"Published J0 result changed"):
                    final(root)


if __name__=="__main__":
    unittest.main()
