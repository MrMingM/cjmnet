"""CPU tests on manufactured data and the pinned official source, without data or GPU."""
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import numpy as np

from v2xr_conditional_task_utility.baseline import make, official_hypes, YAML
from v2xr_conditional_task_utility.common import HERE, REPO, boot, read
from v2xr_conditional_task_utility.evidence import lidar_map, radar_map
from v2xr_conditional_task_utility.losses import AnchorLoss, LossScale, masks, candidate_predictions, measure, route_loss, utilities
from v2xr_conditional_task_utility.router import Router, alternatives, route, valid_combinations
from v2xr_conditional_task_utility.scheduler import cards_for, worker


CFG = read(HERE/"config.json")
RUNTIME = REPO/"v2xr_official_repro/upstream"


def prepared(loss, positives=True):
    pos = torch.tensor([0., 1. if positives else 0., 0., 0.]).reshape(1,1,2,2)
    neg = torch.tensor([1., 0. if positives else 1., 0., 1.]).reshape_as(pos)
    data = dict(pos_equal_one=pos,neg_equal_one=neg,targets=torch.arange(28).reshape(1,1,2,14).float()/4)
    return data, AnchorLoss(loss,data,(1,1,2))


def options(batch=1):
    l = torch.ones(batch,dtype=torch.bool)
    shape = (batch,2,1,2)
    joint = dict(psm=torch.full(shape,.2,requires_grad=True),rm=torch.full((batch,14,1,2),.1,requires_grad=True))
    left = {k:torch.full_like(v,.4,requires_grad=True) for k,v in joint.items()}
    right = {k:torch.full_like(v,-.3,requires_grad=True) for k,v in joint.items()}
    score = torch.tensor([1.,3.,2.,.5]).reshape(1,4,1,1).repeat(batch,1,1,2)
    evidence = torch.ones((batch,1,1,2))
    return dict(joint=joint,left=left,right=right,logits=dict(cls=score.requires_grad_(),
                reg=score.detach().flip(1).requires_grad_()),valid=valid_combinations(l,l),e_l=evidence,e_r=evidence)


class RouteTests(unittest.TestCase):
    def test_native_validation_shuffle_matches_across_subsets(self):
        from v2xr_conditional_task_utility.data import Dataset

        class Trace:
            def read_item(self,index):
                return (random.random(),float(np.random.random())),[],[{"index":index}]

        ds=Dataset.__new__(Dataset)
        ds.training=False
        ds.keys=list(range(10))
        ds.validation_seed=CFG["validation_seed"]
        ds.tracer=Trace()
        ds.indices=None
        whole=ds[4]
        ds[1]
        ds.indices=[4,9]
        self.assertEqual(ds[0],whole)

    def test_algebra_and_gradient(self):
        pack=options()
        expected=[pack["joint"]["psm"],pack["joint"]["psm"]+pack["left"]["psm"],
                  pack["joint"]["psm"]+pack["right"]["psm"],pack["joint"]["psm"]+pack["left"]["psm"]+pack["right"]["psm"]]
        for i,name in enumerate(("00","10","01","11")):
            pred,choice,_=route(pack,False,name)
            self.assertTrue(torch.equal(pred["psm"],expected[i]))
            self.assertTrue((choice["cls"]==i).all())
        self.assertEqual(len(list(alternatives(*[pack[k]["rm"] for k in ("joint","left","right")]))),4)
        pred,choice,prob=route(pack)
        self.assertTrue(torch.equal(pred["psm"],expected[1]))
        self.assertTrue((choice["cls"]!=choice["reg"]).all())
        shared=route(pack,True)[1]
        self.assertTrue(torch.equal(shared["cls"],shared["reg"]))
        grad,=torch.autograd.grad(pred["psm"].sum(),pack["logits"]["cls"])
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()),0)
        soft=route(pack,False,"soft")[0]["psm"]
        torch.testing.assert_close(soft,pack["joint"]["psm"]+(.4*(prob["cls"][:,1:2]+prob["cls"][:,3:4]))
                                   -(.3*(prob["cls"][:,2:3]+prob["cls"][:,3:4])))

    def test_missing_modalities_and_net_utility(self):
        pack=options(3)
        pack["valid"]=valid_combinations(torch.tensor([False,True,False]),torch.tensor([False,False,True]))
        for mode in ("full","00","10","01","11","shared","soft","mask11"):
            _,ids,p=route(pack,mode=mode)
            for k in ids:
                self.assertTrue((ids[k][0]==0).all())
                self.assertFalse((p[k]*(~pack["valid"])).any())
        gains=torch.tensor([[0.,.3,.4,-.1],[0.,.05,.04,.12],[0.,-.2,-.3,-.4]]).reshape(3,4,1,1)
        all_valid=torch.ones_like(gains,dtype=torch.bool)
        gated=utilities(gains,all_valid,CFG)
        self.assertEqual(gated.argmax(1).flatten().tolist(),[2,0,0])
        interactions=gains[:,3]-gains[:,1]-gains[:,2]
        self.assertLess(float(interactions[0]),0)
        self.assertGreater(float(interactions[1]),0)

    def test_evidence_empty_and_ego_only(self):
        vox=torch.tensor([[[0.2,0.2,0.,1.],[0.,0.,0.,0.]],[[.6,.6,0.,1.],[0.,0.,0.,0.]]])
        batch=dict(voxel_features=vox,voxel_coords=torch.tensor([[0,0,0,0],[1,0,1,1]]),voxel_num_points=torch.tensor([1,1]))
        rec=torch.tensor([2,1])
        mask=torch.tensor([[True,False],[True,False]])
        point=dict(point_valid_mask=mask,point_evidence=torch.ones(2,2,2))
        l=lidar_map(batch,point,rec,(4,4),mask)
        r=radar_map(batch,rec,(4,4),(0,0),.8)
        self.assertEqual(l.shape,(2,5,2,2))
        self.assertEqual(r.shape,(2,4,2,2))
        torch.testing.assert_close(l[0,4,0,0],torch.tensor(2.).log())
        self.assertFalse(l[1].any() or r[1].any())


class NativeTests(unittest.TestCase):
    def setUp(self):
        from opencood.loss.point_pillar_loss import PointPillarLoss
        self.criterion=PointPillarLoss(dict(cls_weight=1.,reg=2.))

    def test_loss_equivalence_and_gradients(self):
        pack=options()
        for positives in (True,False):
            data,p=prepared(self.criterion,positives)
            y=pack["joint"]|{"rm":pack["joint"]["rm"]+3.3}
            c,r=p.reduce(y)
            torch.testing.assert_close(c+r,self.criterion(y,data))
            torch.testing.assert_close(c,self.criterion.loss_dict["conf_loss"])
            torch.testing.assert_close(r,self.criterion.loss_dict["reg_loss"])
            self.assertEqual(int(masks(p,pack,.05)[0]["reg"].sum()),int(positives))
        data,p=prepared(self.criterion)
        scale=LossScale()
        measured=measure(p,pack,scale,CFG,update=True)
        self.assertTrue(scale.seen.all())
        frozen=scale.ema.clone()
        scale.eval()
        measure(p,pack,scale,CFG,update=True)
        torch.testing.assert_close(scale.ema,frozen)
        branch=pack["left"]["psm"]
        parent=pack["joint"]["psm"]
        gate=pack["logits"]["cls"]
        vars=(branch,parent,gate)
        explore=sum(sum(p.reduce(y)) for y in list(candidate_predictions(pack))[1:])/3
        grad=torch.autograd.grad(explore,vars,allow_unused=True)
        self.assertGreater(float(grad[0].abs().sum()),0)
        self.assertEqual(grad[1:],(None,None))
        solo=route_loss(pack,measured,CFG,False)
        grad=torch.autograd.grad(solo,vars,allow_unused=True)
        self.assertEqual(grad[:2],(None,None))
        self.assertGreater(float(grad[2].abs().sum()),0)

    def test_native_initialization_and_cpu_scoring_import(self):
        from v2xr_conditional_task_utility.common import score_runtime
        from v2xr_lidar_radar_baseline.metrics import valid_nms_candidates
        from checkpoint import state
        pins=read(REPO/"v2xr_official_repro/UPSTREAM.json")["files"]
        with TemporaryDirectory() as tmp:
            h=official_hypes(dict(paths=dict(runtime=str(RUNTIME),train=tmp,validation=tmp),
                                 official_yaml=pins[YAML],config=CFG))
        heads,aux={},{}
        for tag in ("D0","D1","D2","D3"):
            torch.manual_seed(CFG["seed"])
            model,_,_,_=make(h,tag,CFG)
            heads[tag]=model.native.cls_head.weight.detach().clone()
            if model.router is not None:
                aux[tag]={k:t.clone() for k,t in model.router.state_dict().items()}
        self.assertTrue(all(torch.equal(heads["D0"],v) for v in heads.values()))
        self.assertTrue(all(torch.equal(aux["D2"][k],t) for k,t in aux["D3"].items()))
        self.assertTrue(callable(state) and callable(valid_nms_candidates))
        modules,_=score_runtime(str(RUNTIME))
        self.assertIn("opencood.utils.eval_utils_opv2v",modules)

    def test_worker_passes_training_arguments_and_report_boots(self):
        paths=dict(output=Path("out"),runtime=Path("fake"))
        with patch("v2xr_conditional_task_utility.scheduler.output_guard"), \
             patch("v2xr_conditional_task_utility.scheduler.boot") as booted, \
             patch("v2xr_conditional_task_utility.scheduler.setup",return_value={"data":7}), \
             patch("v2xr_conditional_task_utility.scheduler.gpu") as activated, \
             patch("v2xr_conditional_task_utility.scheduler.checked",return_value=True), \
             patch("v2xr_conditional_task_utility.training.execute") as train, \
             patch("v2xr_conditional_task_utility.analyze.report") as report:
            worker(paths,"run","D2",True)
            train.assert_called_once_with(Path("out"),{"data":7},"D2",smoke=False,resume=True)
            worker(paths,"report","shared",False)
            report.assert_called_once_with(Path("out"),{"data":7})
            self.assertEqual(booted.call_count,2)
            activated.assert_called_once_with(Path("out"),"run","D2")

    def test_router_frozen_in_adam(self):
        model=Router()
        opt=torch.optim.Adam(model.parameters(),lr=.002,weight_decay=.0001)
        before={k:t.detach().clone() for k,t in model.state_dict().items()}
        model.requires_grad_(False)
        opt.step()
        self.assertTrue(all(torch.equal(before[k],t) for k,t in model.state_dict().items()))

    def test_gpu_order(self):
        self.assertEqual(cards_for("2,3,4,5"),{"D0":2,"D1":3,"D2":4,"D3":5})
        with self.assertRaises(ValueError):
            cards_for("2,3,4,4")


if __name__=="__main__":
    boot(RUNTIME)
    torch.set_num_threads(1)
    unittest.main()
