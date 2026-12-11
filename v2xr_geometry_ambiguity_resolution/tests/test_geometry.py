"""CPU-only synthetic checks. No data loaders, training, runtime or GPU required."""
import math
from pathlib import Path
import runpy
import unittest

import numpy as np
import torch

from v2xr_geometry_ambiguity_resolution.cooperative_pooling import descriptor, pool
from v2xr_geometry_ambiguity_resolution.distributions import axes, attribute_loss, collapse, interpolation, probabilities
from v2xr_geometry_ambiguity_resolution.evidence import build as evidence
from v2xr_geometry_ambiguity_resolution.geometry_attention import bias, fuse
from v2xr_geometry_ambiguity_resolution.geometry_diagnostics import peak_count, quality
from v2xr_geometry_ambiguity_resolution.geometry_embedding import inject
from v2xr_geometry_ambiguity_resolution.geometry_encoder import body, select_geometry_input
from v2xr_geometry_ambiguity_resolution.geometry_targets import associate, make
from v2xr_geometry_ambiguity_resolution.interventions import switches
from v2xr_geometry_ambiguity_resolution.losses import auxiliary, balanced
from v2xr_geometry_ambiguity_resolution.scheduler import cards_for
from v2xr_geometry_ambiguity_resolution.sensor_coordinates import registered


def anchors(h=3, w=4):
    value = np.zeros((h,w,2,7), dtype=np.float64)
    y, x = np.mgrid[:h,:w]
    value[...,0] = x[...,None]*.8+.4
    value[...,1] = y[...,None]*.8+.4
    value[...,3:6] = (1.5, 1.6, 3.9)
    value[...,6] = (0, np.pi/2)
    return value


def labels_for(grid, boxes, indices):
    shape = grid.shape[:-1]
    pos, neg, d = np.zeros(shape), np.ones(shape), np.zeros(grid.shape)
    for y, x, a, t in indices:
        pos[y,x,a] = 1
        neg[y,x,a] = 0
        b,r = boxes[t],grid[y,x,a]
        k = d[y,x,a]
        k[:2] = (b[:2] - r[:2])/np.hypot(r[4],r[5])
        k[2] = (b[2]-r[2])/r[3]
        k[3:6] = np.log(b[3:6]/r[3:6])
        k[6] = b[6]-r[6]
    return dict(pos_equal_one=pos, neg_equal_one=neg, targets=d.reshape(*shape[:2],14))


def vox(xyz=None, cell=(0,1,1)):
    if xyz is None:
        return dict(voxel_features=np.empty((0,2,4),np.float32), voxel_coords=np.empty((0,3),np.int32),
                    voxel_num_points=np.empty(0,np.int32))
    points = np.zeros((1,2,4),np.float32)
    points[0,0,:3] = xyz
    return dict(voxel_features=points,voxel_coords=np.array([cell],np.int32),voxel_num_points=np.array([1],np.int32))


class Distribution(unittest.TestCase):
    def setUp(self):
        self.grids = axes((2,2,1,1), "cpu")
        self.one = torch.tensor([[.58,.4,.02]])
        self.two = torch.tensor([[.02,.4,.58]])

    def test_pool_single_and_empty(self):
        source = torch.stack((self.one,self.two))
        p,n,_ = pool((source,),torch.tensor([[1.],[0.]]))
        torch.testing.assert_close(p[0],self.one)
        self.assertEqual(n.tolist(),[1])
        p,n,_ = pool((source,),torch.zeros(2,1))
        torch.testing.assert_close(p[0],torch.full((1,3),1/3))
        self.assertEqual(n.tolist(),[0])

    def test_pool_agree_complement_conflict_and_invariance(self):
        pair = torch.stack((self.one,self.one))
        p,_,_ = pool((pair,),torch.ones(2,1))
        torch.testing.assert_close(p[0],self.one)
        pair = torch.stack((self.one,self.two))
        p,_,_ = pool((pair,),torch.ones(2,1))
        self.assertEqual(int(p[0].argmax(-1)),1)
        conflict = torch.tensor([[[1.,0.,0.]],[[0.,0.,1.]]])
        weights = torch.tensor([[1.],[.7]])
        p,_,_ = pool((conflict,),weights)
        self.assertTrue(torch.isfinite(p[0]).all())
        copy,_,_ = pool((conflict.repeat(3,1,1),),weights.repeat(3,1))
        perm,_,_ = pool((conflict.flip(0),),weights.flip(0))
        torch.testing.assert_close(p[0],copy[0])
        torch.testing.assert_close(p[0],perm[0])
        flat,_,_ = pool((torch.full_like(conflict,1/3),),weights)
        torch.testing.assert_close(flat[0],torch.full((1,3),1/3))

    def test_circular_labels_and_unsupported_size(self):
        a,b,_,valid = interpolation(torch.deg2rad(torch.tensor([179.,1.,180.,0.])),self.grids[-1],True)
        self.assertEqual(a.tolist(),[11,0,0,0])
        self.assertEqual(b.tolist(),[0,1,1,1])
        self.assertTrue(valid.all())
        ps = torch.softmax(torch.randn(3,17),-1)
        value,valid = attribute_loss(ps,torch.tensor([-2.,2.,2.01]),self.grids[0])
        self.assertEqual(valid.tolist(),[True,True,False])
        self.assertTrue(torch.isfinite(value).all())

    def test_collapse_gradients_flat_direction_and_geometry_descriptor(self):
        logits = torch.randn(2, 3, 80, requires_grad=True)
        ps = probabilities(logits)
        output = collapse(ps,self.grids)
        v = sum(p[...,0].sum() for p in output)
        v.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.norm()),0.)
        uniform = tuple(torch.full_like(p,1/p.shape[-1]) for p in ps)
        p = collapse(uniform,self.grids)[-1]
        torch.testing.assert_close(p,uniform[-1])
        pooled,sources,_ = pool(ps,torch.zeros(2,3))
        out = descriptor(pooled,self.grids,sources,torch.ones(2,3),torch.zeros(2,3))
        self.assertEqual(tuple(out.shape),(16,3))
        self.assertEqual(out.count_nonzero().item(),0)

    def test_peak_counts_and_calibration(self):
        self.assertEqual(peak_count([.15,.5,.30,.05],False),1)
        self.assertEqual(peak_count([.44,.04,.04,.44,.04],False),2)
        self.assertEqual(peak_count([.45,.02,.03,.05,.45],True),1)
        result = quality(np.eye(17)[8],0.,self.grids[0],False)
        self.assertEqual(result["covered_50"],1)
        self.assertEqual(result["truth_probability"],1.)


class Targets(unittest.TestCase):
    def test_positive_identity_collision_background(self):
        grid = anchors()
        box = grid[1,1,:,:].copy()
        box[1,0] += .1
        labels = labels_for(grid,box,[(0,0,0,0),(0,0,1,0),(1,1,0,0),(1,1,1,1),(2,2,0,1)])
        y,x,owner,v,bg,audit = associate(labels,grid,box)
        self.assertEqual(list(zip(y,x,owner)),[(0,0,0),(2,2,1)])
        self.assertEqual(audit["multi_target_cells"],1)
        self.assertEqual(audit["same_target_two_anchors"],1)
        self.assertTrue(bg[0,1])
        self.assertFalse(bg[1,1])
        self.assertEqual(v.shape,(2,5))
        _,_,_,_,b,_ = associate(labels_for(grid,box,[]),grid,box)
        self.assertTrue(b.all())

    def test_ambiguous_identity_and_sensor_support(self):
        grid = anchors()
        one = grid[0,0,0:1,:].copy()
        labels = labels_for(grid,one,[(0,0,0,0)])
        empty = vox()
        near = vox((.43,.4,0))
        far = vox((.43,.4,2.5))
        row = [dict(lidar=near,radar=empty,labels=np.array([[1,-1]])),
               dict(lidar=empty,radar=far,labels=np.empty((0,2),np.int8))]
        p = make(labels,grid,one,["same"],row,["scene-a","01"])
        self.assertEqual(p["support"].tolist(),[[True],[False]])
        self.assertEqual(p["counts"].tolist(),[[[1],[0]],[[0],[0]]])
        other = make(labels,grid,one,["same"],row,["scene-b","01"])
        self.assertNotEqual(p["frame"],other["frame"])
        self.assertEqual(associate(labels,grid,np.repeat(one,2,axis=0))[-1]["ignored_identity"],1)

    def test_sensor_roster_multiple_scenes_and_empty(self):
        a,b = vox((1.,2.,3.)),vox()
        info = dict(sensor_audit=dict(raw_xyz_max_m=0.,roundtrip_max_m=0.,physical_slots=1),
                    sensor_matrix=np.eye(4).tolist())
        scenes = [[dict(cav="0",lidar=a,sensor_xyz=np.ones((1,2,3)),**info),
                   dict(cav="4",lidar=b,sensor_xyz=np.zeros((0,2,3)),**info)],
                  [dict(cav="0",lidar=a,sensor_xyz=np.ones((1,2,3))*2,**info)]]
        ego = dict(record_len=torch.tensor([2,1]),processed_lidar=dict(voxel_coords=torch.tensor([[0,0,1,1],[2,0,1,1]])))
        got,_ = registered(ego,scenes)
        self.assertEqual(got[:,0,0].tolist(),[1.,2.])
        ego["processed_lidar"]["voxel_coords"][1,0] = 1
        with self.assertRaises(ValueError):
            registered(ego,scenes)

    def test_all_empty_observation_maps(self):
        v = vox()
        d = {k:torch.from_numpy(t) for k,t in v.items()}
        d["voxel_coords"] = torch.empty((0,4),dtype=torch.int64)
        data = dict(processed_lidar=d,processed_radar=d)
        out,m,q = evidence(data,dict(point_valid_mask=torch.empty((0,2),dtype=torch.bool),
            point_evidence=torch.empty((0,2,2))),torch.from_numpy(anchors(100,352)).float(),3,
            dict(lidar_support_threshold=.2,radar_support=.5))
        self.assertEqual(tuple(out.shape),(3,9,100,352))
        self.assertFalse(m.any())
        self.assertEqual(q.count_nonzero().item(),0)

    def test_auxiliary_empty_and_target_balancing(self):
        loss = torch.tensor([1.,3.,10.])
        value,_ = balanced(loss,torch.tensor([0,0,1]),torch.tensor([True,True,True]),2)
        self.assertEqual(float(value),6.)
        grid = anchors()
        row = [dict(lidar=vox(),radar=vox(),labels=np.empty((0,2),np.int8))]
        target = make(labels_for(grid,grid[0,0,:0],[]),grid,grid[0,0,:0],[],row,["s","t"])
        fg = torch.randn(1,3,4,requires_grad=True)
        out = dict(center=torch.randn(1,3,4,2,requires_grad=True),foreground=fg,mask=torch.zeros(1,3,4,dtype=torch.bool))
        terms = auxiliary(out,[target],[1],"G1")
        self.assertEqual(float(sum(terms.values())),0)
        sum(terms.values()).backward()
        self.assertTrue(torch.isfinite(fg.grad).all())


class Fusion(unittest.TestCase):
    def test_native_attention_zero_grad_and_peer_feature_path(self):
        native = Path(__file__).resolve().parents[2] / "v2xr_official_repro/upstream/opencood/models/common_modules/self_attn.py"
        actual = runpy.run_path(str(native))["AttFusion"](128)
        x = torch.randn(5,128,3,4,requires_grad=True)
        vals = probabilities(torch.randn(2,3,4,80))
        mask = torch.ones(2,3,4,dtype=torch.bool)
        mask[0,0,0] = False
        foreground = torch.full_like(mask,.7,dtype=torch.float32)
        scalar = torch.zeros(2,requires_grad=True)
        perturbation = bias(vals,mask,foreground,scalar)
        out,_ = fuse(x[:2],perturbation,actual.att.sqrt_dim)
        baseline = actual(x[:2],torch.tensor([2]))[0]
        torch.testing.assert_close(out,baseline,rtol=2e-5,atol=2e-5)
        out.square().mean().backward()
        self.assertGreater(float(scalar.grad.norm()),0.)
        self.assertGreater(float(x.grad[1].norm()),0.)
        x.grad = None
        select_geometry_input(x,[2,3]).sum().backward()
        self.assertGreater(float(x.grad[2].norm()),0.)
        self.assertEqual(float(x.grad[[1,3,4]].norm()),0.)

    def test_embedding_zero_has_gradient_and_switches(self):
        emb = body(16,128,False)
        a = torch.randn(2,128,2,3)
        s = torch.randn(2,16,2,3)
        q = torch.ones(2,2,3)
        q[0,0,0] = 0
        y,r = inject(a,emb,s,q,.5)
        self.assertTrue(torch.equal(a,y))
        y.square().mean().backward()
        self.assertGreater(float(emb[-1].weight.grad.norm()),0)
        self.assertEqual(float(r[0,:,0,0].norm()),0.)
        self.assertFalse(switches("G3",1,"Full")["embed"])
        self.assertFalse(switches("G3",6,"NoCrossResolve")["attention"])
        self.assertTrue(switches("G3",6,"CollapseBeforeFusion")["collapse"])
        self.assertEqual(cards_for("2,3,4,5")["G3"],5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
