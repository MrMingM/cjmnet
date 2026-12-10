"""Synthetic checks of the numerical interventions, frozen native hooks and reporting."""
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from attfuse_gspr.reliability import GeometryFirstPillarReliability
from v2xr_conditional_task_utility.common import boot,read

from v2xr_ctu_failure_diagnostics import geometry,utility
from v2xr_ctu_failure_diagnostics.pipeline import compare_replay
from v2xr_ctu_failure_diagnostics.point_audit import Cohort
from v2xr_ctu_failure_diagnostics.report import Detection, PointTables
from v2xr_ctu_failure_diagnostics.scan_report import Scan, net_values,ranked

REPO=Path(__file__).resolve().parents[2]


class OracleTest(unittest.TestCase):
    def test_raw_choice_tie_mask_and_clipping(self):
        valid=torch.tensor([True,True,False,True]).reshape(1,4,1,1)
        active=torch.tensor([True,True,False]).reshape(1,1,3)
        raw_dict={k:torch.tensor([[0,0,0],[1.5,0,20],[10,0,20],[2,0,20.]]).reshape(1,4,1,3)
                  for k in ("cls","reg")}
        a={k:active for k in raw_dict}
        opts,delta=utility.oracle(dict(valid=valid),raw_dict,raw_dict,a,{"utility_cost":.15})
        self.assertEqual(opts["OracleIndependentZeroCost"]["cls"].flatten().tolist(),[3,0,0])
        self.assertEqual(opts["OracleIndependentCost015"]["cls"].flatten().tolist(),[1,0,0])
        self.assertEqual(opts["OracleRegOnly"]["cls"].flatten().tolist(),[0,0,0])
        self.assertEqual(delta,dict(cls=1,reg=1))
        ids=utility.selected(raw_dict["cls"],torch.tensor([1,0,0,0],dtype=torch.bool)[None,:,None,None],active)
        self.assertTrue((ids==0).all())

    def test_head_correction_and_bias(self):
        src=torch.zeros(1,2,1,4)
        pack=dict(joint=dict(psm=src,rm=src),left=dict(psm=src+2,rm=src+2),
                  right=dict(psm=src+3,rm=src+3))
        ids=torch.arange(4).reshape(1,1,4)
        outputs=utility.gather_heads(pack,dict(cls=ids,reg=ids))
        self.assertEqual(outputs["psm"][0,0,0].tolist(),[0,2,3,5])
        logits=torch.tensor([3.,1.,2.,2.1]).reshape(1,4,1,1)
        p=dict(logits=dict(cls=logits,reg=logits),valid=torch.tensor([1,1,1,0],dtype=torch.bool)[None,:,None,None])
        self.assertEqual(int(utility.biased(p,1)["cls"]),0)
        self.assertEqual(int(utility.biased(p,1.5)["cls"]),2)
        self.assertEqual(float(logits[0,0,0,0]),3.)

    def test_auc_ties_and_cost(self):
        positive=np.asarray([True,False,True,False])
        r=ranked(np.asarray([1.,1.,0.,0.]),positive)
        self.assertAlmostEqual(r["auroc"],.5)
        self.assertAlmostEqual(r["auprc"],.5)
        options=net_values(np.asarray([[0.,.2,1.2,-.1],[0.,.01,.03,.06]]),
                           np.asarray([[1,1,0,1],[1,1,1,1]],dtype=bool),.15)
        self.assertEqual(options.argmax(1).tolist(),[1,0])
        self.assertIsNone(ranked(np.asarray([1.,0.]),np.asarray([False,False]))["auprc"])

    def test_conditional_scan_statistics(self):
        cls=np.asarray([[0.,.5,.1,.2],[0.,-.1,.06,.02]])
        q=np.ones_like(cls,dtype=bool)
        s=Scan()
        for k,n in (("cls",2),("reg",1)):
            vals=dict(gain=cls[:n],legal=q[:n],logits=np.asarray([[2.,1.,0.,0.],[2.,.1,1.,.1]])[:n],
                      positive=np.asarray([1,0],bool)[:n])
            s.parts.update({k+"_"+v:[x] for v,x in vals.items()})
        choices={utility.beta_name(x):{k:{"all":[2,0,0,0]} for k in ("cls","reg")} for x in utility.BETAS}
        ema=dict(ema=dict(cls=.00001,reg=.001),ema_floor=.0001,floor_applied=dict(cls=True,reg=False))
        cost,bias,diag=s.finish("fog",choices,ema)
        v=next(r for r in cost if r["cost"]==.15 and r["task"]=="cls" and r["population"]=="negative")
        self.assertEqual((v["raw_positive"],v["net_positive"]),(1,0))
        self.assertEqual(v["actual_ema_denominator"],.0001)
        self.assertEqual(next(r for r in diag if r["task"]=="cls" and r["population"]=="all" and r["cost"]==.15)["auroc"],.5)
        self.assertEqual(next(r for r in bias if r["task"]=="cls" and r["population"]=="all" and r["cost"]==.15 and r["beta"]==0)["captured"],0)


class GeometryTest(unittest.TestCase):
    def test_inverse_and_identical_point_ids(self):
        angle=.81
        matrix=np.eye(4)
        matrix[:3,:3]=[[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]
        matrix[:3,3]=[10.5,-4.4,2.3]
        raw=np.asarray([[3,2,1,.1],[4,5,6,.6]],dtype=np.float32)
        slots=np.zeros((1,3,4),dtype=np.float32)
        slots[0,:2,:3]=raw[::-1,:3]@matrix[:3,:3].T+matrix[:3,3]
        slots[0,:2,3]=raw[::-1,3]
        ids=np.asarray([[1,0,-1]])
        xyz,audit=geometry.invert_slots(slots,ids,raw,matrix)
        np.testing.assert_allclose(xyz[0,:2],raw[::-1,:3],atol=1e-6)
        self.assertLess(audit["roundtrip_max_m"],1e-6)
        self.assertFalse(xyz[0,-1].any())
        with self.assertRaises(ValueError):
            geometry.invert_slots(slots,ids,raw,matrix.T)
        with self.assertRaises(ValueError):
            geometry.invert_slots(slots,np.asarray([[0,1,-1]]),raw,matrix)

    def test_original_gspr_sensor_entry_points(self):
        config=read(REPO/"v2xr_gspr_clean/settings.json")["model"]
        gspr=GeometryFirstPillarReliability(config,[.4,.4,4],[-140.8,-40,-3,140.8,40,1]).eval()
        v=torch.tensor([[[.1,.1,.1,.9],[.2,.2,.2,.5]],[[.2,.3,.2,.5],[0,0,0,0]]])
        n=torch.tensor([2,1])
        c=torch.tensor([[0,0,0,0],[1,0,0,1]])
        with torch.inference_mode():
            original=gspr(v,n,c)
            identical=geometry.sensor_method(gspr)(v,n,c,v[...,:3])
            for k in original:
                self.assertTrue(torch.equal(original[k],identical[k]),k)
            local=v[...,:3].clone()
            local[1,0,2]+=3.
            corrected=geometry.sensor_method(gspr)(v,n,c,local)
            self.assertTrue(torch.equal(corrected["point_valid_mask"],original["point_valid_mask"]))

    def test_weights_and_correction_frozen(self):
        point=dict(point_reliability=torch.tensor([[.25,.5,0],[.10,0,0],[.6,.25,.1]]),
                   point_valid_mask=torch.tensor([[1,1,0],[1,0,0],[1,1,1]],dtype=torch.bool),
                   point_evidence=torch.tensor([[[.3,2],[14,2],[0,0]],[[1,20],[0,0],[0,0]],[[9,0],[1,3],[0,6]]]))
        w=geometry.weights(point,.05)
        torch.testing.assert_close(w["NaivePeak"][0],torch.tensor([.5,1,0]))
        self.assertLess(float(w["EvidenceCappedPeak"][1,0]),1)
        torch.testing.assert_close(w["SparseEvidenceRetention"][:2],w["NonNoiseRetention"][:2])
        self.assertTrue(torch.equal(w["SparseEvidenceRetention"][2],point["point_reliability"][2]))
        obj=geometry.FrozenD1.__new__(geometry.FrozenD1)
        obj.weights=w
        obj.point=obj.corrected=point
        obj.valid=point["point_valid_mask"]
        obj.vox=torch.rand(3,3,4)
        obj.deco=torch.rand(3,3,10)*obj.valid[...,None]
        obj.absolute=True
        added=obj.encoding("UnitWeight")-obj.deco
        expected=geometry.recenter(obj.deco,obj.vox,obj.valid,point["point_reliability"],True)-obj.deco
        torch.testing.assert_close(added,expected)
        self.assertTrue(torch.equal(obj.encoding("UnitNoRecenter"),obj.deco))

    def test_native_pfn_linear_chunks_and_padding_winner(self):
        from opencood.models.common_modules.pillar_vfe import PFNLayer

        layer=PFNLayer(2,2,use_norm=True,last_layer=True).eval()
        layer.part=2
        x=torch.tensor([[[1.,0.],[0.,0.]],[[2.,0.],[3.,0.]],[[3.,0.],[0.,0.]]])
        valid=torch.tensor([[True,False],[True,True],[True,False]])
        with torch.inference_mode():
            layer.linear.weight.fill_(-1)
            layer.norm.bias.fill_(5)
            pristine=layer(x)
            taps,ctx=geometry.tap_buffer(layer,valid)
            with ctx:
                output=layer(x)
        self.assertTrue(torch.equal(pristine,output))
        self.assertTrue(taps["strict_padding"][0].all())
        self.assertFalse(taps["strict_padding"][1].any())
        self.assertTrue(taps["padding"][2].all())

    def test_target_pillar_groups_overlap_and_sources(self):
        arr=torch.tensor([[[.2,.2,0.,.1],[.3,.2,0.,.2]],[[61.,0.,0.,.6],[0.,0.,0.,0.]]])
        valid=torch.tensor([[1,1],[1,0]],dtype=torch.bool)
        pack=SimpleNamespace(vox=arr,sensor=arr[...,:3].clone(),valid=valid)
        gt=[dict(object_id="a",box=[0,0,0,4,4,4,0])]
        cohorts=Cohort(pack,np.array([[1,0],[1,-1]]),gt,arm("a"),arm())
        self.assertTrue(cohorts.masks["lost_D0_D1"][0].all())
        self.assertEqual(cohorts.overlap["lost_D0_D1/mixed"],1)
        self.assertFalse(cohorts.pure.any())
        self.assertTrue(cohorts.masks["outside_retained"][1,0])

    def test_native_split_keeps_baseline_and_empty_radar(self):
        from torch import nn
        from opencood.models.common_modules.pillar_vfe import PillarVFE
        from opencood.models.common_modules.point_pillar_scatter import PointPillarScatter
        from opencood.models.point_pillar_intermediate_lrf import PointPillarIntermediateLRF
        from v2xr_conditional_task_utility.model import Detector
        from v2xr_lidar_radar_baseline.empty_input import preserve_empty_vehicle_slots

        class Neck(nn.Module):
            def forward(self, x):
                return {"spatial_features_2d":x["spatial_features"][:,:,::2,::2]}

        class Native(nn.Module):
            forward=PointPillarIntermediateLRF.forward
            def __init__(self):
                super().__init__()
                cfg=dict(use_norm=True,with_distance=False,use_absolute_xyz=True,num_filters=[64])
                self.lidar_pillar_vfe=PillarVFE(cfg,4,[.4,.4,4],[0,0,-3,1.6,1.6,1])
                self.radar_pillar_vfe=PillarVFE(cfg,4,[.4,.4,4],[0,0,-3,1.6,1.6,1])
                self.scatter=PointPillarScatter(dict(grid_size=[4,4,1],num_features=64))
                self.backbone=Neck()
                self.cls_head=nn.Conv2d(128,2,1)
                self.reg_head=nn.Conv2d(128,14,1)
                preserve_empty_vehicle_slots(self)

        model=Detector.__new__(Detector)
        nn.Module.__init__(model)
        model.native=Native()
        model.variant="D1"
        model.router=None
        model.cfg={"grid":[2,2]}
        g=read(REPO/"v2xr_gspr_clean/settings.json")["model"]
        model.gspr=GeometryFirstPillarReliability(g,[.4,.4,4],[0,0,-3,1.6,1.6,1])
        model.eval().requires_grad_(False)
        xyz=torch.tensor([[[.1,.1,0.,.25],[.11,.15,0.,.7]]])
        l=dict(voxel_features=xyz,voxel_coords=torch.tensor([[0,0,0,0]]),voxel_num_points=torch.tensor([2]))
        rr={k:v[:0] for k,v in l.items()}
        data=dict(processed_lidar=l,processed_radar=rr,record_len=torch.tensor([1]))
        with torch.inference_mode():
            reference=model(data)["prediction"]
            native=geometry.FrozenD1(model,data,[dict(sensor_xyz=xyz[...,:3].numpy())],probe=True)
            self.assertTrue(torch.equal(native.base["prediction"]["psm"],reference["psm"]))
            for key in ("TrueSensorCoord","TrueSensorCoordWeightOnly"):
                out,_=native.intervene(key)
                self.assertTrue(all(torch.equal(v,reference[k]) for k,v in out.items()))
            out,_=native.intervene("UnitWeight")
            self.assertFalse(torch.equal(out["psm"],reference["psm"]))


def arm(hit=None):
    flags=dict(gt=1,tp=[1] if hit else [],fp=[0] if hit else [],pairs=[dict(prediction_index=0,object_id=hit)] if hit else [])
    return dict(none=not hit,boxes=[[[1,1,0],[1,-1,0],[-1,-1,0],[-1,1,0],[1,1,1],[1,-1,1],[-1,-1,1],[-1,1,1]]] if hit else [],
                scores=[.9] if hit else [],fixed=dict.fromkeys(("0.3","0.5","0.7"),flags),
                official=dict.fromkeys(("0.3","0.5","0.7"),flags))


class ReplayTest(unittest.TestCase):
    def test_pair_strata_and_frozen_fail_closed(self):
        a,b=arm("a"),arm()
        self.assertEqual(compare_replay(a,a,"paired"),dict(boxes=0.,scores=0.))
        with self.assertRaises(ValueError):
            compare_replay(a,arm("b"),"changed identity")
        with self.assertRaises(ValueError):
            compare_replay(a,b,"absent")
        item=dict(frame=["scene", "1"],arms=dict(Base=b,TrueSensorCoord=a),historical_d0_hits=["a"],
                  noise_fp={"Base":[],"TrueSensorCoord":[]},targets=[dict(id="a",distance=61, lidar=[1],radar=[1])])
        detection=Detection("E4","fog",item["arms"],20261016)
        detection.observe(item,[dict(object_id="a",corners=a["boxes"][0])])
        m={"Base":{"ap":0.,"FP":0,"FN":1},"TrueSensorCoord":{"ap":1.,"FP":0,"FN":0}}
        contrast,scene,targets,_=detection.finish(m)
        self.assertEqual(contrast[0]["historical_D1_recovered"],1)
        self.assertEqual(scene[0]["delta_pp"],100)
        self.assertEqual(next(r for r in targets if r["bin"]=="60-100")["tp"],1)

    def test_histogram_separation(self):
        detail=dict(point=[],pfn=[],coord=[],recenter=[],overlap={},transforms=[])
        for source,x in (("retained",0),("added",1000)):
            detail["point"].append(dict(key=dict(group="known_slots",source=source,points="1",axis="sensor_point_3d",distance="60-100"),
                                        metrics=dict(bn=dict(n=1,sum=x/1000,hist=[[x,1]]))))
        group=PointTables()
        group.observe(detail)
        q=group.finish("fog")
        self.assertEqual(next(r for r in q["separation"] if r["metric"]=="bn" and r["retained"])["auroc_high_means_added"],1.)
        self.assertEqual(q["point"][0]["p90"],1.)

    def test_supervisor_does_not_run_failed_smoke_chain(self):
        from v2xr_ctu_failure_diagnostics.scheduler import cards_for,chain

        class Status:
            def __init__(self,p):
                self.root=p
                self.tasks={}
                self.launched=[]
            def launch(self,phase,job,card):
                self.launched.append((phase,job,card))
                if (phase,job)==("smoke","E1"):
                    self.tasks["smoke-E1"]=dict(error="confirmed failure",log="synthetic log")
                    return 1
                return 0
            def blocked(self,name,card,reason,log):
                self.tasks[name]=dict(reason=reason,log=log)
                return 125
        c=cards_for("2,3,4,5")
        with TemporaryDirectory() as t:
            stub=Status(Path(t))
            self.assertEqual(chain(stub,"all","E1",c["E1"]),125)
            self.assertEqual(chain(stub,"all","E2",c["E2"]),0)
            self.assertIn(("run","E2",3),stub.launched)
            self.assertNotIn(("run","E1",2),stub.launched)

    def test_cpu_report_joins_sealed_frame_and_cost_scope(self):
        from v2xr_conditional_task_utility.evaluate import payload,summarize_records
        from v2xr_ctu_failure_diagnostics.common import bound,digest,seal,write,WEATHER
        from v2xr_ctu_failure_diagnostics.pipeline import store_vectors
        from v2xr_ctu_failure_diagnostics.report import report

        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            initial=dict(ema=dict(cls=.001,reg=.002),ema_floor=.0001,floor_applied=dict(cls=False,reg=False))
            a=arm("a")
            jobs={
                "E1": ("Learned","Fixed00","Fixed10","Fixed01","Fixed11","OracleIndependentZeroCost",
                       "OracleSharedZeroCost","OracleIndependentCost015","OracleClsOnly","OracleRegOnly"),
                "E2": tuple(utility.cost_name(c) for c in utility.COSTS)+tuple(utility.beta_name(b) for b in utility.BETAS),
            }
            info=dict(validation_keys=[["s","f"]],fixed_gt=[[dict(object_id="a",corners=a["boxes"][0])]],
                      config=dict(seed=7),paths={"runtime":str(REPO/"v2xr_official_repro/upstream")})
            write(root/"SOURCE_SHA256.json",{})
            for job,names in jobs.items():
                run=root/job/"run"
                stage=bound(run,dict(job=job),False)
                write(root/job/"preflight/RUN_CONTRACT.json",{"job":job})
                files=[]
                for key in ("BASELINE_REPLAY_AUDIT","FROZEN_WEIGHT_AUDIT","MEMORY_RUNTIME_REPORT"):
                    filename=key+".json"
                    write(run/filename,{})
                    files.append(filename)
                for w in WEATHER:
                    where=run/w
                    cid=bound(where,dict(weather=w),False)
                    choices={n:{t:dict(all=[1,0,0,0],active=[1,0,0,0],positive=[1,0,0,0],negative=[0,0,0,0])
                                for t in ("cls","reg")}|dict(different_at_positive=0,different_all=0)
                             for n in names}
                    row=dict(frame=["s","f"],index=0,arms=dict.fromkeys(names,a),mechanism=initial|dict(choices=choices),
                             targets=[dict(id="a",distance=35.,lidar=[1],radar=[1])])
                    names_to_seal=["frames/0000.json.gz","METRICS.json"]
                    if job=="E2":
                        raw={}
                        for t in ("cls","reg"):
                            options=dict(gain=np.array([[0.,.3,.1,.1]]),legal=np.ones((1,4),bool),
                                         logits=np.array([[2.,1.,1.,1.]]),positive=np.ones(1,bool))
                            raw.update({f"{t}_{k}":v for k,v in options.items()})
                        name="utility/0000.npz"
                        store_vectors(where/name,raw)
                        row["detail_sha256"]=digest(where/name)
                        names_to_seal.append(name)
                    payload(where/names_to_seal[0],dict(key=dict(contract=cid),payload=row))
                    write(where/"METRICS.json",dict(scores=summarize_records(where,"run",w,[row])))
                    seal(where,cid,names_to_seal)
                    files.append(f"{w}/COMPLETE.json")
                seal(run,stage,files)
            report(root,root/"D",info)
            index=read(root/"REPORT_INDEX.json")
            self.assertEqual(index["complete"],["E1","E2"])
            self.assertIn("E2_UTILITY_PREDICTABILITY.csv",index["files"])
            self.assertIn("E1_TASK_CONTRAST.csv",index["files"])
            decision=read(root/"RESEARCH_DECISION.json")
            self.assertEqual(decision["E1"]["oracle_vs_fixed00_pp"],0)
            self.assertFalse(decision["E2"]["bias_exceeds_00_with_no_higher_regret"])


if __name__=="__main__":
    boot(REPO/"v2xr_official_repro/upstream")
    torch.set_num_threads(1)
    unittest.main()
