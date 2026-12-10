"""Verified sensor coordinates and interventions on the frozen native LiDAR PFN."""
import ast
from contextlib import ExitStack
import inspect
import textwrap
from types import MethodType
from time import perf_counter

import numpy as np
import torch

from gspr_context_propagation_a7.common import patched
from gspr_evidential_geometry_cooperation.models.degradation_encoder import masses
from gspr_observation_guided_center_reconstruction.operators import recenter
from v2xr_conditional_task_utility import data as native_data

ARMS=("Base","UnitWeight","NoRecenter","UnitNoRecenter","NaivePeak","EvidenceCappedPeak",
      "NonNoiseRetention","SparseEvidenceRetention","TrueSensorCoord","TrueSensorCoordWeightOnly")
STAGES=("linear","bn","relu","pool")


def invert_slots(vox, ids, raw, transform):
    """Row-vector form of the rigid sensor-to-ego inverse, audited against raw point IDs."""
    q=np.asarray(transform,dtype=np.float64)
    if q.shape!=(4,4) or not np.isfinite(q).all() or not np.allclose(q[3],[0,0,0,1],atol=1e-9):
        raise ValueError("Invalid native homogeneous sensor transform")
    rot,t=q[:3,:3],q[:3,3]
    if not np.allclose(rot.T@rot,np.eye(3),rtol=0,atol=1e-6) or abs(np.linalg.det(rot)-1)>1e-6:
        raise ValueError("Native sensor matrix is not a rigid rotation")
    physical=ids>=0
    p=vox[physical,:3].astype(np.float64)
    r=(p-t)@rot
    present=raw[ids[physical]]
    if not np.array_equal(vox[physical,3],present[:,3]):
        raise ValueError("Sensor source identity changed intensity")
    raw_error=float(np.abs(r-present[:,:3]).max(initial=0))
    round_trip=float(np.abs(r@rot.T+t-p).max(initial=0))
    if raw_error>5e-5 or round_trip>1e-6:
        raise ValueError(f"Sensor slot inverse/round-trip differs: {raw_error} / {round_trip} m")
    xyz=np.zeros(vox.shape[:2]+(3,),dtype=vox.dtype)
    xyz[physical]=r
    return xyz,dict(raw_xyz_max_m=raw_error,roundtrip_max_m=round_trip,physical_slots=int(physical.sum()))


class SensorTrace(native_data.CloudTrace):
    """Tap the native per-car transform and D-series exact source-slot IDs."""
    def read_item(self,index):
        native=self.native
        car=native.get_item_single_car
        slots=native_data.native_slots
        traced=[]

        def observed_car(selected,*args):
            result=car(selected,*args)
            transform=np.asarray(selected["params"]["transformation_matrix"],dtype=np.float64).copy()
            raw=selected["lidar_np"]
            v=result["processed_lidar_features"]["voxel_features"]
            xyz,audit=invert_slots(v,np.full(v.shape[:2],-1),raw,transform) if not len(v) else (None,None)
            traced.append(dict(cav=str(selected["id"]),transform=transform,raw=raw,xyz=xyz,audit=audit))
            return result

        def observed_slots(pre,tracer,points,ids):
            packed=slots(pre,tracer,points,ids)
            current=traced[-1]
            if current["xyz"] is not None:
                raise ValueError("Multiple ID projections for one per-car LiDAR stream")
            current["xyz"],current["audit"]=invert_slots(packed.features["voxel_features"],packed.ids,
                                                         current["raw"],current["transform"])
            return packed

        with patched(native,"get_item_single_car",observed_car),patched(native_data,"native_slots",observed_slots):
            result,active,attempts=super().read_item(index)
        if len(attempts)!=1 or len(traced)!=len(active) or not np.allclose(traced[0]["transform"],np.eye(4),rtol=0,atol=1e-6):
            raise ValueError("Unexpected validation retry, ego transform or CAV roster")
        for a,b in zip(active,traced,strict=True):
            if a["cav"]!=b["cav"] or not np.allclose(a["sensor_xy"],b["transform"][:2,3]):
                raise ValueError("Transform does not match inherited CAV order")
            if b["xyz"] is None or b["xyz"].shape!=a["lidar"]["voxel_features"].shape[:2]+(3,):
                raise ValueError("Missing sensor coordinates for a native LiDAR slot")
            a.update(sensor_xyz=b["xyz"],sensor_matrix=b["transform"].tolist(),sensor_audit=b["audit"])
        return result,active,attempts


def attach_sensor_trace(dataset):
    dataset.tracer=SensorTrace(dataset.native,dataset.tracer.source)


def registered_xyz(ego,rows):
    coords=ego["processed_lidar"]["voxel_coords"].cpu().numpy()
    positions=np.concatenate([np.full(len(r["sensor_xyz"]),i,dtype=coords.dtype) for i,r in enumerate(rows)])
    if not np.array_equal(coords[:,0],positions) or ego["record_len"].tolist()!=[len(rows)]:
        raise ValueError("Sensor coordinate roster differs from the collated detector input")
    return torch.as_tensor(np.concatenate([r["sensor_xyz"] for r in rows]),device=ego["record_len"].device)


def transformed_method(method, edit, extra=None):
    func=method.__func__
    tree=ast.parse(textwrap.dedent(inspect.getsource(func)))
    if len(tree.body)!=1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Unexpected frozen method source structure")
    definition=tree.body[0]
    edit(definition)
    env=func.__globals__.copy()
    env.update(extra or {})
    exec(compile(ast.fix_missing_locations(tree),inspect.getsourcefile(func),"exec"),env)
    return MethodType(env[definition.name],method.__self__)


def sensor_method(model):
    def edit(f):
        f.args.args.append(ast.arg(arg="sensor_xyz"))
        found=[]
        for s in f.body:
            name=s.targets[0].id if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name) else None
            if name in ("ranges","elevation"):
                prior=ast.unparse(s.value)
                if name=="ranges" and prior!="torch.linalg.vector_norm(xyz, dim=-1)":
                    raise ValueError("Range source changed")
                if name=="elevation" and prior!="torch.atan2(xyz[..., 2], torch.linalg.vector_norm(xyz[..., :2], dim=-1).clamp_min(0.001)) / (math.pi / 2)":
                    raise ValueError("Elevation source changed")
                s.value=ast.parse(prior.replace("xyz","sensor_xyz"),mode="eval").body
                found.append(name)
        if found!=["ranges","elevation"]:
            raise ValueError("Unrecognized GSPR distance/angle entry points")
    if model.ring_index is not None:
        raise ValueError("Expected the archived no-ring GSPR contract")
    return transformed_method(model.forward,edit)


def record_pfn(layer,tap):
    """Observe actual tensors after each stage, including the concatenated Linear chunks."""
    triggers={
        "torch.backends.cudnn.enabled = False":("linear","x",False),
        "torch.backends.cudnn.enabled = True":("bn","x",False),
        "x = F.relu(x)":("relu","x",True),
        "x_max = torch.max(x, dim=1, keepdim=True)[0]":("pool","x_max",True),
    }
    def edit(f):
        body=[]
        found=[]
        for s in f.body:
            code=ast.unparse(s)
            value=triggers.get(code)
            if value and not value[2]:
                body.extend(ast.parse(f"_e_tap({value[0]!r}, {value[1]})").body)
                found.append(value[0])
            body.append(s)
            if value and value[2]:
                body.extend(ast.parse(f"_e_tap({value[0]!r}, {value[1]})").body)
                found.append(value[0])
        if tuple(found)!=STAGES:
            raise ValueError("Native PFN stages changed")
        f.body=body
    return transformed_method(layer.forward,edit,{"_e_tap":tap})


def weights(point,floor):
    r,valid=point["point_reliability"],point["point_valid_mask"]
    bn=masses(point["point_evidence"],valid)[1]
    nonnoise=torch.where(valid,floor+(1-floor)*(1-bn),0.)
    peak=r.masked_fill(~valid,0.).amax(1,keepdim=True)
    naive=torch.where(peak>0,r/peak.clamp_min(torch.finfo(r.dtype).tiny),0.)
    unit=valid.to(r)
    out=dict(UnitWeight=unit,NoRecenter=r,UnitNoRecenter=unit,NaivePeak=naive,
             EvidenceCappedPeak=naive*nonnoise.amax(1,keepdim=True),NonNoiseRetention=nonnoise,
             SparseEvidenceRetention=torch.where(valid.sum(1,keepdim=True)<=2,nonnoise,r))
    if any(not w.isfinite().all() or ((w<0)|(w>1)).any() or w[~valid].any() for w in out.values()):
        raise ValueError("Invalid frozen point weights")
    return out


def tap_buffer(layer,valid):
    values={}
    def tap(stage,x):
        if stage in values or x.shape[0]!=len(valid):
            raise ValueError("PFN calls do not match the original pillar order")
        values[stage]=x.float().norm(dim=-1).squeeze(1).cpu().numpy() if stage=="pool" else x.float().norm(dim=-1).cpu().numpy()
        if stage=="relu":
            winner=x.argmax(1)
            good=valid.gather(1,winner)
            strict=x.masked_fill(~valid[...,None],-torch.inf).amax(1) < x.masked_fill(valid[...,None],-torch.inf).amax(1)
            values.update(winner=winner.short().cpu().numpy(),padding=~good.cpu().numpy(),
                          strict_padding=strict.cpu().numpy(),nonzero=(x.amax(1)>0).sum(1).cpu().numpy())
    return values,patched(layer,"forward",record_pfn(layer,tap))


class FrozenD1:
    """Run native D1 once, caching unedited decoration and projected Radar scatter."""
    def __init__(self,model,ego,rows,probe):
        self.net=model.native
        self.lidar=ego["processed_lidar"]
        self.vox=self.lidar["voxel_features"]
        self.record=ego["record_len"]
        self.layer=self.net.lidar_pillar_vfe.pfn_layers[0]
        if len(self.net.lidar_pillar_vfe.pfn_layers)!=1 or not self.layer.last_vfe or not self.layer.use_norm:
            raise ValueError("Unexpected native D1 PFN layout")
        self.absolute=self.net.lidar_pillar_vfe.use_absolute_xyz
        self.valid=torch.arange(self.vox.shape[1],device=self.vox.device)[None]<self.lidar["voxel_num_points"][:,None]
        self.deco=None
        scatter=[]
        sync=torch.cuda.synchronize if self.vox.is_cuda else lambda: None
        def decoration(_,args):
            self.deco=args[0]
        def observe_scatter(_,args,out):
            scatter.append(out["spatial_features"])
        with ExitStack() as stack:
            stack.callback(self.layer.register_forward_pre_hook(decoration).remove)
            stack.callback(self.net.scatter.register_forward_hook(observe_scatter).remove)
            self.base_detail={}
            if probe and len(self.vox):
                self.base_detail,ctx=tap_buffer(self.layer,self.valid)
                stack.enter_context(ctx)
            sync()
            started=perf_counter()
            self.base=model(ego)
            sync()
            self.base_seconds=perf_counter()-started
        if len(scatter)!=2 or (self.deco is None)!= (not len(self.vox)):
            raise ValueError("D1 forward did not expose the expected LiDAR and Radar stages")
        self.radar=scatter[-1]
        self.pool_base=self.base_detail.get("pool",np.empty(0))
        self.point=self.base["point"]
        self.sensor=registered_xyz(ego,rows)
        started=perf_counter()
        self.corrected=(sensor_method(model.gspr)(self.vox,self.lidar["voxel_num_points"],self.lidar["voxel_coords"],self.sensor)
                        if len(self.vox) else self.point)
        sync()
        self.sensor_seconds=perf_counter()-started
        if probe and len(self.vox) and tuple(k for k in self.base_detail if k in STAGES)!=STAGES:
            raise ValueError("Missing baseline PFN stage")
        if not torch.equal(self.point["point_valid_mask"],self.valid) or not torch.equal(self.corrected["point_valid_mask"],self.valid):
            raise ValueError("Frozen GSPR valid-slot mask changed")
        self.weights=weights(self.point,model.gspr.reliability_floor)

    def encoding(self,name):
        w=self.weights.get(name,self.corrected["point_reliability"])
        decorated=self.deco*w[...,None]
        if name not in ("NoRecenter","UnitNoRecenter"):
            r=(self.corrected if name=="TrueSensorCoord" else self.point)["point_reliability"]
            decorated=recenter(decorated,self.vox,self.valid,r,self.absolute)
        return decorated

    def intervene(self,name,probe=False,predict=True):
        if not len(self.vox):
            return self.base["prediction"],{}
        audit={}
        with ExitStack() as stack:
            if probe:
                audit,ctx=tap_buffer(self.layer,self.valid)
                stack.enter_context(ctx)
            encoded=self.layer(self.encoding(name)).reshape(-1,64)
        audit["pool"]=encoded.float().norm(dim=-1).cpu().numpy()
        if not predict:
            return None,audit
        ret=self.net.scatter(dict(self.lidar,record_len=self.record,pillar_features=encoded))
        features=self.net.backbone(dict(spatial_features=torch.cat((ret["spatial_features"],self.radar),1),
                                        record_len=self.record))["spatial_features_2d"]
        return dict(psm=self.net.cls_head(features),rm=self.net.reg_head(features)),audit
