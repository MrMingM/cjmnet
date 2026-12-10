"""Observe native dual-modal samples and trace LiDAR labels without changing student inputs."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import torch

from gspr_context_propagation_a7.common import array_sha, patched
from gspr_context_propagation_a7.target_protection import native_slots
from gspr_stage2_supervision_validation.labelled_training_dataset import labels_for_slots
from gspr_stage2_supervision_validation.source_label_audit import colour_tags
from scorw_diagnostics.voxel_trace import Tracer
from v2xr_lidar_radar_baseline.empty_input import allow_empty_observations

from .common import identity,read,require

SUFFIX={"clean":"","fog":"_fog_0.060","snow":"_snow_2.5_2.0"}
FIELDS=("voxel_coords","voxel_features","voxel_num_points")


class CloudTrace:
    def __init__(self,native,source):
        self.native=native
        self.source=source
        self.state={}
        self.tracer=Tracer(native.pre_processor)

    def read_item(self,index):
        from gspr_e01.adapters import pair_key
        from opencood.data_utils.datasets.opv2v import intermediate_fusion_dataset as module
        from opencood.utils import pcd_utils

        native=self.native
        car,retrieve,fov=native.get_item_single_car,native.retrieve_base_data,native.mask_ego_fov_flag
        read_pcd,shuffle=pcd_utils.pcd_to_np,module.shuffle_points
        received,active,attempts={},[],[]

        def observed_read(path,*args,**kwargs):
            p=Path(path).absolute()
            root=self.source["path"]
            if "test" in p.resolve(strict=True).parts:
                raise ValueError("Unexpected test input")
            key=p.relative_to(root).as_posix()
            sha=self.source["hashes"][key]
            require(p,sha)
            value=read_pcd(path,*args,**kwargs)
            if kwargs.get("get_weather",False):
                pair,w=pair_key(p)
                xyz,green=value
                labels,_=colour_tags(xyz,green,w,self.source["levels"][w])
                received[id(xyz)]=(xyz,labels,w)
                attempts[-1]["lidar"].append(dict(pair=pair,weather=w,sha=sha))
            else:
                attempts[-1]["radar"].append(dict(path=key,sha=sha))
            return value

        def observed_get(i,*a,**kw):
            received.clear()
            active.clear()
            attempts.append(dict(index=int(i),lidar=[],radar=[]))
            result=retrieve(i,*a,**kw)
            for car in result[0].values():
                raw,labels,_=received[id(car["lidar_np"])]
                if car["time_delay"] or not np.array_equal(car["de_lidar_np"],raw[labels==1]):
                    raise ValueError("Live LiDAR source channel or synchronous geometry changed")
            return result

        def observed_shuffle(points):
            state=self.state
            if state.get("phase")!="shuffle" or points is not state.get("raw"):
                return shuffle(points)
            replay=np.random.RandomState(0)
            replay.set_state(np.random.get_state())
            ids=replay.permutation(len(points))
            got=shuffle(points)
            if not np.array_equal(got,points[ids]):
                raise ValueError("Native LiDAR row shuffle changed")
            state.update(ids=ids,phase="range")
            return got

        def filter_at(native_filter,phase,next_phase):
            def run(points,*args):
                got=native_filter(points,*args)
                if self.state.get("phase")==phase:
                    tagged=np.column_stack((points,self.state["ids"].astype(points.dtype)))
                    selected=native_filter(tagged,*args)
                    if not np.array_equal(selected[:,:4],got):
                        raise ValueError(f"Native LiDAR trace diverged in {phase}")
                    self.state.update(ids=selected[:,4].astype(np.int64),phase=next_phase)
                return got
            return run

        def observed_fov(selected,points,ego):
            got=fov(selected,points,ego)
            if self.state.get("phase")=="fov":
                raw=self.state["raw"]
                ids=self.state["ids"]
                matrix=selected["params"]["transformation_matrix"]
                xyz=module.box_utils.project_points_by_matrix_torch(raw[ids,:3],matrix)
                if not np.allclose(xyz,points[:,:3],rtol=0,atol=3e-5) or not np.array_equal(raw[ids,3],points[:,3]):
                    raise ValueError("Native projected LiDAR does not match original point IDs")
                tag=fov(selected,np.column_stack((points,ids.astype(points.dtype))),ego)
                if not np.array_equal(tag[:,:4],got):
                    raise ValueError("Field-of-view trace changed native input")
                self.state.update(ids=tag[:,4].astype(np.int64),phase="done",points=got)
            return got

        def observed_car(selected,*args):
            raw,labels,w=received[id(selected["lidar_np"])]
            if len(raw)>=2**24 or selected["time_delay"]:
                raise ValueError("Cannot trace exact synchronous LiDAR row identities")
            self.state.update(raw=raw,phase="shuffle")
            result=car(selected,*args)
            if self.state["phase"]!="done" or self.state["points"] is not result["projected_lidar"]:
                raise ValueError("Native patched reader fabricated or replaced LiDAR")
            l,r=(result[f"processed_{k}_features"] for k in ("lidar","radar"))
            if len(l["voxel_num_points"]):
                packed=native_slots(native.pre_processor,self.tracer,self.state["points"],self.state["ids"])
                if any(not np.array_equal(l[k],packed.features[k]) for k in FIELDS):
                    raise ValueError("Traced LiDAR differs from slots sent to the network")
                tags=labels_for_slots(labels,self.state["points"],self.state["ids"],packed)
            else:
                if any(len(l[k]) for k in FIELDS):
                    raise ValueError("Empty native LiDAR features disagree")
                tags=np.empty(l["voxel_features"].shape[:2],np.int8)
            active.append(dict(cav=str(selected["id"]),weather=w,lidar=l,radar=r,labels=tags,
                               sensor_xy=np.asarray(selected["params"]["transformation_matrix"])[:2,3].tolist()))
            self.state.clear()
            return result

        def augmentation(*args,**kwargs):
            raise ValueError("The frozen official path unexpectedly invoked world augmentation")

        with ExitStack() as stack:
            for obj,key,func in ((pcd_utils,"pcd_to_np",observed_read),(native,"retrieve_base_data",observed_get),
                                  (native,"get_item_single_car",observed_car),(native,"mask_ego_fov_flag",observed_fov),
                                  (module,"shuffle_points",observed_shuffle),
                                  (module,"mask_points_by_range",filter_at(module.mask_points_by_range,"range","self")),
                                  (module,"mask_ego_points",filter_at(module.mask_ego_points,"self","fov")),
                                  (native.data_augmentor,"forward",augmentation)):
                stack.enter_context(patched(obj,key,func))
            result=native[index]
        expected=[True]+[False]*(len(active)-1)
        if not attempts or not active or result["ego"]["ego_flag"]!=expected or result["ego"]["cav_num"]!=len(active):
            raise ValueError("Trace CAV/ego order or retry ledger differs")
        return result,active,attempts


class Dataset:
    def __init__(self,hypes,info,split,weather="clean",indices=None):
        from gspr_e01.adapters import install_sampler
        from opencood.data_utils.datasets import build_dataset

        p=info["paths"]
        train=split=="train"
        config=deepcopy(hypes)
        config.update(train_sim=train,eval_sim=not train and weather!="clean",
                      sim_weather=SUFFIX[weather] or SUFFIX["fog"])
        self.native=build_dataset(config,visualize=False,train=train)
        if not (self.native.use_Lidar and self.native.use_Radar and self.native.proj_first and self.native.fov
                and not self.native.use_DeLidar and not self.native.async_flag and self.native.max_cav==7):
            raise ValueError("Expected the reviewed synchronous official LR0 data flags")
        allow_empty_observations(self.native)
        self.sampling=install_sampler(self.native,"T2",Path(p["runtime"])/"opencood/data_utils/datasets/opv2v/basedataset.py") if train else None
        if train and self.sampling!=info["sampling"]:
            raise ValueError("Official T2 implementation differs from accepted history")
        catalog=read(Path(p["train"])/"manifest.json" if train else p["val_manifest"])
        folder=(Path(p["train"])/"train" if train else Path(p["validation"])).absolute()
        self.keys=[]
        if len(self.native.scenario_database)!=len(catalog["scenes"]):
            raise ValueError("Native scene roster differs")
        for s,scene in enumerate(catalog["scenes"]):
            db=self.native.scenario_database[s]
            if list(db)!=scene["agents"] or not db[scene["ego"]]["ego"]:
                raise ValueError("Native CAV order differs")
            for car,stream in db.items():
                if [t for t in stream if t!="ego"]!=scene["timestamps"]:
                    raise ValueError("Native timestamps differ")
                for t in scene["timestamps"]:
                    stem=folder/scene["scene"]/car/t
                    r=stream[t]
                    if Path(r["lidar"])!=Path(str(stem)+SUFFIX[weather]+".pcd") or Path(r["radar"])!=Path(str(stem)+"_radar.pcd"):
                        raise ValueError("Native sensor paths differ from frozen pairing")
            self.keys.extend((scene["scene"],t) for t in scene["timestamps"])
        if len(self.native)!=len(self.keys):
            raise ValueError("Frame inventory differs")
        self.tracer=CloudTrace(self.native,dict(path=folder,hashes={x["relative"]:x["sha256"] for x in catalog["files"]},
                                              levels=info["levels"] if train else dict.fromkeys(SUFFIX)))
        self.indices=indices
        self.training=train
        self.validation_seed=info["config"]["validation_seed"]

    def __len__(self):
        return len(self.keys) if self.indices is None else len(self.indices)

    def __getitem__(self,index):
        index=index if self.indices is None else self.indices[index]
        if not self.training:
            self.seed_validation_frame(index)
        item,active,attempts=self.tracer.read_item(index)
        return item,active,dict(requested=index,frame=self.keys[attempts[-1]["index"]],attempts=attempts,
                                roster=[r["cav"] for r in active],weather=[r["weather"] for r in active])

    def seed_validation_frame(self,index):
        seed=self.validation_seed+index
        random.seed(seed)
        np.random.seed(seed)

    def parity(self,index):
        """Check a traced read against the native T2/empty-slot path at equal RNG state."""
        actual_index=index if self.indices is None else self.indices[index]
        original=(random.getstate(),np.random.get_state())
        try:
            if not self.training:
                self.seed_validation_frame(actual_index)
            a=self.native[actual_index]
            after_native=(random.getstate(),np.random.get_state())
            random.setstate(original[0])
            np.random.set_state(original[1])
            b,rows,ledger=self[index]
            after_trace=(random.getstate(),np.random.get_state())
            if (after_native[0]!=after_trace[0] or after_native[1][0]!=after_trace[1][0]
                    or not np.array_equal(after_native[1][1],after_trace[1][1])
                    or after_native[1][2:]!=after_trace[1][2:]):
                raise ValueError("Tracing changed the native weather or LiDAR shuffle RNG")
            ca,cb=(self.native.collate_batch_train([x]) if self.training else self.native.collate_batch_test([x])
                   for x in (a,b))
            def verify(x,y):
                if isinstance(x,torch.Tensor):
                    return torch.equal(x,y)
                if isinstance(x,np.ndarray):
                    return np.array_equal(x,y)
                if isinstance(x,dict):
                    return x.keys()==y.keys() and all(verify(x[k],y[k]) for k in x)
                if isinstance(x,(list,tuple)):
                    return len(x)==len(y) and all(verify(v,w) for v,w in zip(x,y))
                return x==y
            for key in ("processed_lidar","processed_radar","record_len","label_dict","object_bbx_center",
                        "object_bbx_mask","object_ids","pairwise_t_matrix","ego_flag"):
                if not verify(ca["ego"][key],cb["ego"][key]):
                    raise ValueError(f"Tracing changed native {key}")
            return dict(index=actual_index,ledger=ledger,cars=len(rows),identical=True)
        finally:
            random.setstate(original[0])
            np.random.set_state(original[1])

    def collate(self,samples):
        native,rows,audit=zip(*samples,strict=True)
        result=(self.native.collate_batch_train if self.training else self.native.collate_batch_test)(list(native))
        ego=result["ego"]
        if ego["record_len"].tolist()!=[len(r) for r in rows]:
            raise ValueError("Official collation changed vehicle grouping")
        flat=[r for sc in rows for r in sc]
        arrays=[]
        for k in ("lidar","radar"):
            features=ego["processed_"+k]
            for field in FIELDS:
                expected=np.concatenate([np.pad(r[k][field],((0,0),(1,0)),constant_values=i)
                                         if field=="voxel_coords" else r[k][field] for i,r in enumerate(flat)])
                if not np.array_equal(expected,features[field].numpy()):
                    raise ValueError(f"Native collation differs for {k}/{field}")
                arrays.append(expected)
        labels=np.concatenate([r["labels"] for r in flat])
        arrays.extend(ego[k].numpy() for k in ("record_len","object_bbx_center","object_bbx_mask"))
        arrays.extend(v.numpy() for _,v in sorted(ego["label_dict"].items()))
        signature=identity(dict(inputs=array_sha(*arrays),labels=array_sha(labels),events=list(audit)))
        return result,torch.from_numpy(labels),dict(batch=signature,samples=list(audit)),None if self.training else rows
