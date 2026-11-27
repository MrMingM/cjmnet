"""Frozen source selection and budget rules, shared by prechecks and inference."""
from itertools import combinations

import numpy as np
import torch

from v2xr_radar_source_audit.interventions import require


def mask_radar(ego, slots):
    radar = ego["processed_radar"]
    n = int(ego["record_len"].sum())
    require(len(set(slots)) == len(slots) and all(0 <= s < n for s in slots), "Invalid kept slots")
    coords = radar["voxel_coords"][:, 0].long()
    require(not len(coords) or ((coords >= 0) & (coords < n)).all().item(), "Invalid Radar voxel ID")
    if len(slots) == n:
        return ego
    chosen = torch.zeros(n, device=coords.device, dtype=torch.bool)
    chosen[list(slots)] = True
    keep = chosen[coords]
    return dict(ego, processed_radar={k:v[keep] for k,v in radar.items()})


def conditions(ids, counts, ego):
    all_slots = tuple(range(len(ids)))
    neighbors = tuple(s for s in all_slots if s != ego)
    live = sorted((s for s in neighbors if counts[s]), key=lambda s:(-counts[s], ids[s]))
    modes = {"R0": all_slots, "R1": (), "R2": (ego,), "R3": neighbors}
    for s in neighbors:
        modes[f"R4/{ids[s]}"] = tuple(sorted((ego,s)))
        modes[f"R5/{ids[s]}"] = tuple(t for t in all_slots if t != s)
    modes["R4"] = modes[f"R4/{ids[live[0]]}"] if live else (ego,)
    pair = None
    if counts[ego] and live:
        pair = (ego,live[0])
    elif not counts[ego]:
        if live:
            modes["R6/anchor"] = (live[0],)
        if len(live) >= 2:
            pair = (live[0],live[1])
            for s in live[1:]:
                modes[f"R6/{ids[s]}"] = tuple(sorted((live[0],s)))
    if pair is not None:
        modes.update(single=(pair[0],), double=tuple(sorted(pair)))
    return modes, pair


def screen_indices(keys):
    by = {}
    for i,key in enumerate(keys):
        by.setdefault(key[0],[]).append(i)
    require(len(by)==6 and all(len(v)>=20 for v in by.values()), "Expected six validation scenes")
    selected = []
    for v in by.values():
        for j in np.linspace(0,len(v)-5,4,dtype=int):
            selected.extend(v[j:j+5])
    require(len(set(selected))==120,"Wrong screen frame count")
    return set(selected)


def real_voxel_points(radar, n):
    xyz = radar["voxel_features"].detach().cpu().numpy()
    counts = radar["voxel_num_points"].detach().cpu().numpy()
    slots = radar["voxel_coords"][:,0].detach().cpu().numpy()
    result=[]
    for s in range(n):
        sel=slots==s
        v=xyz[sel][np.arange(xyz.shape[1])[None,:]<counts[sel,None]]
        result.append(v[np.lexsort(v.T[::-1])].copy())
    return result


def balanced_sample(points, pair, seed):
    a,b=pair
    half=min(256,len(points[a])//2,len(points[b]))
    if half == 0:
        return None
    rng=np.random.default_rng(seed)
    def sample(i,k):
        return points[i][np.sort(rng.choice(len(points[i]),size=k,replace=False))]
    one={a:sample(a,2*half)}
    two={a:sample(a,half),b:sample(b,half)}
    return one,two,2*half


def revoxel(preprocessor, original, sample):
    empty=original["voxel_features"].detach().cpu().numpy()[:0]
    counts=original["voxel_num_points"].detach().cpu().numpy()[:0]
    coords=original["voxel_coords"].detach().cpu().numpy()[:0,1:]
    n=max(sample)+1
    data=[preprocessor.preprocess(np.ascontiguousarray(sample[i])) if i in sample else
          dict(voxel_features=empty,voxel_num_points=counts,voxel_coords=coords) for i in range(n)]
    result=preprocessor.collate_batch(data)
    kept={int(i):int(result["voxel_num_points"][result["voxel_coords"][:,0]==i].sum())
          for i in result["voxel_coords"][:,0].unique().tolist()}
    return result, kept


def describe(boxes, source, origins, pair):
    from opencood.pcdet_utils.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from v2xr_griq_experiments.features import occupied
    if not len(boxes):
        return []
    reorder=np.ascontiguousarray(boxes[:,[0,1,2,5,4,3,6]],dtype=np.float32)
    masks=[np.asarray(points_in_boxes_cpu(np.ascontiguousarray(x[:,:3]),reorder),dtype=bool)
           if len(x) else np.zeros((len(boxes),0),bool) for x in source]
    result=[]
    for i,box in enumerate(boxes):
        assigned=[p[m[i],:3] for p,m in zip(source,masks,strict=True)]
        cells=[occupied(v) for v in assigned]
        delta=box[:2]-origins[:,:2]
        dist=np.linalg.norm(delta,axis=1)
        x=dict(points=list(map(len,assigned)),coverage=list(map(len,cells)),distance=dist.tolist())
        if pair is not None:
            a,b=pair
            x["union"]=len(cells[a]|cells[b])
            x["new"]=len(cells[b]-cells[a])
            denom=dist[a]*dist[b]
            x["angle"]=float(np.arccos(np.clip(delta[a]@delta[b]/denom,-1.,1.))) if denom>1e-6 else None
        result.append(x)
    return result
