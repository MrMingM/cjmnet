"""Point, pillar and false-positive observations on unchanged native input slots."""
import itertools

import numpy as np

from gspr_evidential_geometry_cooperation.models.degradation_encoder import centroid, masses
from gspr_observation_guided_center_reconstruction.targets import point_membership

DISTANCES=("0-20","20-40","40-60","60-100","100+")
POINTS=("1","2","3-5","6-20","21+")
HIST_STEPS={"r":.001,"br":.001,"bn":.001,"u":.001}
HIST_STEPS.update({f"sensor_{k}":step for k,step in tuple(HIST_STEPS.items())})


def hit_ids(arm):
    return {str(p["object_id"]) for p in arm["fixed"]["0.7"]["pairs"]}


def bins(x):
    return np.searchsorted((20,40,60,100),x,side="right")


def value_stats(values,step=None):
    values=np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite point or pillar diagnostic")
    row={"n":int(values.size),"sum":float(values.sum(dtype=np.float64))}
    if step is not None and values.size:
        levels,counts=np.unique(np.minimum((values/step).astype(np.int64),round(1/step)),return_counts=True)
        row["hist"]=list(zip(levels.tolist(),counts.tolist(),strict=True))
    return row


class Cohort:
    def __init__(self,frame,labels,gt,old_d0,old_d1):
        self.voxel=frame.vox.cpu().numpy()
        self.sensor=frame.sensor.cpu().numpy()
        self.valid=frame.valid.cpu().numpy()
        self.labels=np.asarray(labels)
        if self.labels.shape!=self.valid.shape or (self.labels[~self.valid]>=0).any():
            raise ValueError("Native padding entered point source cohorts")
        self.known=self.valid & np.isin(self.labels,[0,1])
        self.retained=self.known & (self.labels==1)
        self.added=self.known & (self.labels==0)
        self.n=self.valid.sum(1)
        self.pcount=np.searchsorted((1,2,5,20),self.n,side="left")
        self.rs=np.linalg.norm(self.sensor,axis=-1)
        self.re=np.linalg.norm(self.voxel[...,:3],axis=-1)
        self.es=np.degrees(np.arctan2(self.sensor[...,2],np.linalg.norm(self.sensor[...,:2],axis=-1).clip(1e-3)))
        self.ee=np.degrees(np.arctan2(self.voxel[...,2],np.linalg.norm(self.voxel[...,:2],axis=-1).clip(1e-3)))
        d0,d1=hit_ids(old_d0),hit_ids(old_d1)
        names=("lost_D0_D1","common","recovered_D1")
        outcomes=(d0-d1,d0&d1,d1-d0)
        masks={k:np.zeros(self.valid.shape,bool) for k in names}
        target_distance={k:np.full(self.valid.shape,np.inf,dtype=np.float32) for k in names}
        inside=np.zeros(self.valid.shape,bool)
        positions=np.flatnonzero(self.valid)
        pts=self.voxel[self.valid]
        boxes=np.asarray([g["box"] for g in gt]).reshape(-1,7)
        for row,box,loc in zip(gt,boxes,point_membership(pts,boxes),strict=True):
            id_=str(row["object_id"])
            p=positions[loc]
            inside.flat[p]=True
            for name,ids in zip(names,outcomes,strict=True):
                if id_ in ids:
                    masks[name].flat[p]=True
                    v=target_distance[name]
                    v.flat[p]=np.minimum(v.flat[p],np.linalg.norm(box[:2]))
        self.pure=self.added.any(1)&(self.added.sum(1)==self.n)
        mixed=self.retained.any(1)&self.added.any(1)
        self.masks=masks|dict(mixed=self.valid&mixed[:,None],pure_added=self.valid&self.pure[:,None],
                              outside_retained=self.retained&~inside,known_slots=self.known)
        self.target_distance=target_distance
        self.overlap={}
        for a,b in itertools.combinations_with_replacement(self.masks,2):
            self.overlap[f"{a}/{b}"]=int((self.masks[a].any(1)&self.masks[b].any(1)).sum())

    def strata(self):
        sb,eb=bins(self.rs),bins(self.re)
        for name,mask in self.masks.items():
            if not mask.any():
                continue
            arrays=[("sensor_point_3d",sb),("ego_point_3d",eb)]
            if name in self.target_distance:
                arrays.append(("ego_target_xy",bins(self.target_distance[name])))
            for source,known in (("retained",self.retained),("added",self.added)):
                selected=mask&known
                if not selected.any():
                    continue
                for axis,distance in arrays:
                    coords=np.stack(np.broadcast_arrays(self.pcount[:,None],distance),-1)[selected]
                    for p,d in np.unique(coords,axis=0):
                        keep=selected&(self.pcount[:,None]==p)&(distance==d)
                        yield dict(group=name,source=source,points=POINTS[p],axis=axis,distance=DISTANCES[d]),keep


def evidence(output):
    valid=output["point_valid_mask"]
    br,bn,u=masses(output["point_evidence"],valid)
    return {k:v.cpu().numpy() for k,v in zip(("r","br","bn","u"),
            (output["point_reliability"],br,bn,u),strict=True)}


def measurements(frame,cohort,unit,rows):
    if not cohort.valid.any():
        return dict(point=[],pfn=[],coord=[],recenter=[],overlap=cohort.overlap,
                    transforms=[dict(cav=r["cav"],matrix=r["sensor_matrix"],**r["sensor_audit"]) for r in rows])
    values,altered=evidence(frame.point),evidence(frame.corrected)
    original=centroid(frame.vox[...,:3],frame.valid)
    r=frame.point["point_reliability"]
    weighted=centroid(frame.vox[...,:3],frame.valid,r)
    shift=(original-weighted).norm(dim=-1).view(-1).cpu().numpy()
    residual=((original-weighted)*r[...,None]).norm(dim=-1).cpu().numpy()
    original,weighted=(x[:,0].cpu().numpy() for x in (original,weighted))
    local_before=np.linalg.norm(cohort.voxel[...,:3]-original[:,None,:],axis=-1)
    local_after=np.linalg.norm(cohort.voxel[...,:3]-weighted[:,None,:],axis=-1)
    out=dict(point=[],pfn=[],coord=[],recenter=[],overlap=cohort.overlap,
             transforms=[dict(cav=x["cav"],matrix=x["sensor_matrix"],**x["sensor_audit"]) for x in rows])
    # Both membership and range are point-level. A pillar can occur in several point strata.
    for key,mask in cohort.strata():
        pillar=mask.any(1)
        def pack(table,values,select=mask,hist=False):
            out[table].append(dict(key=key,metrics={k:value_stats(v[select],HIST_STEPS.get(k) if hist else None)
                                                     for k,v in values.items()}))
        pack("point",values,hist=True)
        pack("coord",dict(ego_range=cohort.re,sensor_range=cohort.rs,
                          sensor_minus_ego_range=cohort.rs-cohort.re,abs_range_error=np.abs(cohort.rs-cohort.re),
                          ego_elevation_deg=cohort.ee,sensor_elevation_deg=cohort.es,
                          sensor_minus_ego_elevation_deg=cohort.es-cohort.ee,abs_elevation_error=np.abs(cohort.es-cohort.ee),
                          **{f"sensor_{k}":altered[k] for k in altered},
                          **{f"delta_{k}":altered[k]-values[k] for k in values}),hist=True)
        pack("recenter",dict(shift_m=shift,**{f"unweighted_{k}":original[:,i] for i,k in enumerate("xyz")},
                             **{f"weighted_{k}":weighted[:,i] for i,k in enumerate("xyz")}),pillar)
        pack("recenter",dict(written_l2=residual,raw_cluster_norm_m=local_before,
                             corrected_cluster_norm_m=local_after))
        base=frame.base_detail
        pack("pfn",{f"{name}_{stage}_l2":v[stage] for name,v in (("base",base),("unit",unit))
                    for stage in ("linear","bn","relu")})
        stats={}
        for name,v in (("base",base),("unit",unit)):
            stats.update({f"{name}_pool_l2":v["pool"], f"{name}_zero_pillar":v["pool"]==0,
                          f"{name}_nonzero_channels":v["nonzero"],
                          f"{name}_pad_winner_channels":v["padding"].sum(1),
                          f"{name}_pad_strict_channels":v["strict_padding"].sum(1)})
        stats["changed_winner_channels"]=(base["winner"]!=unit["winner"]).sum(1)
        stats["changed_physical_winner_channels"]=((base["winner"]!=unit["winner"])&~base["padding"]&~unit["padding"]).sum(1)
        pack("pfn",stats,pillar)
    return out


def noise_grid(frame,cohort):
    """Cells occupied by only known weather slots across the admitted LiDAR sources."""
    coords=frame.lidar["voxel_coords"].cpu().numpy()[:,-2:]
    pure=coords[cohort.pure]
    if not len(pure):
        return np.empty((0,2),int)
    bad={tuple(x) for x in coords[~cohort.pure]}
    return np.asarray(sorted({tuple(x) for x in pure}-bad),dtype=int).reshape(-1,2)


def noise_overlaps(arm,cells,origin,step=.4):
    if not len(cells) or not arm["boxes"]:
        return []
    import shapely
    x=origin[0]+cells[:,1]*step
    y=origin[1]+cells[:,0]*step
    grid=shapely.STRtree(shapely.box(x,y,x+step,y+step))
    pred=shapely.polygons(np.asarray(arm["boxes"])[:,:4,:2])
    keep=np.flatnonzero(shapely.is_valid(pred)&(shapely.area(pred)>0))
    hits=keep[grid.query(pred[keep],predicate="intersects")[0]]
    tp={p["prediction_index"] for p in arm["fixed"]["0.7"]["pairs"]}
    return sorted(set(map(int,hits))-tp)


def noise_response(frame,cohort,detail):
    if not len(cohort.n):
        return {}
    raw=detail["pool"]
    groups=dict(pure_added=cohort.pure,retained=cohort.retained.any(1),
                far_sparse_retained=(cohort.n<=2)&(cohort.retained&(cohort.rs>=60)).any(1))
    return {k:dict(pool=value_stats(raw[m]),base_pool=value_stats(frame.pool_base[m]),
                   zero=value_stats(raw[m]==0),base_zero=value_stats(frame.pool_base[m]==0))
            for k,m in groups.items()}
