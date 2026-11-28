"""Geometry-only descriptors and point selections; fourth channel is preserved, unused."""
import numpy as np


def inside(points, box):
    """Return official CPU membership for an OpenCOOD center-format HWL box."""
    points = np.asarray(points)
    if not len(points):
        return np.zeros(0, dtype=bool)

    from opencood.pcdet_utils.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu

    xyz = np.ascontiguousarray(points[:, :3], dtype=np.float32)
    box_lwh = np.ascontiguousarray(np.asarray(box)[None, [0, 1, 2, 5, 4, 3, 6]],
                                   dtype=np.float32)
    return np.asarray(points_in_boxes_cpu(xyz, box_lwh), dtype=bool)[0]


def cells(points, step=.4):
    return set(map(tuple,np.floor(np.asarray(points)[:,:2]/step).astype(np.int64)))


def expanded(values, tolerance):
    return {(x+i,y+j) for x,y in values for i in range(-tolerance,tolerance+1)
            for j in range(-tolerance,tolerance+1)}


def point_hash(x):
    import hashlib
    x=np.asarray(x)
    if len(x):
        x=x[np.lexsort(x.T[::-1])]
    return hashlib.sha256(repr((x.shape,str(x.dtype))).encode()+x.tobytes()).hexdigest()


def select(points, clean, weather, first, box, step, tolerance=0):
    masks=[inside(p,box) for p in (clean,weather,first,points)]
    lc,lw,r1=(cells(p[m],step) for p,m in zip((clean,weather,first),masks[:3]))
    missing=lc-expanded(lw,tolerance)
    unseen=expanded(missing,tolerance)-expanded(r1,tolerance)
    repeated=expanded(lw|r1,tolerance)
    ids=np.flatnonzero(masks[3])
    bins=np.floor(points[ids,:2]/step).astype(int)
    category=np.asarray([2 if tuple(k) in repeated else 1 if tuple(k) in unseen else 0 for k in bins])
    return dict(ids=ids,category=category,clean=lc,current=lw,missing=missing,first=r1)


def plan(points, context, origin, seed):
    """Strict class-pure selections with identical budgets. Never fills from unknown."""
    ids,labels=context["ids"],context["category"]
    a,b=ids[labels==1],ids[labels==2]
    if min(len(a),len(b))==0:
        return dict(status="no_missing_class" if not len(a) else "no_repeated_class")
    k=min(8,len(a),len(b))
    rng=np.random.default_rng(seed)
    chosen={"B2":np.sort(rng.choice(a,k,replace=False)),
            "B3":np.sort(rng.choice(b,k,replace=False))}
    # Match radial bins and occupied-cell count if both class populations support it.
    distance=np.floor(np.linalg.norm(points[:,:2]-origin[:2],axis=1)/2).astype(int)
    common=sorted(set(distance[a])&set(distance[b]))
    quota={v:min(np.count_nonzero(distance[a]==v),np.count_nonzero(distance[b]==v)) for v in common}
    matchable=sum(quota.values())>=k
    if matchable:
        order=[]
        for v in common:
            order.extend([v]*quota[v])
        bins=np.asarray(order)[rng.choice(len(order),k,replace=False)]
        out=[]
        for pool in (a,b):
            subset=[]
            for v in sorted(set(bins)):
                subset.extend(rng.choice(pool[distance[pool]==v],np.count_nonzero(bins==v),replace=False))
            out.append(np.sort(subset))
        chosen.update(B2=out[0],B3=out[1])
    for j in range(3):
        chosen["B4_"+str(j)]=np.sort(np.random.default_rng(seed+100+j).choice(ids,k,replace=False))
    coverage=len(cells(points[chosen["B2"]]))==len(cells(points[chosen["B3"]]))
    return dict(status="eligible",budget=k,distance_matched=bool(matchable),coverage_matched=coverage,
                chosen=chosen)


def spatial(points):
    if not len(points):
        return [0.,0.,0.,0.,0.,0.]
    xy=points[:,:2]
    cov=np.cov(xy.T,bias=True) if len(xy)>1 else np.zeros((2,2))
    eig=np.linalg.eigvalsh(cov)
    return [float(v) for v in (*xy.std(0),*eig,len(cells(points)),len(points))]


def features(box, lidar, first, second, origin, score, clean=None,vehicles=None):
    local=[p[inside(p,box)] for p in (lidar,first,second)]
    l,a,b=local
    lc,r1,r2=map(cells,local)
    center=np.asarray(box[:2])
    dist=np.linalg.norm(center[None,:]-origin[:,:2],axis=1)
    delta=center[None,:]-origin[:,:2]
    den=dist.prod()
    angle=float(np.arccos(np.clip(delta[0]@delta[1]/den,-1,1))) if den>1e-6 else 0.
    base=[len(l),len(a),len(b),len(r1),len(r2),*dist.tolist(),len(origin) if vehicles is None else vehicles,score,
          float(np.linalg.norm(center)),float(box[4]*box[5])]
    li=spatial(l)
    extra=[len(r2-lc),len(r2-r1),len(r2-(lc|r1)),len(r2&lc),len(r2&r1),
           len(r2|r1),angle,*spatial(b)]
    if len(l)>1:
        eigen,vectors=np.linalg.eigh(np.cov(l[:,:2].T,bias=True))
        direction=box[:2]-origin[1,:2]
        norm=np.linalg.norm(direction)
        extra += [float(abs(vectors[:,-1]@direction/norm)) if norm>1e-6 else 0.,1.]
    else:
        extra += [0.,0.]
    oracle=[0.,0.,0.,0.]
    if clean is not None:
        cl=clean[inside(clean,box)]
        cs=cells(cl)
        missing=cs-lc
        oracle=[len(cs),len(missing),len((r2-r1)&missing),int(bool(cs))]
    return dict(C0=base,C1=li,C2=extra,C3=oracle)


def degradation(box, clean, current):
    c,w=[p[inside(p,box)] for p in (clean,current)]
    cc,wc=cells(c),cells(w)
    loss=None if not len(c) else float(np.clip((len(c)-len(w))/len(c),0,1))
    cover=None if not cc else len(cc-wc)/len(cc)
    quadrants=[]
    for sx,sy in ((-1,-1),(-1,1),(1,-1),(1,1)):
        cs={cell for cell in cc if (cell[0]*.4-box[0])*sx>=0 and (cell[1]*.4-box[1])*sy>=0}
        quadrants.append(None if not cs else len(cs-wc)/len(cs))
    return dict(quadrant_missing=quadrants,clean_n=len(c),current_n=len(w),count_loss=loss,coverage_loss=cover,
                missing_grids=len(cc-wc),clean_grids=len(cc),weather_grids=len(wc))


def quality(box, prediction, hit, converters):
    if hit is None:
        return dict(hit=False,iou=0.,center=20.,length=10.,width=10.,yaw=float(np.pi/2))
    corners=np.asarray(prediction["boxes"][hit["prediction"]],np.float32)[None]
    got=converters(corners,order="hwl")[0]
    yaw=np.abs((got[6]-box[6]+np.pi/2)%np.pi-np.pi/2)
    return dict(hit=True,iou=float(hit["iou"]),center=float(np.linalg.norm(got[:2]-box[:2])),
                length=float(abs(got[5]-box[5])),width=float(abs(got[4]-box[4])),yaw=float(yaw))
