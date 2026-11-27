"""Measure paired observation quality without accessing detector scores."""
import numpy as np

from v2xr_radar_gspr_complement_audit.common import GRID, RANGE, REGION_FIELDS, array_hash

NX=176
NY=50


def sort_points(x):
    if not len(x):
        return np.ascontiguousarray(x)
    return x[np.lexsort(x.T[::-1])]


def checked_radar(batch):
    ego=batch['ego']
    radar=ego['processed_radar']
    streams=ego['projected_radar'][0]
    xyz=[np.asarray(x) for x in streams]
    if not all(x.ndim==2 and x.shape[1]==4 and np.isfinite(x).all() for x in xyz):
        raise ValueError('Unexpected native Radar fields')
    raw=[array_hash(sort_points(x)) for x in xyz]
    coords=np.asarray(radar['voxel_coords'])
    values=np.asarray(radar['voxel_features'])
    counts=np.asarray(radar['voxel_num_points'])
    if len(coords)!=len(values) or len(counts)!=len(values) or np.any(counts<=0):
        raise ValueError('Radar voxel alignment failed')
    ordered=np.lexsort(coords.T[::-1])
    slots=np.arange(values.shape[1])[None,:]<counts[:,None]
    cx=np.broadcast_to(coords[:,None,:],(*slots.shape,4))[slots]
    points=values[slots]
    if not np.isfinite(points).all() or (len(coords) and (coords[:,0].min()<0 or coords[:,0].max()>=len(raw))):
        raise ValueError('Nonfinite or wrong-vehicle Radar points')
    rows=np.concatenate([cx.astype(np.float32),points],1)
    return dict(projected=raw,voxel_points=array_hash(sort_points(rows)),
                voxel_layout=array_hash(coords[ordered]),points=sum(map(len,xyz)),
                cars=len(raw),retained=len(points))


def background(boxes,seed):
    """One same-frame, equal-range background per reference object, with no box overlap."""
    from opencood.utils import box_utils,common_utils
    import torch

    gt=np.asarray(boxes,dtype=np.float32).reshape(-1,7)
    if not len(gt):
        return gt.copy(),np.empty(0,dtype=np.int32)
    candidate=[]
    owners=[]
    signs=np.random.default_rng(seed).choice([-1,1],len(gt))
    for i,b in enumerate(gt):
        angles=signs[i]*np.array([1,-1,2,-2,3,-3,4,-4,5,-5,6,-6])*max(.065,5/max(5,np.linalg.norm(b[:2])))
        for angle in angles:
            c=b.copy()
            u,v=np.cos(angle),np.sin(angle)
            c[:2]=[u*b[0]-v*b[1],v*b[0]+u*b[1]]
            c[6]+=angle
            if np.all(c[:2]>np.array(RANGE[:2])+3) and np.all(c[:2]<np.array(RANGE[3:5])-3):
                candidate.append(c)
                owners.append(i)
    if not candidate:
        return np.empty((0,7),np.float32),np.empty(0,np.int32)
    corners=box_utils.boxes_to_corners_3d(torch.from_numpy(np.asarray([*gt,*candidate])),order='hwl').numpy()
    polys=common_utils.convert_format(corners)
    fixed,neg=list(polys[:len(gt)]),polys[len(gt):]
    used=set()
    ids=[]
    accepted=[]
    keep=[]
    for i,b,p in zip(owners,candidate,neg):
        if i in used:
            continue
        if np.any(common_utils.compute_iou(p,fixed+accepted)>0):
            continue
        ids.append(i)
        used.add(i)
        accepted.append(p)
        keep.append(b)
    return np.asarray(keep,np.float32).reshape(-1,7),np.asarray(ids,np.int32)


def matrix_regions(boxes,context):
    from collect import inside
    from v2xr_griq_experiments.features import Cloud,occupied

    (lc,rc),pts,r,u,_=context
    lidar,radar,gspr=Cloud(lc),Cloud(rc),Cloud([pts])
    out=[]
    for b in boxes:
        halo=b.copy()
        halo[4:6]*=1.5
        radius=np.linalg.norm(halo[3:6])/2+1e-4
        _,l=lidar.near(b,radius)
        _,rr=radar.near(b,radius)
        ids,g=gspr.near(b,radius)
        l=l[inside(l,b)]
        mask=inside(rr,b)
        picked=rr[mask]
        sub=ids[inside(g,b)]
        a,bg=occupied(l),occupied(picked)
        summary=[np.nan]*5
        if len(sub):
            summary=[r[sub].mean(),*np.quantile(r[sub],[.1,.5,.9]),u[sub].mean()]
        size=float(b[4]*b[5])
        offset=np.linalg.norm(picked[:,:3]-b[:3],axis=1)
        out.append([len(l),len(a),len(sub),*summary,np.sum(r[sub]*(1-u[sub])),len(picked),len(picked)/size,
                    float(np.linalg.norm(picked.std(0))) if len(picked) else 0.,
                    offset.mean() if len(offset) else 0.,
                    (inside(rr,halo).sum()-len(picked))/(1.25*size),
                    len(a&bg),len(bg-a),np.linalg.norm(b[:2]),size])
    return np.asarray(out,np.float32).reshape(-1,len(REGION_FIELDS))


def cells(points,size,nx,ny):
    xy=np.floor((points[:,:2]-np.array(RANGE[:2]))/size).astype(int)
    valid=(xy[:,0]>=0)&(xy[:,0]<nx)&(xy[:,1]>=0)&(xy[:,1]<ny)
    return xy[:,0]+nx*xy[:,1],valid


def grid_rows(context):
    (l,r),xyz,rel,unc,_=context
    out=np.zeros((NX*NY,8),np.float32)
    for streams,col in [(l,0),(r,2)]:
        p=np.concatenate(streams)[:,:3]
        ids,v=cells(p,GRID,NX,NY)
        out[:,col]=np.bincount(ids[v],minlength=len(out))
        if col==0:
            fine,fv=cells(p,.4,NX*4,NY*4)
            fine=np.unique(fine[fv])
            coarse=(fine%(NX*4))//4+NX*(fine//(NX*4)//4)
            out[:,1]=np.bincount(coarse,minlength=len(out))
    ids,v=cells(xyz,GRID,NX,NY)
    count=np.bincount(ids[v],minlength=len(out))
    out[:,3]=count
    for col,x in [(4,rel),(5,unc),(6,rel*(1-unc))]:
        s=np.bincount(ids[v],weights=x[v],minlength=len(out))
        out[:,col]=s if col==6 else np.divide(s,count,out=np.full(len(s),np.nan),where=count>0)
    out[:,7]=np.hypot((np.arange(len(out))%NX+.5)*GRID+RANGE[0],
                      (np.arange(len(out))//NX+.5)*GRID+RANGE[1])
    order=np.lexsort((rel[v],ids[v]))
    quantiles=np.full((len(out),3),np.nan,np.float32)
    nz=np.flatnonzero(count)
    starts=np.cumsum(count)[nz]-count[nz]
    # Piecewise quantiles retain the exact grid identity and handle empty cells.
    rr=rel[v][order]
    positions=(count[nz,None]-1)*np.array([.1,.5,.9])[None,:]
    low=np.floor(positions).astype(int)
    high=np.ceil(positions).astype(int)
    base=rr[starts[:,None]+low]
    quantiles[nz]=base+(positions-low)*(rr[starts[:,None]+high]-base)
    return np.column_stack([out,quantiles])


def sample_case(context,boxes):
    from collect import inside
    (l,r),xyz,rel,_,_=context
    rows=[]
    for b in boxes[:12]:
        keep=lambda p:np.max(np.abs(p[:,:2]-b[:2]),axis=1)<8
        lp=np.concatenate(l)
        rp=np.concatenate(r)
        m=keep(xyz)
        rows.append(dict(box=b.tolist(),lidar=lp[keep(lp),:3][::4][:800].tolist(),
                         radar=rp[keep(rp),:3][:400].tolist(),
                         gspr=xyz[m][::4][:800].tolist(),r=rel[m][::4][:800].tolist()))
    return rows
