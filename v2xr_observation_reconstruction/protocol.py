"""Geometry and physically separate model inputs and label extraction."""
import hashlib
import numpy as np

SHAPE=(50,176)
STEP=1.6
CAP={'train':384,'select':768,'test':768}
WEATHERS=('clean','fog','snow')
SEED=20261017


def stable(key):
    return int.from_bytes(hashlib.blake2b(repr(key).encode(),digest_size=8).digest(),'little')


def sampled_grid(scene,stamp,b,origin,transform,camera,image_size,cap):
    """Prespecified geometric mask; no sensor input or target annotation required."""
    h,w=SHAPE
    y,x=np.indices(SHAPE)
    xy=np.column_stack((x.ravel(),y.ravel()))*STEP+origin
    q=np.column_stack((xy,np.zeros(len(xy)),np.ones(len(xy))))
    local=q@np.linalg.inv(transform).T
    uv=q@camera.T
    u=np.divide(uv[:,0],uv[:,2],out=np.full(len(q),-1.),where=uv[:,2]>0)
    v=np.divide(uv[:,1],uv[:,2],out=np.full(len(q),-1.),where=uv[:,2]>0)
    da,db=np.linalg.norm(xy,axis=1),np.linalg.norm(local[:,:2],axis=1)
    mask=(da>=3)&(da<=60)&(db>=3)&(db<=60)&(uv[:,2]>0)&(u>=0)&(v>=0)
    mask&=(u<image_size[0])&(v<image_size[1])
    ids=np.flatnonzero(mask)
    selected=np.sort(np.random.default_rng(stable((SEED,scene,stamp,b))).choice(
        ids,min(cap,len(ids)),replace=False))
    return selected,xy[selected],local[selected,:2],len(ids)


def counts(points,origin):
    h,w=SHAPE
    ij=np.floor((np.asarray(points)[:,:2]-origin)/STEP+.5).astype(int)
    ok=((ij>=0)&(ij<[w,h])).all(1)
    ij=ij[ok]
    return np.bincount(ij[:,1]*w+ij[:,0],minlength=h*w)


def masked_input(ego,b,kind):
    """Only fields consumed by LR1 forward. No metadata, raw points or labels."""
    if kind not in ('single','hidden','hidden_both','full'):
        raise ValueError(f'Unknown input intervention: {kind}')
    n=int(ego['record_len'][0])
    if n<2 or not 0<b<n or len(ego['record_len'])!=1 or not bool(ego['ego_flag'][0][0]):
        raise ValueError('Invalid A/B vehicle indexing')
    single=kind=='single'
    result={key:ego[key] for key in ('record_len','lidar_pose','ego_flag')}
    if single:
        result['record_len']=ego['record_len'].new_ones(1)
        for key in ('lidar_pose','ego_flag'):
            result[key]=[ego[key][0][:1]]
    for sensor in ('lidar','radar'):
        key='processed_'+sensor
        src=ego[key]
        ids=src['voxel_coords'][:,0]
        if bool(((ids<0)|(ids>=n)).any()):
            raise ValueError(f'{sensor} pillar refers to an invalid vehicle')
        drop=(sensor=='radar' and kind in ('hidden','hidden_both')) or (
            sensor=='lidar' and kind=='hidden_both')
        keep=ids==0 if single else ids!=b if drop else ids>=0
        result[key]={k:src[k][keep] for k in ('voxel_features','voxel_coords','voxel_num_points')}
        if drop and bool((result[key]['voxel_coords'][:,0]==b).any()):
            raise ValueError('B observation remained in model input')
    return result
