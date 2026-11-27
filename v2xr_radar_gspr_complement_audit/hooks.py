"""Read-only tensor sampling and encoded Radar spatial permutation."""
from contextlib import contextmanager
import numpy as np
import torch

from v2xr_radar_gspr_complement_audit.common import RANGE

STAGES=('S0_LiDAR','S1_Radar','S2_joint','S3_0','S3_1','S3_2',
        'S4_before_0','S4_before_1','S4_before_2','S4_after_0','S4_after_1','S4_after_2',
        'S4_head_input','S5_cls','S5_reg')


def shuffled_features(values,coords,seed):
    order=torch.arange(len(values),device=values.device)
    random=np.random.default_rng(seed)
    for v in coords[:,0].unique().tolist():
        ids=torch.nonzero(coords[:,0]==v).flatten()
        if len(ids)>1:
            perm=random.permutation(len(ids))
            # A derangement prevents retaining the identity in a sparse vehicle.
            indices=ids[torch.from_numpy(perm).to(ids.device)]
            order[indices]=indices.roll(1)
    if not torch.equal(coords[order,0],coords[:,0]):
        raise ValueError('Radar permutation crossed a vehicle')
    return values[order], int((order!=torch.arange(len(order),device=order.device)).sum())


@contextmanager
def shuffle(model,seed):
    row={}
    def hook(_,args,out):
        coords=out['voxel_coords']
        features=out['pillar_features']
        perm,moved=shuffled_features(features,coords,seed)
        row.update(pillars=len(coords),moved=moved,coordinate_shape=list(coords.shape))
        return dict(out,pillar_features=perm)
    h=model.radar_pillar_vfe.register_forward_hook(hook)
    try:
        yield row
    finally:
        h.remove()


def input_variant(ego,mode):
    m={'R1':'radar','R3':'lidar'}.get(mode)
    if m is None:
        return ego
    key='processed_'+m
    return dict(ego,**{key:{k:v[:0] for k,v in ego[key].items()}})


def inspect_pillars(model):
    result={}
    handles=[]
    for sensor in ('lidar','radar'):
        def hook(_,args,out,sensor=sensor):
            x=out['pillar_features']
            c=out['voxel_coords']
            if x.shape!=(len(c),64) or not torch.isfinite(x).all():
                raise ValueError(f'Invalid {sensor} pillar tensor')
            result[sensor]=[list(x.shape),list(c.shape)]
        handles.append(getattr(model,sensor+'_pillar_vfe').register_forward_hook(hook))
    return result, handles


@contextmanager
def stages(model,regions,ncars):
    bands={}
    shapes={}
    proj={}
    if len(model.backbone.blocks)!=3 or len(model.backbone.fuse_modules)!=3:
        raise ValueError('F0 backbone scale contract changed')
    xy=np.asarray(regions,dtype=np.float32).reshape(-1,7)
    handle=[]
    def sample(name,value,agents):
        shape=tuple(value.shape)
        if value.ndim!=4 or shape[0]!=(ncars if agents else 1):
            raise ValueError(f'{name} unexpected tensor or vehicle grouping {shape}')
        if not torch.isfinite(value).all():
            raise ValueError(f'{name} nonfinite tensor')
        shapes[name]=list(shape)
        if len(xy)==0:
            bands[name]=np.empty((0,12),np.float32)
            return
        # Sample the same ego XY region centers and their 3x3 meter offsets at every stage.
        off=np.array([(i,j) for i in (-.5,0,.5) for j in (-.5,0,.5)],np.float32)
        meters=xy[:,None,:2]+off[None]*xy[:,None,[5,4]]
        grid=(meters-np.array(RANGE[:2]))/(np.array(RANGE[3:5])-np.array(RANGE[:2]))*2-1
        g=torch.as_tensor(grid,dtype=value.dtype,device=value.device)[None].expand(shape[0],-1,-1,-1)
        x=torch.nn.functional.grid_sample(value,g,align_corners=False).mean((0,3)).T
        c=shape[1]
        if c not in proj:
            gen=np.random.default_rng(12453+c)
            mat=gen.normal(size=(c,12))/np.sqrt(c)
            proj[c]=torch.tensor(mat,dtype=x.dtype,device=x.device)
        bands[name]=(x@proj[c]).cpu().numpy()
        if name in ('S2_joint','S3_0','S4_after_0','S5_cls'):
            mid=torch.as_tensor(grid,dtype=value.dtype,device=value.device)[None]
            small=torch.nn.functional.grid_sample(value[:1],mid,align_corners=False)
            bands[name+'_rms']=small.square().mean(1).sqrt()[0].cpu().numpy()

    def before(_,a):
        x=a[0]['spatial_features']
        if x.shape[1]!=128 or int(a[0]['record_len'].sum())!=ncars:
            raise ValueError('Unexpected LiDAR / Radar concatenation')
        sample('S0_LiDAR',x[:,:64],True)
        sample('S1_Radar',x[:,64:],True)
        sample('S2_joint',x,True)

    handle.append(model.backbone.register_forward_pre_hook(before))
    for i,(block,fuse) in enumerate(zip(model.backbone.blocks,model.backbone.fuse_modules)):
        handle.append(block.register_forward_hook(lambda m,a,o,i=i:sample(f'S3_{i}',o,True)))
        handle.append(fuse.register_forward_pre_hook(lambda m,a,i=i:sample(f'S4_before_{i}',a[0],True)))
        handle.append(fuse.register_forward_hook(lambda m,a,o,i=i:sample(f'S4_after_{i}',o,False)))
    handle.append(model.cls_head.register_forward_pre_hook(lambda m,a:sample('S4_head_input',a[0],False)))
    handle.append(model.cls_head.register_forward_hook(lambda m,a,o:sample('S5_cls',o,False)))
    handle.append(model.reg_head.register_forward_hook(lambda m,a,o:sample('S5_reg',o,False)))
    try:
        yield bands,shapes
        if set(STAGES)-set(bands):
            raise ValueError('Not all audited network stages were called')
    finally:
        for h in handle:
            h.remove()
