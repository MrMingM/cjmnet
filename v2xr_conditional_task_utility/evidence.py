"""Physical slot statistics at detector resolution, computed for ego sources only."""
import math
import torch
from torch.nn import functional as F

from gspr_evidential_geometry_cooperation.models.degradation_encoder import masses
from v2xr_radar_ra_rb.enhancement import point_statistics


def ego_indices(record):
    if record.ndim != 1 or not len(record) or (record < 1).any():
        raise ValueError("Each scene must contain its registered ego slot")
    return record.cumsum(0)-record


def grid_rows(batch, record):
    coords = batch["voxel_coords"].long()
    lookup = coords.new_full((int(record.sum()),),-1)
    starts = ego_indices(record).long()
    lookup[starts] = torch.arange(len(record),device=coords.device)
    which = lookup[coords[:,0]]
    return which >= 0, which[which>=0]


@torch.no_grad()
def lidar_map(batch, point, record, shape, physical):
    take, group = grid_rows(batch,record)
    c = batch["voxel_coords"][take].long()
    valid = point["point_valid_mask"][take] & physical[take]
    br,bn,u = masses(point["point_evidence"][take].float(),valid)
    values = torch.stack((br.amax(1),bn.sum(1),u.sum(1),valid.float().sum(1)),1)
    fine = values.new_zeros((len(record),4,*shape))
    fine[group,:,c[:,2],c[:,3]] = values
    reliable = F.max_pool2d(fine[:,:1],2)
    noise,unc,count = F.avg_pool2d(fine[:,1:],2,divisor_override=1).split(1,1)
    return torch.cat(((count>0).to(count),reliable,noise/count.clamp_min(1),
                      unc/count.clamp_min(1),count.log1p()),1)


@torch.no_grad()
def radar_map(batch,record,shape,origin,step):
    take,group = grid_rows(batch,record)
    c = batch["voxel_coords"][take].long()
    n,mean,spread = point_statistics({k:v[take] for k,v in batch.items() if k!="voxel_coords"})
    values=torch.cat((n[:,None],(n*spread)[:,None],n[:,None]*mean[:,:2]),1)
    fine = values.new_zeros((len(record),4,*shape))
    fine[group,:,c[:,2],c[:,3]] = values
    count,disp,x,y = F.avg_pool2d(fine,2,divisor_override=1).split(1,1)
    cx = origin[0] + (torch.arange(x.shape[-1],device=x.device,dtype=x.dtype)+0.5)*step
    cy = origin[1] + (torch.arange(y.shape[-2],device=y.device,dtype=y.dtype)+0.5)*step
    distance = torch.hypot(x/count.clamp_min(1)-cx[None,:],y/count.clamp_min(1)-cy[:,None])
    present = count>0
    distance = torch.where(present,distance/(0.5*step*math.sqrt(2)),0)
    return torch.cat((present.to(count),count.log1p(),disp/count.clamp_min(1),distance),1)
