"""Check mask semantics and ensure encoded Radar permutation cannot cross a vehicle."""
import numpy as np
import torch
from v2xr_radar_gspr_complement_audit.evidence import flags
from v2xr_radar_gspr_complement_audit.hooks import input_variant,shuffled_features
from v2xr_radar_gspr_complement_audit.observations import grid_rows,sort_points


def test():
    x=np.zeros((5,18))
    x[:,0]=[4,4,2,0,0]
    x[:,3]=[.9,.2,.9,np.nan,np.nan]
    c=x.copy()
    c[:,0]=[5,5,9,9,0]
    assert flags(x,c,.5).tolist()==['A_high_r','B_low_r','C_major_loss','D_no_current','E_clean_empty']
    a=torch.arange(10).view(5,2)
    coords=torch.tensor([[0,0,0,0],[1,0,0,0],[0,0,1,0],[1,0,2,0],[2,0,0,0]])
    v,n=shuffled_features(a,coords,15)
    assert n==4 and v[:,0].tolist()==[4,6,0,2,8]
    d={'processed_lidar':{'x':a},'processed_radar':{'x':a.clone()}}
    assert input_variant(d,'R1')['processed_lidar'] is d['processed_lidar']
    assert input_variant(d,'R3')['processed_radar'] is d['processed_radar']
    assert input_variant(d,'R1')['processed_radar']['x'].shape==(0,2)
    assert len(d['processed_radar']['x'])==5
    z=np.empty((0,3))
    grid=grid_rows((([z],[z]),z,np.empty(0),np.empty(0),np.empty(0)))
    assert grid.shape==(8800,11) and np.isnan(grid[:,4]).all()
    assert np.array_equal(sort_points(np.array([[4,3],[2,9]])),[[2,9],[4,3]])
    print('DESIGN TESTS PASS',flush=True)


if __name__=='__main__':
    test()
