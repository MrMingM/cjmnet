"""Lightweight executable checks; run on the experiment host."""
import unittest
import numpy as np
import torch

from protocol import counts, masked_input, sampled_grid, SHAPE


class ProtocolTests(unittest.TestCase):
    def test_grid_independent_and_indexed(self):
        camera=np.asarray([[0.,1.,0.,100.],[0.,0.,0.,500.],[1.,0.,0.,0.]])
        pose=np.eye(4)
        pose[0,3]=12
        inputs=('scene','time','b',np.array([-140.6,-39.8]),pose,camera,(1600,900),128)
        ids,xy,local,eligible=sampled_grid(*inputs)
        self.assertGreater(eligible,128)
        self.assertEqual(len(ids),128)
        np.testing.assert_equal(ids,sampled_grid(*inputs)[0])
        np.testing.assert_allclose(local,xy-np.array([12,0]))
        self.assertTrue((np.linalg.norm(local,axis=1)<=60).all())
        points=np.column_stack((xy,np.zeros((len(xy),2))))
        np.testing.assert_equal(np.flatnonzero(counts(points,inputs[3])),ids)
        self.assertTrue((ids<SHAPE[0]*SHAPE[1]).all())

    def test_input_mask(self):
        ids=torch.tensor([[0,0,0,0],[1,0,1,2],[2,0,2,3]])
        values=dict(voxel_coords=ids,voxel_num_points=torch.tensor([2,3,4]),voxel_features=torch.ones(3,4,4))
        src=dict(record_len=torch.tensor([3]),lidar_pose=[[[0]*6]*3],ego_flag=[[True,False,False]],
                 processed_lidar=values,processed_radar=values,supervision='not forwarded')
        for kind,expected in [('single',([0],[0])),('hidden',([0,1,2],[0,2])),
                              ('hidden_both',([0,2],[0,2]))]:
            out=masked_input(src,1,kind)
            for mod, want in zip(('lidar','radar'),expected):
                self.assertEqual(out['processed_'+mod]['voxel_coords'][:,0].tolist(),want)
            self.assertEqual(int(out['record_len'][0]),1 if kind=='single' else 3)
            self.assertNotIn('supervision',out)
        self.assertEqual(src['processed_radar']['voxel_coords'][:,0].tolist(),[0,1,2])


if __name__=='__main__':
    unittest.main()
