import unittest

import numpy as np
import torch

from .design import balanced_sample, conditions, mask_radar, screen_indices


class D4(unittest.TestCase):
    def test_mask_keeps_vehicle_slots_and_lidar(self):
        ego={"record_len":torch.tensor([2,2]),"lidar":object(),
             "processed_radar":{"voxel_coords":torch.tensor([[0,0],[2,1],[3,1]]),
                                "voxel_features":torch.arange(3).reshape(3,1),
                                "voxel_num_points":torch.ones(3)}}
        cut=mask_radar(ego,(2,))
        self.assertIs(cut["lidar"],ego["lidar"])
        self.assertIs(cut["record_len"],ego["record_len"])
        self.assertEqual(cut["processed_radar"]["voxel_coords"].tolist(),[[2,1]])
        self.assertEqual(len(mask_radar(ego,())["processed_radar"]["voxel_coords"]),0)
        self.assertIs(mask_radar(ego,(0,1,2,3)),ego)

    def test_empty_ego_not_reassigned(self):
        m,p=conditions(["a","ego","b"],[9,0,7],1)
        self.assertEqual(m["R2"],(1,))
        self.assertEqual(m["R4/b"],(1,2))
        self.assertEqual(m["R5/b"],(0,1))
        self.assertEqual(p,(0,2))

    def test_sampling(self):
        xyz=[np.arange(48).reshape(12,4), np.arange(60).reshape(15,4)]
        one,two,n=balanced_sample(xyz,(0,1),1)
        self.assertEqual(n,12)
        self.assertEqual(len(one[0]),len(two[0])+len(two[1]))
        self.assertEqual(len(np.unique(two[0],axis=0)),6)
        self.assertTrue(set(map(tuple,two[1])).issubset(set(map(tuple,xyz[1]))))

    def test_contiguous_sampling(self):
        self.assertEqual(len(screen_indices([(i,j) for i in range(6) for j in range(33)])),120)


if __name__=="__main__":
    unittest.main()
