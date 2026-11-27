import unittest

import torch

from .interventions import alter_bev, ego_mask, equal_points


class Sources(unittest.TestCase):
    def test_multiple_scenes_and_nonfirst_ego(self):
        flags = ego_mask(torch.tensor([3, 1, 2]), [[False, True, False], [True], [False, True]])
        self.assertEqual(flags.tolist(), [False, True, False, True, False, True])
        x = torch.arange(6*64*3*2).reshape(6,64,3,2).float()
        self.assertIs(alter_bev(x, flags, "A"), x)
        for mode, mask in (("B", flags), ("C", ~flags), ("D", flags & False)):
            y = alter_bev(x, flags, mode)
            self.assertTrue(torch.equal(y[mask], x[mask]))
            self.assertEqual(torch.count_nonzero(y[~mask]).item(), 0)
        self.assertTrue(torch.equal(alter_bev(x, flags, "M")[~flags], x[~flags].flip(-2)))

    def test_invalid_flags(self):
        for flags in ([[True, True]], [[False, False]], [[True]], [[1, 0]]):
            with self.assertRaises(ValueError):
                ego_mask(torch.tensor([2]), flags)

    def test_equal_budget_and_empty(self):
        coords = torch.tensor([[0,0,0,0],[0,0,0,1],[1,0,0,0],[2,0,0,0]], dtype=torch.int32)
        x = torch.arange(4*5*4).reshape(4,5,4).float()
        counts = torch.tensor([5,4,3,2], dtype=torch.int32)
        data = dict(processed_radar=dict(voxel_features=x, voxel_coords=coords, voxel_num_points=counts))
        a, b = equal_points(data, torch.tensor([True, False, False]), 80)
        again, _ = equal_points(data, torch.tensor([True, False, False]), 80)
        self.assertEqual((b["before"],b["after"],b["delete"]), (14,9,5))
        self.assertTrue(torch.equal(a["processed_radar"]["voxel_features"],again["processed_radar"]["voxel_features"]))
        self.assertEqual(a["processed_radar"]["voxel_coords"][:,0].unique().tolist(), [0,1,2])
        self.assertEqual(data["processed_radar"]["voxel_num_points"].tolist(), [5,4,3,2])
        a, b = equal_points(data, torch.tensor([False, False, True]), 80)
        self.assertIsNone(a)
        self.assertFalse(b["matched"])
        data = dict(processed_radar={k:v[:0] for k,v in data["processed_radar"].items()})
        a, b = equal_points(data, torch.tensor([True, False, False]), 80)
        self.assertIs(a,data)
        self.assertEqual(b["after"],0)


if __name__ == "__main__":
    unittest.main()
