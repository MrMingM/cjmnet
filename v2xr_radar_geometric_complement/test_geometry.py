"""Run scientific unit checks on the server. No data or model training."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import geometry as g
from .runtime import bootstrap
from .io import atomic, bind, json_dumps, read

BOX=np.asarray([0.,0.,0.,2.,4.,4.,0.],np.float32)


class ArtifactJSON(unittest.TestCase):
    def test_nested_numpy_scalars_round_trip(self):
        row = {"offline_rows": [{"features": {"C0": [np.float32(31.125),
                                                     np.int64(3), np.bool_(True), None]}}]}
        expected = {"offline_rows": [{"features": {"C0": [31.125, 3, True, None]}}]}
        self.assertEqual(json_dumps(row), json_dumps(expected))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            atomic(path, row)
            self.assertEqual(read(path), expected)
            bind(path, row)

    def test_nonfinite_values_do_not_publish_or_replace_json(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path = folder / "result.json"
            original = {"committed": True}
            atomic(path, original)
            for number in (np.float32(np.nan), np.float32(np.inf), np.float64(-np.inf)):
                with self.subTest(number=number):
                    record = {"nested": [number]}
                    with self.assertRaises(ValueError):
                        json_dumps(record)
                    with self.assertRaises(ValueError):
                        atomic(path, record)
                    self.assertEqual(read(path), original)
                    self.assertEqual(list(folder.iterdir()), [path])


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bootstrap()

    def test_official_box_margin_and_hwl_order(self):
        box=np.asarray([0,0,0,2,2,6,0],np.float32)
        points=np.asarray([[3.005,0,0,9],[3.02,0,0,9],[0,1.005,0,9],
                           [0,1.02,0,9],[0,0,1,9],[0,0,1.005,9]],np.float32)
        self.assertEqual(g.inside(points,box).tolist(),[True,False,True,False,True,False])
        box[6]=np.pi/2
        points=np.asarray([[0,2.5,0,9],[2.5,0,0,9]],np.float32)
        self.assertEqual(g.inside(points,box).tolist(),[True,False])
        self.assertEqual(g.inside(points[:0],box).shape,(0,))

    def test_disjoint_categories_and_unknown(self):
        clean=np.asarray([[0,0,0,8],[1,0,0,9]],np.float32)
        current=clean[:1]
        first=np.asarray([[0,0,0,2]],np.float32)
        second=np.asarray([[1,0,0,3],[0,0,0,4],[-1,0,0,5]],np.float32)
        state=g.select(second,clean,current,first,BOX,.4)
        self.assertEqual(state["category"].tolist(),[1,2,0])
        plan=g.plan(second,state,np.asarray([8,0,0]),12)
        self.assertEqual(plan["budget"],1)
        self.assertEqual(set(plan["chosen"]),{"B2","B3","B4_0","B4_1","B4_2"})
        for ids in plan["chosen"].values():
            self.assertEqual(len(ids),1)
        self.assertEqual(second[0,3],3)

    def test_clean_does_not_leak_into_deployable_features(self):
        lidar=np.asarray([[0,0,0,1],[1,0,0,2]],np.float32)
        first=np.asarray([[0,1,0,3]],np.float32)
        second=np.asarray([[1,1,0,4]],np.float32)
        origin=np.asarray([[5,0,0],[0,5,0]],np.float32)
        a=g.features(BOX,lidar,first,second,origin,.7,lidar)
        b=g.features(BOX,lidar,first,second,origin,.7,np.concatenate([lidar,second]))
        for key in ("C0","C1","C2"):
            self.assertEqual(a[key],b[key])
        self.assertNotEqual(a["C3"],b["C3"])
        self.assertTrue(all(type(distance) is float for distance in a["C0"][5:7]))

    def test_background_and_rotation(self):
        box=BOX.copy()
        box[6]=np.pi/2
        points=np.asarray([[0,1,0,9],[3,0,0,8],[0,0,3,7]],np.float32)
        self.assertEqual(g.inside(points,box).tolist(),[True,False,False])
        self.assertEqual(g.point_hash(points),g.point_hash(points[::-1]))
        no=g.degradation(BOX,np.empty((0,4)),points)
        self.assertIsNone(no["count_loss"])
        self.assertIsNone(no["coverage_loss"])

    def test_legacy_two_vehicle_selection(self):
        from v2xr_radar_independence.design import conditions,balanced_sample,mask_radar
        modes,pair=conditions(["x","ego","y"],[8,0,6],1)
        self.assertEqual(pair,(0,2))
        self.assertEqual(modes["R2"],(1,))
        points=[np.arange(32).reshape(8,4),np.empty((0,4)),np.arange(24).reshape(6,4)]
        one,two,n=balanced_sample(points,pair,16)
        self.assertEqual(len(one[0]),len(two[0])+len(two[2]))
        original=dict(record_len=torch.tensor([3]),processed_lidar=object(),
             processed_radar=dict(voxel_coords=torch.tensor([[0,0,0,0],[2,0,1,1]]),
                                  voxel_features=torch.ones(2,2,4),voxel_num_points=torch.tensor([1,2])))
        subset=mask_radar(original,(2,))
        self.assertIs(subset["processed_lidar"],original["processed_lidar"])
        self.assertEqual(subset["processed_radar"]["voxel_coords"][:,0].tolist(),[2])

    def test_scene_blocks_preserve_all_targets_per_frame(self):
        from .statistics import frame_blocks
        rows=[dict(scene="a",index=i) for i in range(20) for _ in range(2)]
        blocks=frame_blocks(rows)
        self.assertEqual(len(blocks),1)
        self.assertEqual(list(map(len,blocks[0])),[32,8])
        self.assertEqual(sorted(sum(blocks[0],[])),list(range(40)))


if __name__=="__main__":
    unittest.main()
