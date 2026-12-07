"""Synthetic first-scale traces and frozen H2 controls."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from gspr_elga_mecc_diagnostics.common import shards
from gspr_elga_mecc_diagnostics.evidence import maps, moments
from gspr_elga_mecc_diagnostics.h1_coverage import inspect, status
from gspr_elga_mecc_diagnostics.h2_operators import ARMS, budget, choose, conduct, delta
from gspr_elga_mecc_diagnostics.spatial import cell_centers, neighbor, queries, world_cell
from gspr_observation_guided_center_reconstruction.operators import Feedback

CFG = dict(height=3, width=5, stride=2, origin_xy=[-2.0, -1.2], step_xy=[0.8, 0.8], offset_m=3.0)
EXP = dict(main_quality=0.50, h2_chunk=2, quality_bin=0.1)


def source(coords, points, tags, cav="31"):
    n = len(coords)
    v = np.zeros((n, 2, 4), np.float32)
    v[:, 0] = points
    ids = np.full((n, 2), -1)
    ids[:, 0] = np.arange(n)
    return (
        SimpleNamespace(cav=cav, points=np.asarray(points, np.float32), matrix=np.eye(4)),
        SimpleNamespace(
            ids=ids,
            features=dict(
                voxel_coords=np.asarray(coords, int).reshape(-1, 3),
                voxel_features=v,
                voxel_num_points=np.ones(n, int),
            ),
        ),
        dict(slots=np.asarray(tags, int)),
    )


def pack(*rows):
    scan, slot, label = zip(*rows, strict=True)
    return dict(scans=scan, slots=slot, source=label)


def box(x=0):
    return [x, 0, 0, 2.0, 0.4, 0.4, 0.0]


def old(matched=()):
    return dict(matches={"0.7": dict(pairs=[dict(object_id=k) for k in matched])})


class Physics(unittest.TestCase):
    def test_coordinates_do_not_wrap_and_round_trip(self):
        cells = np.arange(15)
        np.testing.assert_array_equal(world_cell(cell_centers(cells, CFG), CFG), cells)
        np.testing.assert_array_equal(neighbor(np.array([0, 4, 5, 14]), 1, 0, CFG), [1, -1, 6, -1])
        np.testing.assert_array_equal(neighbor(np.array([0, 4, 5, 14]), 0, -1, CFG), [-1, -1, 0, 9])
        self.assertEqual(int(world_cell([2.0, -0.6], CFG)), -1)

    def test_duplicates_overlap_noise_and_nonscored_are_independent(self):
        pts = [[0, 0, 0, 0.1], [0, 0, 0, 0.1], [0.8, 0, 0, 0.2], [1.6, 0, 0, 0.1], [-0.8, 0, 0, 0.1]]
        s = pack(source([[0, 2, 4], [0, 3, 4], [0, 2, 6], [0, 2, 8], [0, 2, 2]], pts, [0, 0, 1, 0, 0]))
        (p,) = maps(s, np.array([box(0), box(0), box(0.8)], float), np.array([box(1.6)]), CFG)
        self.assertEqual(int(p["count"].sum()), 3)
        self.assertEqual(p["owner"][7], -2)
        self.assertEqual(p["added"][8], 1)
        self.assertEqual(p["owner"][9], -2)
        self.assertEqual(p["background"][6], 1)
        self.assertEqual(sum(p["points"]), 0)

    def test_identity_mixed_grid_not_valid_for_strict_association(self):
        s = pack(source([[0, 2, 4], [0, 3, 4]], [[0, 0, 0, 0.1], [0.18, 0, 0, 0.2]], [0, 0]))
        tiny = np.array([[0, 0, 0, 2, 0.1, 0.1, 0], [0.18, 0, 0, 2, 0.1, 0.1, 0]])
        (a,) = maps(s, tiny, [], CFG)
        self.assertEqual(a["owner"][7], -2)
        q = dict(cell=7, target=0, category="empty", usable=True)
        rows = inspect([dict(id="t")], [q], [a], np.ones((1, 15)), np.zeros((1, 15, 3)), CFG)
        self.assertTrue(status(rows[0], 0, 0.5, "A"))
        self.assertTrue(status(rows[0], 0, 0.5, "B"))
        self.assertFalse(status(rows[0], 0, 0.5, "C"))
        self.assertEqual(rows[0]["candidates"][0]["class_name"], "unclear")

    def test_queries_keep_target_ids_and_no_reference(self):
        t = np.array([box(0), box(0.8)])
        (clear,) = maps(pack(source([[0, 2, 4]], [[0, 0, 0, 0.1]], [0])), t, [], CFG)
        (noisy,) = maps(pack(source([[0, 2, 4]], [[0, 0, 0, 0.1]], [1])), t, [], CFG)
        targets, qs, totals = queries(t, ["true-id", "different"], [clear], [noisy], old(), old(["true-id"]))
        self.assertEqual(qs, [dict(cell=7, target=0, category="noise", usable=True)])
        self.assertTrue(targets[0]["m0_miss"])
        self.assertFalse(targets[0]["m1_miss"])
        self.assertEqual(totals["no_clean_ego_reference"], 1)

    def test_evidence_same_denominator_and_empty_zero(self):
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.long)
        ev = torch.tensor([[[2.0, 0.0], [0.0, 0.0]], [[0.0, 2.0], [4.0, 0.0]]])
        valid = torch.tensor([[True, False], [True, True]])
        out, n = moments(coords, dict(point_evidence=ev, point_valid_mask=valid), valid, CFG, 1)
        torch.testing.assert_close(out[0, 0], torch.tensor([7 / 18, 1 / 6, 4 / 9]), atol=1e-6, rtol=0.0)
        self.assertEqual(int(n[0, 0]), 3)
        self.assertFalse(out[0, 1:].any())

    def test_four_shard_contract_no_reordering_or_duplicates(self):
        frames = [(f"scene{i:02}", str(j)) for i in range(6) for j in range(138 + (i == 0))]
        d = shards(frames)
        self.assertEqual(len(frames), 829)
        a, b = d.values()
        self.assertEqual(sorted(a + b), list(range(829)))
        self.assertLessEqual(abs(len(a) - len(b)), 1)
        with self.assertRaises(ValueError):
            shards(frames + [frames[0]])


class FrozenNeighborhood(unittest.TestCase):
    def setUp(self):
        self.src = torch.zeros((3, 15, 2))
        self.src[0, :, 0] = 1
        self.src[1, [6, 7, 8], 0] = torch.tensor([4.0, 2.0, 3.0])
        self.src[2, 7] = torch.tensor([0.8, 0.2])
        self.q = torch.zeros((3, 15))
        self.q[0] = 0.4
        self.q[1, [6, 7, 8]] = 0.75
        self.q[2, 7] = 0.71
        self.occ = self.q > 0.5
        self.owner = torch.full((3, 15), -1, dtype=torch.long)
        self.owner[1, [6, 7, 8]] = torch.tensor([2, 0, 0])
        self.owner[2, 7] = 0
        self.query = torch.tensor([7], dtype=torch.long)
        self.target = torch.tensor([0], dtype=torch.long)
        self.module = Feedback(2, 0.25)

    def pick(self, r, **kw):
        return choose(self.src, self.q, self.occ, self.query, CFG, r, 0.5, 1, **kw)

    def test_true_ids_radius_and_wrong_match(self):
        same = self.pick(1, owners=self.owner, target=self.target, kind="same")
        wrong = self.pick(1, owners=self.owner, target=self.target, kind="wrong", wrong_ref=same)
        self.assertEqual(self.pick(0).donors.tolist(), [[7, 7]])
        self.assertEqual(self.pick(1).donors.tolist(), [[6, 7]])
        self.assertEqual(same.donors.tolist(), [[8, 7]])
        self.assertEqual(wrong.donors.tolist(), [[6, -1]])
        a, b, keep, audit = budget(
            self.module, self.src, self.q, self.query, same, wrong, 0.1, exact_distance=True
        )
        self.assertTrue(keep.all())
        self.assertEqual(audit["messages"], 1)
        torch.testing.assert_close(a.norm(dim=1), b.norm(dim=1))

    def test_same_cell_retains_self_normalizer_and_cav_order(self):
        result = delta(self.module, self.src, self.q, self.query, self.pick(0))
        fixed = self.src[:, 7].reshape(3, 2, 1, 1)
        golden, _ = self.module(fixed, self.q[:, 7, None, None, None], set())
        torch.testing.assert_close(result[0], golden[0, :, 0, 0])
        indices = [0, 2, 1]
        alt = choose(self.src[indices], self.q[indices], self.occ[indices], self.query, CFG, 0, 0.5, 1)
        torch.testing.assert_close(
            result, delta(self.module, self.src[indices], self.q[indices], self.query, alt)
        )

    def test_full_arms_common_queries_and_untouched_cells(self):
        src = self.src.transpose(1, 2).reshape(3, 2, 3, 5)
        q = self.q.reshape(3, 1, 3, 5)
        g = torch.cat((q > 0, q, q, q), dim=1)
        a, _ = self.module(src, q, set())
        row = dict(source=src, grid=g, out=src[0] + a[0])
        before = src.clone()
        physical = [
            dict(count=r.numpy(), owner=o.numpy(), cav=str(i), background=np.zeros(15), added=np.zeros(15))
            for i, (r, o) in enumerate(zip(self.occ, self.owner, strict=True))
        ]
        arm, trace = conduct(self.module, row, physical, [dict(cell=7, target=0, usable=True)], CFG, EXP, True)
        self.assertEqual(tuple(arm), ARMS)
        self.assertTrue(trace["H2-0"]["isolated_ego_no_message"])
        self.assertEqual(trace["B-2b"]["query_sha"], trace["B-4"]["query_sha"])
        self.assertFalse(torch.equal(arm["B-2b"], arm["B-4"]))
        for k in ("B-2a", "B-2b", "B-3", "B-4", "B-5"):
            mask = torch.arange(15) != 7
            torch.testing.assert_close(
                arm[k].flatten(1)[:, mask], row["out"].flatten(1)[:, mask], atol=0, rtol=0
            )
        self.assertTrue(src.equal(before))
        negative, stats = conduct(self.module, row, physical, [], CFG, EXP)
        self.assertEqual(stats["B-4"]["applied_queries"], 0)
        self.assertTrue(row["out"].equal(negative["B-4"]))
