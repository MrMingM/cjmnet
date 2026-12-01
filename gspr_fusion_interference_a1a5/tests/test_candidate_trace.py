import importlib.util
import sys
import unittest
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from gspr_fusion_interference_a1a5.reference.evaluate import observe_postprocessor, trace_head


@unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'PyTorch unavailable on this machine')
class NativeCandidateTrace(unittest.TestCase):
    def run_trace(self, logits, discard_all=False):
        import torch

        opencood = ModuleType('opencood')
        utils = ModuleType('opencood.utils')
        projected_sizes = []

        def project(boxes, transform):
            projected_sizes.append(len(boxes))
            # Simulate a one-ulp change if the diagnostic projects the entire
            # head in one batch instead of preserving the native candidates.
            return torch.nextafter(boxes, torch.full_like(boxes, torch.inf)) if len(boxes) == 6 else boxes

        def size_filter(boxes, dataset):
            return torch.zeros_like(boxes[:, 0, 0], dtype=torch.bool) if discard_all else boxes[:, 0, 0] != 1

        def nms(boxes, scores, threshold):
            return np.array([0, 2] if len(boxes) else [], dtype=np.int32)

        utils.box_utils = SimpleNamespace(
            boxes_to_corners_3d=lambda boxes, order: boxes[:, None, :3].expand(-1, 8, -1).clone(),
            project_box3d=project, remove_large_pred_bbx=size_filter,
            remove_bbx_abnormal_z=lambda boxes: boxes[:, 0, 0] != 2,
            nms_rotated=nms, get_mask_for_boxes_within_range_torch=lambda boxes, extent: boxes[:, 0, 0] != 5)
        box_utils = utils.box_utils
        params = dict(order='hwl', nms_thresh=.2, target_args={'score_threshold': .5}, anchor_args={'cav_lidar_range': []})
        processor = SimpleNamespace(params=params, dataset='v2xr', delta_to_boxes3d=lambda rm, anchors: rm)
        reg = torch.zeros((1, 6, 7))
        reg[0, :, 0] = torch.arange(6)
        outputs = dict(psm=torch.tensor(logits).reshape(1, 1, 3, 2).permute(0, 3, 1, 2).contiguous(), rm=reg)
        post = dict(anchor_box=None, transformation_matrix=torch.eye(4))

        def official():
            prob = outputs['psm'].permute(0, 2, 3, 1).sigmoid().reshape(-1)
            # The diagnostic must read confidence from the actual native call,
            # including ulp-sized differences from an independent calculation.
            prob = torch.nextafter(prob, torch.zeros_like(prob))
            mask = prob > .5
            rows = torch.masked_select(reg[0], mask[:, None]).reshape(-1, 7)
            scores = torch.masked_select(prob, mask)
            if not len(rows):
                return None, None
            native = box_utils.project_box3d(box_utils.boxes_to_corners_3d(rows, 'hwl'), post['transformation_matrix'])
            valid = box_utils.remove_large_pred_bbx(native, processor.dataset) & box_utils.remove_bbx_abnormal_z(native)
            native, scores = native[valid], scores[valid]
            keep = box_utils.nms_rotated(native, scores, params['nms_thresh'])
            native, scores = native[keep], scores[keep]
            inside = box_utils.get_mask_for_boxes_within_range_torch(native, [])
            return native[inside], scores[inside]

        unobserved = official()
        projected_sizes.clear()
        first_select = torch.masked_select
        stages = {}
        with patch.dict(sys.modules, {'opencood': opencood, 'opencood.utils': utils}):
            with ExitStack() as stack:
                observe_postprocessor(stack, torch, box_utils, stages)
                final = official()
            self.assertIs(torch.masked_select, first_select)
            for actual, expected in zip(final, unobserved, strict=True):
                self.assertTrue(actual is expected or torch.equal(actual, expected))
            result = trace_head(processor, post, outputs, stages, *final)
            self.assertTrue(torch.equal(result[1], stages['scores'][0][0]))
            if len(stages['scores'][1]) and len(final[0]):
                with self.assertRaisesRegex(ValueError, 'final postprocessing disagrees'):
                    trace_head(processor, post, outputs, stages, final[0] + 1, final[1])
        return result, projected_sizes

    def test_native_trace_uses_actual_score_mask_geometry_and_filters(self):
        (_, _, corners, flags, shortlist, kept), projected = self.run_trace([-3., 5., 4., 3., 2., 1.])
        self.assertEqual(projected[:2], [5, 1])
        self.assertNotIn(6, projected)
        self.assertEqual(corners[1:, 0, 0].tolist(), [1., 2., 3., 4., 5.])
        self.assertEqual(flags.tolist(), [0, 1, 1, 5, 3, 4])
        self.assertEqual(shortlist.tolist(), [3, 4, 5])
        self.assertEqual(kept.tolist(), [3, 5])

    def test_native_trace_handles_empty_selection_and_empty_after_filters(self):
        (_, _, _, flags, shortlist, kept), projected = self.run_trace([-3.] * 6)
        self.assertEqual(projected, [6])
        self.assertEqual(flags.tolist(), [0] * 6)
        self.assertEqual((len(shortlist), len(kept)), (0, 0))
        (_, _, _, flags, shortlist, kept), _ = self.run_trace([-3., 5., 4., 3., 2., 1.], discard_all=True)
        self.assertEqual(flags.tolist(), [0, 1, 1, 1, 1, 1])
        self.assertEqual((len(shortlist), len(kept)), (0, 0))
