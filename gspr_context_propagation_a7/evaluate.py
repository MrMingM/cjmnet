"""Official V2X-R F scoring and a read-only native postprocessing trace."""
from collections import Counter
from contextlib import ExitStack
import math

import numpy as np

from .common import patched

STAGES = ('localization', 'classification_threshold', 'box_size_or_height', 'nms_top1000',
          'nms_suppression', 'range_filter', 'evaluation_assignment')
THRESHOLDS = (.3, .5, .7)
BOX_TRACE = dict(projected='project_box3d', size='remove_large_pred_bbx',
                 height='remove_bbx_abnormal_z', range='get_mask_for_boxes_within_range_torch')


def match(boxes, scores, fixed, gt):
    import torch
    from evaluate import official_match_trace, statistics

    stat = statistics()
    ids = [str(r['object_id']) for r in fixed]
    pairs = {}
    for level in THRESHOLDS:
        matches, _ = official_match_trace(boxes, scores, torch.from_numpy(gt), ids, stat, level)
        pairs[str(level)] = {**stat[level], 'pairs': matches}
    return pairs


def postprocess(processor, post, outputs, fixed, gt, capture=True):
    import torch
    from opencood.utils import box_utils
    from geometry_warnings import checked_intersections

    trace = {}
    with checked_intersections() as warnings:
        with ExitStack() as stack:
            if capture:
                observe_postprocessor(stack, torch, box_utils, trace)
            boxes, scores = processor.post_process({'ego': post}, {'ego': outputs})
        if boxes is not None and (not torch.isfinite(boxes).all() or not torch.isfinite(scores).all()):
            raise ValueError('Nonfinite native final detection')
        pairs = match(boxes, scores, fixed, gt)
    out = dict(boxes=[] if boxes is None else boxes.cpu().tolist(), scores=[] if scores is None else scores.cpu().tolist(),
               none=boxes is None, matches=pairs, geometry_warnings=dict(warnings))
    if capture:
        out['targets'] = trace_candidates(processor, post, outputs, gt, trace, boxes, scores, fixed, pairs)
    return out


def observe_postprocessor(stack, torch, box_utils, trace):
    """Record the single ego head's actual masks and tensors; pass through original returns."""
    def save(key, value):
        if key in trace:
            raise ValueError(f'Official postprocessor called {key} more than once for one ego head')
        trace[key] = value

    def watch(key, function):
        def wrapper(*args, **kwargs):
            result = function(*args, **kwargs)
            save(key, result)
            return result
        return wrapper

    select, nms = torch.masked_select, box_utils.nms_rotated

    def observe_scores(values, mask, *args, **kwargs):
        result = select(values, mask, *args, **kwargs)
        # The other official call selects the N x 7 box parameters.
        if values.ndim == 1:
            save('scores', (values, mask, result))
        return result

    def observe_nms(boxes, scores, threshold):
        keep = nms(boxes, scores, threshold)
        save('nms', (boxes, scores, keep))
        return keep

    stack.enter_context(patched(torch, 'masked_select', observe_scores))
    for key, name in BOX_TRACE.items():
        stack.enter_context(patched(box_utils, name, watch(key, getattr(box_utils, name))))
    stack.enter_context(patched(box_utils, 'nms_rotated', observe_nms))


def anchor_stages(score_mask, valid, nms_scores, keep, range_mask):
    """Follow native stable row selection, then the original NMS score order and indices."""
    selected = np.flatnonzero(score_mask)
    flags = np.zeros(len(score_mask), np.uint8)
    if valid.dtype != bool or valid.shape != selected.shape:
        raise ValueError('Native size/height mask does not match the score-selected anchors')
    above = selected[valid]
    if nms_scores.shape != above.shape:
        raise ValueError('Native pre-NMS scores do not match the filtered anchors')
    if (keep.ndim != 1 or keep.dtype.kind not in 'iu' or np.any(keep < 0) or np.any(keep >= len(above))
            or len(keep) != len(np.unique(keep))):
        raise ValueError('Native NMS returned invalid indices')
    shortlist = above[nms_scores.argsort()[::-1][:1000]]
    kept = above[keep]
    if not np.isin(kept, shortlist).all():
        raise ValueError('Native NMS kept an anchor outside its top 1000 scores')
    if range_mask.dtype != bool or range_mask.shape != kept.shape:
        raise ValueError('Native range mask does not match the NMS-kept anchors')
    for stage, ids in enumerate((selected, above, shortlist, kept, kept[range_mask]), 1):
        flags[ids] = stage
    return flags, shortlist, kept


def trace_candidates(processor, post, outputs, gt, trace, final, scores, fixed, pairs):
    import shapely
    import torch
    from opencood.utils import box_utils

    logits = outputs['psm'].permute(0, 2, 3, 1).reshape(-1)
    if 'scores' not in trace:
        raise ValueError('Native postprocessor did not expose its score selection')
    confidence, score_mask, threshold_scores = trace['scores']
    decoded = processor.delta_to_boxes3d(outputs['rm'], post['anchor_box'])[0]
    if (confidence.shape != logits.shape or score_mask.shape != logits.shape or score_mask.dtype != torch.bool
            or len(decoded) != len(logits) or not torch.isfinite(decoded).all()):
        raise ValueError('Malformed native classification mask or nonfinite/malformed decoded head output')
    score_mask_cpu = score_mask.cpu().numpy()
    selected = len(threshold_scores)
    if selected != int(score_mask_cpu.sum()):
        raise ValueError('Native score mask and selected score count disagree')
    flags = np.zeros(len(logits), np.uint8)
    shortlist, kept = np.empty(0, int), np.empty(0, int)
    corners = decoded.new_empty((len(decoded), 8, 3))
    if selected:
        projected = trace['projected']
        if projected.shape != (selected, 8, 3):
            raise ValueError('Native score-selected anchors and projected box count disagree')
        corners[score_mask] = projected
        valid = trace['size'] & trace['height']
        nms_boxes, nms_scores, keep = trace['nms']
        range_mask = trace['range']
        flags, shortlist, kept = anchor_stages(score_mask_cpu, valid.cpu().numpy(),
                                               nms_scores.cpu().numpy(), np.asarray(keep), range_mask.cpu().numpy())
        if not torch.equal(projected[valid], nms_boxes):
            raise ValueError('Native pre-NMS box order disagrees with its size/height masks')
        if not torch.equal(threshold_scores[valid], nms_scores):
            raise ValueError('Native pre-NMS score order disagrees with its size/height masks')
        if (final is None or scores is None or not torch.equal(nms_boxes[keep][range_mask], final)
                or not torch.equal(nms_scores[keep][range_mask], scores)):
            raise ValueError('Native final boxes/scores disagree with its NMS and range outputs')
    elif final is not None or scores is not None or trace.keys() != {'scores'}:
        raise ValueError('Native no-candidate path changed')
    if selected < len(decoded):
        # Only the low-score rows lack official corners. Project those for raw IoU diagnosis.
        rejected = box_utils.boxes_to_corners_3d(decoded[~score_mask], order=processor.params['order'])
        corners[~score_mask] = box_utils.project_box3d(rejected, post['transformation_matrix'])
    if not torch.isfinite(corners).all():
        raise ValueError('Nonfinite decoded head corners')
    xy = corners.cpu().numpy()[:, :4, :2]
    pred_lo, pred_hi = xy.min(1), xy.max(1)
    logit, prob = logits.cpu().numpy(), confidence.cpu().numpy()
    assignments = {str(p['object_id']): p for p in pairs['0.7']['pairs']}
    result = {}
    for ref, row in zip(gt, fixed):
        oid = str(row['object_id'])
        target = ref[:4, :2]
        bound = ((pred_lo < target.max(0)) & (pred_hi > target.min(0))).all(1)
        nearby = np.flatnonzero(bound)
        iou = overlap_xy(xy[nearby], target)
        valid = nearby[iou >= .7]
        best = int(valid[np.argmax(prob[valid])]) if len(valid) else None
        stage = ('detected' if oid in assignments else
                 next((name for i, name in enumerate(STAGES[:-1]) if not (flags[valid] >= i).any()), STAGES[-1]))
        witness = None
        if stage == 'nms_suppression':
            q = np.intersect1d(shortlist, valid)
            for candidate in q[np.argsort(-prob[q])]:
                prefix = shortlist[:np.flatnonzero(shortlist == candidate)[0]]
                earlier = kept[np.isin(kept, prefix)]
                values = overlap_xy(xy[earlier], xy[candidate])
                good = np.flatnonzero(values > processor.params['nms_thresh'])
                if len(good):
                    j = int(good[0])
                    witness = dict(suppressed_anchor=int(candidate), kept_anchor=int(earlier[j]),
                                   overlap=float(values[j]), score=float(prob[candidate]), kept_score=float(prob[earlier[j]]))
                    break
        near_idx = int(nearby[np.argmax(iou)]) if len(nearby) else None
        def val(v, idx):
            return float(v[idx]) if idx is not None else None
        result[oid] = dict(stage=stage, best_raw_iou=float(iou.max(initial=0)),
                           eligible_by_stage=[int((flags[valid] >= k).sum()) for k in range(6)],
                           best_eligible_score=val(prob, best), best_eligible_logit=val(logit, best),
                           best_overlap_score=val(prob, near_idx), suppression_witness=witness)
        if oid in assignments:
            j = assignments[oid]['prediction_index']
            pred = np.asarray(final[j].cpu())
            result[oid].update(box_error(pred, ref), matched_iou=assignments[oid]['iou'], matched_score=float(scores[j]))
    # Keep this import explicit: Shapely 2 provides the vector path used by the original audit.
    if not hasattr(shapely, 'polygons'):
        raise ValueError('Expected Shapely 2 for candidate trace')
    return result


def overlap_xy(boxes, gt):
    import shapely
    if not len(boxes):
        return np.empty(0, dtype=np.float32)
    out = np.zeros(len(boxes), dtype=np.float32)
    polygons = shapely.polygons(boxes)
    valid = shapely.is_valid(polygons) & (shapely.area(polygons) > 0)
    target = shapely.Polygon(gt)
    if not target.is_valid or target.area <= 0:
        return out  # Deliberately degenerate diagnostic candidate, no suppression witness inferred.
    intersects = polygons[valid]
    with np.errstate(invalid='ignore'):
        values = shapely.area(shapely.intersection(intersects, target)) / shapely.area(shapely.union(intersects, target))
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite candidate overlap')
    out[valid] = values
    return out


def box_error(pred, gt):
    shift = pred.mean(0) - gt.mean(0)
    edges = [(1, 2), (0, 1), (0, 4)]
    sizes = [float(abs(np.linalg.norm(pred[a]-pred[b])-np.linalg.norm(gt[a]-gt[b]))) for a, b in edges]
    def yaw(box):
        axis = box[1] - box[2]
        return math.atan2(axis[1], axis[0])
    return dict(center_error_m=float(np.linalg.norm(shift)), size_error_m=sizes,
                yaw_error_deg=abs(math.degrees((yaw(pred) - yaw(gt) + math.pi/2) % math.pi - math.pi/2)))


def ap_stats(rows, threshold):
    from opencood.utils.eval_utils_opv2v import calculate_ap
    gt = sum(r['gt'] for r in rows)
    tp = [v for row in rows for v in row['tp']]
    fp = [v for row in rows for v in row['fp']]
    stat = {threshold: dict(gt=gt, tp=tp.copy(), fp=fp.copy(), score=[])}
    return dict(ap=float(calculate_ap(stat, threshold, False)[0]) if gt else None,
                GT=gt, TP=sum(tp), FP=sum(fp), FN=gt-sum(tp))


def paired_false_positives(base, result):
    def get(row):
        hits = {x['prediction_index'] for x in row['matches']['0.7']['pairs']}
        boxes = np.asarray(row['boxes'], dtype=np.float32).reshape(-1, 8, 3)
        indices = [i for i in np.argsort(-np.asarray(row['scores'])) if i not in hits]
        return boxes[indices, :4, :2], indices
    a, _ = get(base)
    b, bid = get(result)
    available, new = list(range(len(a))), []
    for box, i in zip(b, bid):
        v = overlap_xy(a[available], box)
        if len(v) and v.max() >= .7:
            available.pop(int(v.argmax()))
        else:
            new.append(int(i))
    return dict(new=len(new), removed=len(available), new_indices=new)


def stage_transitions(base, value):
    result = Counter()
    for label, ref in base.get('targets', {}).items():
        got = value['targets'][label]
        result[(ref['stage'], got['stage'])] += 1
    return {f'{a}->{b}': n for (a, b), n in result.items()}
