"""D6 fixed-GT matching. Statistics below use only held-out predictions and GT."""
import math

import numpy as np

from scorw_diagnostics.ap_audit import ap
from scorw_r3.metrics import iou_matrix, match_matrix

THRESHOLDS = (0.3, 0.5, 0.7)


def matched_output(boxes, scores, gt, audit):
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError('Nonfinite decoded detector output')
    matrix = iou_matrix(boxes, gt, audit)
    matches = {str(q): match_matrix(matrix, scores, q) for q in THRESHOLDS}
    assignments = matches['0.7']['assignments']
    targets = []
    for i, ref in enumerate(gt):
        best_iou = float(matrix[:, i].max()) if len(matrix) else 0.
        overlap_scores = scores[matrix[:, i] >= 0.7]
        target = dict(post_best_iou=best_iou,
                      post_best_score_iou70=float(overlap_scores.max()) if len(overlap_scores) else None)
        if str(i) in assignments:
            p = assignments[str(i)]
            target['matched'] = dict(score=float(scores[p]), iou=float(matrix[p, i]), **box_errors(boxes[p], ref))
        targets.append(target)
    return dict(boxes=boxes.tolist(), scores=scores.tolist(), targets=targets, matches=matches)


def box_errors(box, ref):
    # Matching is BEV. Errors use physical 3-D box axes and 180° box symmetry.
    edges = [(1, 2), (0, 1), (0, 4)]
    dims = [abs(float(np.linalg.norm(box[a] - box[b]) - np.linalg.norm(ref[a] - ref[b]))) for a, b in edges]
    vx, vy = box[1, :2] - box[2, :2], ref[1, :2] - ref[2, :2]
    yaw = math.atan2(float(vx[1]), float(vx[0])) - math.atan2(float(vy[1]), float(vy[0]))
    shift = box.mean(0) - ref.mean(0)
    return dict(center_xy_m=float(np.linalg.norm(shift[:2])), center_z_m=float(abs(shift[2])),
                size_abs_m=dims, yaw_abs_deg=abs(math.degrees((yaw + math.pi / 2) % math.pi - math.pi / 2)))


def raw_target_scores(runtime, pred, gt, audit):
    """Best pre-threshold score at IoU >= 0.7, even when the target was missed."""
    torch = runtime.torch
    scores = torch.sigmoid(pred['psm'].permute(0, 2, 3, 1)).reshape(-1).cpu().numpy()
    raw = runtime.post.delta_to_boxes3d(pred['rm'], runtime.anchors)[0]
    corners = runtime.box.boxes_to_corners_3d(raw, order=runtime.post.params['order']).cpu().numpy()
    if not np.isfinite(corners).all() or len(corners) != len(scores):
        raise ValueError('Invalid raw anchor decode')
    lo, hi = corners[:, :4, :2].min(1), corners[:, :4, :2].max(1)
    rows = []
    for box in gt:
        low, high = box[:4, :2].min(0), box[:4, :2].max(0)
        candidates = np.flatnonzero(((hi > low) & (lo < high)).all(axis=1))
        # Very small decoded boxes can degenerate at float32 precision. Count them explicitly.
        polys = runtime.common.convert_format(corners[candidates]) if len(candidates) else []
        valid = np.asarray([p.is_valid and not p.is_empty and np.isfinite(p.area) and p.area > 0 for p in polys], dtype=bool)
        picked = candidates[valid]
        ious = iou_matrix(corners[picked], box[None, ...], audit).ravel()
        qualifying = picked[ious >= 0.7]
        best = int(qualifying[np.argmax(scores[qualifying])]) if len(qualifying) else None
        rows.append(dict(raw_best_score_iou70=float(scores[best]) if best is not None else None,
                         raw_best_iou=float(ious.max()) if len(ious) else 0.,
                         invalid_overlapping_anchors=int((~valid).sum())))
    return rows


def stats(rows):
    return dict(global_ap=ap(rows, True), historical_frame_order_ap=ap(rows, False),
                **{key: sum(row[key] for row in rows) for key in ('TP', 'FP', 'FN', 'gt')})


class Stratified:
    def __init__(self, edges, dimension):
        self.edges, self.dimension = edges, dimension
        self.strata = {str(q): [dict(TP=0, FN=0, gt=0, _rows=[]) for _ in edges] for q in THRESHOLDS}

    def add(self, frame, result):
        edges = self.edges
        mask = np.searchsorted(edges[1:], frame[self.dimension], side='right')
        if self.dimension == 'distance_m':
            boxes = np.asarray(result['boxes'], dtype=np.float32).reshape(-1, 8, 3)
            pred_dist = np.linalg.norm(boxes.mean(1), axis=1)
            pred_bins = np.searchsorted(edges[1:], pred_dist, side='right')
            order = np.argsort(-np.asarray(result['scores']))
        else:
            pred_bins = order = None
        gt_counts = np.bincount(mask, minlength=len(edges))
        for q, cells in self.strata.items():
            self._add(result['matches'][q], gt_counts, mask, pred_bins, order, cells)

    def _add(self, row, gt_counts, mask, pred_bins, order, strata):
        if pred_bins is not None:
            groups = pred_bins.copy()
            for gi, pi in row['assignments'].items():
                groups[pi] = mask[int(gi)]
        tp_counts = np.bincount(mask[row['matched_gt']], minlength=len(self.edges))
        for i, cell in enumerate(strata):
            n, tp = int(gt_counts[i]), int(tp_counts[i])
            cell['TP'] += tp
            cell['FN'] += n - tp
            cell['gt'] += n
            if pred_bins is not None:
                keep = groups[order] == i
                cell['_rows'].append(dict(gt=n, **{k: np.asarray(row[k])[keep].tolist() for k in ('tp', 'fp', 'score')}))

    def summary(self):
        result = {}
        for q, strata in self.strata.items():
            result[q] = []
            for i, cell in enumerate(strata):
                out = {k: v for k, v in cell.items() if k != '_rows'}
                out['low'] = self.edges[i]
                out['high_exclusive'] = self.edges[i + 1] if i + 1 < len(self.edges) else None
                out['recall'] = cell['TP'] / cell['gt'] if cell['gt'] else None
                if self.dimension == 'distance_m':
                    out.update(global_ap=ap(cell['_rows'], True), FP=sum(sum(v['fp']) for v in cell['_rows']))
                result[q].append(out)
        return result


def false_positive_transitions(left, right):
    from scorw_repair.iou_audit import IoUAudit
    lidx = left['matches']['0.7']['unmatched_prediction']
    ridx = right['matches']['0.7']['unmatched_prediction']
    boxes = np.asarray(left['boxes'], dtype=np.float32).reshape(-1, 8, 3)[lidx]
    pred = np.asarray(right['boxes'], dtype=np.float32).reshape(-1, 8, 3)[ridx]
    mat = iou_matrix(pred, boxes, IoUAudit())
    pairing = match_matrix(mat, np.asarray(right['scores'])[ridx], 0.7)
    return dict(shared=pairing['TP'], new=pairing['FP'], removed=pairing['FN'],
                new_indices=[ridx[i] for i in pairing['unmatched_prediction']],
                removed_indices=[lidx[i] for i in sorted(set(range(len(lidx))) - set(pairing['matched_gt']))])


def comparable_pairs(base, experiment):
    shared = sorted(set(base['matches']['0.7']['matched_gt']) & set(experiment['matches']['0.7']['matched_gt']))
    metrics = {key: [] for key in ('score', 'iou', 'center_xy_m', 'center_z_m', 'size_abs_m', 'yaw_abs_deg')}
    for i in shared:
        left, right = base['targets'][i]['matched'], experiment['targets'][i]['matched']
        for key, values in metrics.items():
            values.append((np.asarray(right[key]) - np.asarray(left[key])).tolist())
    return metrics


def bootstrap_scores(scene_rows, draws):
    """Audited global ordering and one pooled AP per paired scene draw."""
    packed = []
    for rows in scene_rows:
        packed.append((sum(r['gt'] for r in rows), *[
            np.concatenate([np.asarray(r[k], dtype=dtype) for r in rows])
            for k, dtype in (('score', np.float64), ('tp', np.int32))]))
    output = np.full(len(draws), np.nan)
    for i, draw in enumerate(draws):
        gt = sum(packed[j][0] for j in draw)
        if not gt:
            continue
        scores = np.concatenate([packed[j][1] for j in draw])
        tp = np.concatenate([packed[j][2] for j in draw])[np.argsort(-scores)]
        if not tp.size:
            output[i] = 0.
            continue
        precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
        output[i] = np.dot(tp, np.maximum.accumulate(precision[::-1])[::-1]) / gt
    return output
