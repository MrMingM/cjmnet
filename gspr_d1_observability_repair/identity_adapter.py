"""Trace annotation IDs from the native Clean loader and match full box geometry."""
from collections import defaultdict

import numpy as np
from shapely.geometry import MultiPoint

from gspr_context_propagation_a7.common import patched
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset as Native


class Dataset(Native):
    def read_frame(self, index, weather, audited=True):
        if weather != 'clean' or not audited:
            return super().read_frame(index, weather, audited)
        from opencood.utils import box_utils
        from opencood.utils.transformation_utils import x1_to_x2

        native = self.models[weather]
        retrieve = native.retrieve_base_data
        annotations = []

        def capture(*args, **kwargs):
            data, scene, stamp = retrieve(*args, **kwargs)
            ego_pose = next(iter(data.values()))['params']['lidar_pose']
            for cav, item in data.items():
                for oid, obj in item['params']['vehicles'].items():
                    pose = [a+b for a,b in zip(obj['location'], obj['center'], strict=True)] + list(obj['angle'])
                    transform = x1_to_x2(pose, ego_pose)
                    box = box_utils.create_bbx(obj['extent']) @ transform[:3, :3].T + transform[:3, 3]
                    annotations.append((str(oid), str(cav), box))
            return data, scene, stamp

        with patched(native, 'retrieve_base_data', capture):
            item = super().read_frame(index, weather, audited)
        # Ensure the trace has exactly the same box inventory as the frozen parent.
        old = np.unique(np.asarray([box for _, _, box in annotations]).reshape(-1, 8, 3), axis=0)
        if not np.array_equal(np.concatenate((old, item['corners'])), item['protected']):
            raise ValueError('YAML identity trace changed the protection box inventory')
        item['annotations'] = annotations
        return item


def box_description(box):
    hull = MultiPoint(box[:, :2]).convex_hull
    rectangle = np.asarray(hull.minimum_rotated_rectangle.exterior.coords)[:4]
    edges = np.roll(rectangle, -1, axis=0)-rectangle
    size = np.linalg.norm(edges, axis=1)
    direction = edges[np.argmax(size)]
    return box.mean(0), np.asarray([size.max(), size.min(), np.ptp(box[:, 2])]), np.arctan2(*direction[::-1]), hull


def agreement(a, b, cfg):
    c1, s1, yaw1, hull1 = a
    c2, s2, yaw2, hull2 = b
    center = float(np.linalg.norm(c1-c2))
    if center > cfg['center_m']:
        return None
    size = float(np.max(np.abs(s1-s2)/np.maximum(s1, s2)))
    yaw = float(abs(np.degrees((yaw1-yaw2+np.pi/2) % np.pi-np.pi/2)))
    iou = float(hull1.intersection(hull2).area/hull1.union(hull2).area)
    if size > cfg['size_relative'] or yaw > cfg['angle_deg'] or iou < cfg['bev_iou']:
        return None
    return dict(center_m=center, size_relative=size, angle_deg=yaw, bev_iou=iou)


def reconcile(fixed, corners, annotations, cfg):
    ids = [str(r['object_id']) for r in fixed]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate fixed target IDs')
    by_id = dict(zip(ids, corners, strict=True))
    descriptors = {oid: box_description(box) for oid, box in by_id.items()}
    groups = {oid: [box] for oid,box in by_id.items()}
    bundles = defaultdict(list)
    for oid, cav, box in annotations:
        bundles[oid].append((cav, box, box_description(box)))
    linked, unknown, decisions = {}, [], []
    # Reserve identities supported by the official object IDs before using fallback.
    for oid in sorted(bundles, key=lambda k: (k not in by_id, k)):
        sequence = bundles[oid]
        candidates = []
        for target in ([oid] if oid in by_id else ids):
            errors = [agreement(desc, descriptors[target], cfg) for _, _, desc in sequence]
            if all(e is not None for e in errors):
                candidates.append((min(e['bev_iou'] for e in errors), target, errors))
        candidates.sort(reverse=True, key=lambda k: k[0])
        near_tie = len(candidates) > 1 and candidates[0][0]-candidates[1][0] < cfg['ambiguity_iou']
        if not candidates or near_tie or candidates[0][1] in linked:
            reason = ('ambiguous_geometry' if near_tie else 'claimed_by_other_yaml_id' if candidates else
                      'id_geometry_disagrees' if oid in by_id else 'unmatched_unscored_or_unknown')
            unknown.extend(box for _,box,_ in sequence)
            decisions.append(dict(yaml_id=oid, status=reason, candidates=[x[1] for x in candidates], boxes=len(sequence)))
            continue
        _, target, errors = candidates[0]
        linked[target] = oid
        groups[target].extend(box for _,box,_ in sequence)
        decisions.append(dict(yaml_id=oid, target=target, status='id' if oid == target else 'geometry',
                              errors=errors, source_cavs=[cav for cav,_,_ in sequence], boxes=len(sequence)))
    return ids, groups, unknown, decisions
