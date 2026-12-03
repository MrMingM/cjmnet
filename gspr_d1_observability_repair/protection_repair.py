"""Separate same-target protection geometry from the historical replacement mask."""
import numpy as np
from scipy.spatial import ConvexHull

from gspr_context_propagation_a7.target_protection import footprint_distance


def footprint_mask(geo, boxes):
    # Same padding and distances as Geometry.protected. Restrict distance work to box bounds.
    result = np.zeros_like(geo.protected)
    for box in boxes:
        xy = box[:, :2]
        polygon = xy[ConvexHull(xy).vertices]
        lower = np.clip(np.floor((xy.min(0)-geo.pad-geo.low[:2])/geo.step[:2]).astype(int),0,geo.grid[:2])
        upper = np.clip(np.ceil((xy.max(0)+geo.pad-geo.low[:2])/geo.step[:2]).astype(int)+1,0,geo.grid[:2])
        x, y = (slice(a,b) for a,b in zip(lower,upper,strict=True))
        area = geo.centers[y, x]
        result[y, x] |= footprint_distance(area, (polygon,), geo.pad) <= geo.pad
    return result


class Protection:
    def __init__(self, geo, ids, fixed, groups, unknown, decisions, historical_protected):
        self.ids = ids
        self.target = [footprint_mask(geo, (box,)) for box in fixed]
        self.group = [footprint_mask(geo, groups[oid]) for oid in ids]
        self.other = footprint_mask(geo, unknown)
        self.legacy_other = footprint_mask(geo,[b for b in historical_protected if not any(np.array_equal(b,c) for c in fixed)])
        self.unresolved = {d['yaml_id'] for d in decisions if d['status'] == 'id_geometry_disagrees'}
        self.verified = {d['target'] for d in decisions if d['status'] in ('id', 'geometry')}
        self.self_overlap_legacy = [bool((mask & footprint_mask(geo, [box for box in groups[oid][1:]
                               if not np.array_equal(box, fixed[i])])).any()) for i,(oid,mask) in enumerate(zip(ids, self.target, strict=True))]

    def legacy_count(self, desired):
        excluded = self.legacy_other.copy()
        for j,mask in enumerate(self.target):
            if j not in desired:
                excluded |= mask
        return sum(not (self.target[i] & excluded).any() for i in desired)

    def select(self, wanted):
        blocked, reasons = set(), {}
        for i in wanted:
            if self.ids[i] in self.unresolved:
                reasons[i] = 'unresolved_same_id'
            elif self.ids[i] not in self.verified:
                reasons[i] = 'no_verified_yaml_identity'
            elif (self.group[i] & self.other).any():
                reasons[i] = 'overlaps_unscored_or_unknown'
            if i in reasons:
                blocked.add(i)
        # A rejected group becomes protected too. Iterate until no surviving group crosses it.
        while True:
            accepted = wanted-blocked
            forbidden = np.zeros_like(self.other)
            for j, mask in enumerate(self.group):
                if j not in accepted:
                    forbidden |= mask
            extra = {i for i in accepted if (self.group[i] & forbidden).any()}
            if not extra:
                break
            blocked |= extra
            reasons.update({i: 'overlaps_unselected_target' for i in extra})
        region = np.zeros_like(self.other)
        for i in accepted:
            region |= self.target[i]
        return region, sorted(accepted), reasons
