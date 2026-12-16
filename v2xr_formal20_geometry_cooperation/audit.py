"""Second-stage diagnostics over immutable epoch-20 predictions."""
from itertools import combinations
from math import comb, fsum
import random

from .metrics import fp_at_recall, summary


def fp_buckets(rows, gt_ids, overlap):
    seen = set()
    buckets = {}
    for row in rows:
        anchor = row["anchor_id"]
        if row["tp"]:
            seen.add(row["object_id"])
            continue
        pairs = list(zip(gt_ids, overlap[anchor], strict=True))
        if any(key in seen and value >= .70 for key, value in pairs):
            buckets[anchor] = "Duplicate"
            continue
        best = max((value for _, value in pairs), default=0.)
        if best >= .70:
            raise ValueError("A high-IoU false positive did not match or overlap consumed GT")
        buckets[anchor] = "[0.30,0.70)" if best >= .30 else "[0.10,0.30)" if best >= .10 else "<0.10"
    return buckets


def classify_q(arms):
    if arms.keys() != {"Q00", "Q10", "Q01", "Q11"}:
        raise ValueError("Q replay must contain one complete and independent four-cell family")
    owners = {key: {row["object_id"]: row["anchor_id"] for row in records if row["tp"]}
              for key, records in arms.items()}
    def collect(old, new, target_present):
        output = []
        for target in sorted(owners[new].keys() - owners[old].keys()):
            causes = ((target in owners["Q10"]) == target_present,
                      (target in owners["Q01"]) == target_present)
            cause = {(True, True): "either", (True, False): "score", (False, True): "box",
                     (False, False): "joint"}[causes]
            output.append(dict(object_id=target, mechanism=cause,
                               anchors={key: values.get(target) for key, values in owners.items()}))
        return output
    return dict(rescue=collect("Q00", "Q11", True), harm=collect("Q11", "Q00", False))


def stratified_bc(records, seed):
    """Permute only valid peer both-overlap values, without accepting GT-derived strata."""
    bins = {}
    required = {"weather", "scene", "distance_bin", "modality", "information_bin", "fg_bin", "overlap"}
    for i, row in enumerate(records):
        if not set(row) == required:
            raise ValueError("BC rows must consist entirely of frozen non-GT covariates")
        key = (row["weather"], row["scene"], row["distance_bin"], row["modality"],
               row["information_bin"], row["fg_bin"])
        bins.setdefault(key, []).append(i)
    rng = random.Random(seed)
    values = [row["overlap"] for row in records]
    result = values.copy()
    audit = []
    for key in sorted(bins):
        indices = bins[key]
        donors = rng.sample(indices, len(indices))
        for dst, src in zip(indices, donors, strict=True):
            result[dst] = values[src]
        audit.append(dict(stratum=list(key), n=len(indices), moved=sum(i != j for i, j in zip(indices, donors)),
                          changed_overlap=sum(values[i] != result[i] for i in indices),
                          mean_abs_overlap_change=fsum(abs(result[i] - values[i]) for i in indices) / len(indices)))
    return result, audit


def threshold_audit(frames):
    rows = [row for frame in frames for row in frame["fixed"]["0.7"]["rows"]]
    gt = sum(frame["fixed"]["0.7"]["gt"] for frame in frames)
    return {str(q): fp_at_recall(rows, gt, len(frames), q) for q in (.4, .5)}


def shared_scene_interval(values, seed=20261017, draws=10000):
    if len(values) != 6 or draws < 2:
        raise ValueError("Shared scene interval requires six aligned values and at least two draws")
    rng = random.Random(seed)
    samples = sorted(fsum(values[rng.randrange(6)] for _ in range(6)) / 6 for _ in range(draws))
    return [samples[int(.025 * (draws-1))], samples[int(.975 * (draws-1))]]


def scene_audit(left, right, seed=20261017, draws=10000):
    scenes = sorted({row["scene"] for row in left})
    if len(scenes) != 6 or [x["scene"] for x in left] != [x["scene"] for x in right]:
        raise ValueError("Scene audit requires aligned frame order and exactly six scenes")
    by_scene = {scene: ([x for x in left if x["scene"] == scene], [x for x in right if x["scene"] == scene])
                for scene in scenes}
    def ap(rows, mode="F"):
        return summary(rows, .7, mode)["ap"]
    delta = {scene: 100 * (ap(b) - ap(a)) for scene, (a, b) in by_scene.items()}
    values = list(delta.values())
    omitted = {scene: 100 * (ap([r for r in right if r["scene"] != scene])
                            - ap([r for r in left if r["scene"] != scene])) for scene in scenes}
    mixtures = {}
    for n in range(7):
        for members in combinations(scenes, n):
            selected = set(members)
            mixtures[frozenset(members)] = 100 * ap([b if a["scene"] in selected else a
                                                     for a, b in zip(left, right, strict=True)])
    shapley = {}
    for scene in scenes:
        shapley[scene] = fsum((mixtures[members | {scene}] - value) / (6 * comb(5, len(members)))
                             for members, value in mixtures.items() if scene not in members)
    baseline, full = mixtures[frozenset()], mixtures[frozenset(scenes)]
    if abs(fsum(shapley.values()) - (full - baseline)) > 1e-10:
        raise ValueError("64 replacement scores do not yield additive scene attribution")
    return dict(scene_delta=delta, equal_mean=fsum(delta.values()) / 6,
                equal_interval=shared_scene_interval(values, seed, draws),
                leave_one_out=omitted, f=full-baseline, f_global=100*(ap(right, "F_global")-ap(left, "F_global")),
                shapley=shapley,
                score_receipts=[dict(replaced=sorted(k), ap=v) for k, v in mixtures.items()])
