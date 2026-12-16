"""Real-head pre-NMS cross replays and consumed-GT false-positive attribution."""
import torch
from torch.nn import functional as F

from .audit import classify_q, fp_buckets
from .evaluation import match_frame, native_frame


def run_arm(model, execute, arm):
    detector = model.shared.native
    features, ups = [], []
    hooks = [detector.cls_head.register_forward_pre_hook(lambda _, args: features.append(args[0])),
             detector.backbone.deblocks[0].register_forward_hook(lambda _, args, out: ups.append(out))]
    try:
        prediction = execute(arm)
    finally:
        for hook in hooks:
            hook.remove()
    if len(features) != 1 or len(ups) != 1:
        raise ValueError("Actual first-scale upsample or native head observation missing")
    # This observer runs before G3 attaches its residual hook; the first 128 head channels
    # are the final first-scale output after that hook.
    return prediction, features[0], ups[0]


def verify_linear_delta(detector, base, full):
    p10, features10, up10 = base
    p11, features11, up11 = full
    if up10.shape[1] != 128 or not torch.equal(up10, up11):
        raise ValueError("Fixed-attention replay changed the underlying scale-zero upsample")
    if not torch.equal(features10[:, 128:], features11[:, 128:]) or not torch.equal(features10[:, :128], up10):
        raise ValueError("Embedding comparison changed features outside the actual first 128 head channels")
    actual = features11[:, :128] - up11
    result = {}
    for name, head in (("psm", detector.cls_head), ("rm", detector.reg_head)):
        delta = F.conv2d(actual, head.weight[:, :128], None, head.stride, head.padding, head.dilation, head.groups)
        observed = p11[name] - p10[name]
        torch.testing.assert_close(delta, observed, atol=2e-5, rtol=2e-5,
                                   msg=f"{name}: bias-free first-scale logit/delta did not match")
        result[name] = float((delta - observed).abs().max())
    return result


def replay(processor, live, low, high, ground_truth, frame_index):
    from opencood.utils import common_utils
    from support import corner_array

    gt_ids = [str(r["object_id"]) for r in ground_truth]
    polygons = common_utils.convert_format(corner_array(ground_truth))
    arms = {}
    endpoints = (low, high)
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        pred = dict(endpoints[j], psm=endpoints[i]["psm"])
        boxes, scores, ids, stages = native_frame(processor, live, pred)
        matches = match_frame(boxes, scores, ids, ground_truth, frame_index)
        overlap = {} if boxes is None else {
            k: common_utils.compute_iou(poly, polygons).tolist() if len(polygons) else []
            for k, poly in zip(ids, common_utils.convert_format(boxes.cpu().numpy()), strict=True)}
        buckets = fp_buckets(matches["0.7"]["rows"], gt_ids, overlap)
        arms[f"Q{i}{j}"] = dict(fixed=matches, false_positive_buckets=buckets, stages=stages,
                              boxes=[] if boxes is None else boxes.cpu().tolist(), anchors=ids,
                              score=[] if scores is None else scores.cpu().tolist())
    return dict(arms=arms, changes=classify_q({k: v["fixed"]["0.7"]["rows"] for k, v in arms.items()}))


def frame_audit(model, processor, live, execute, fixed, index):
    arms = {arm: run_arm(model, execute, arm) for arm in ("GeoOff", "EmbedOff", "Full")}
    linear = verify_linear_delta(model.shared.native, arms["EmbedOff"], arms["Full"])
    return dict(linear_delta=linear,
                total=replay(processor, live, arms["GeoOff"][0], arms["Full"][0], fixed, index),
                embed=replay(processor, live, arms["EmbedOff"][0], arms["Full"][0], fixed, index))
