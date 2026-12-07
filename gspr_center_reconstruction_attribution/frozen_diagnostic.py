"""Single-variable D1–D4 interventions on captured R2/R6 tensors."""
from contextlib import ExitStack

import torch
from torch import nn

from gspr_center_reconstruction_mechanism_c.frozen_adapter import cached_predict
from gspr_observation_guided_center_reconstruction.operators import bounded


def no_bias(conv, x):
    if not isinstance(conv, nn.Conv2d) or conv.padding_mode != "zeros":
        raise ValueError("Unexpected historical refine convolution")
    return torch.nn.functional.conv2d(
        x, conv.weight, None, conv.stride, conv.padding, conv.dilation, conv.groups
    )


@torch.inference_mode()
def intervention(module, vote, keys):
    st = vote["stages"]
    if tuple(type(x) for x in module.refine) != (nn.Conv2d, nn.SiLU, nn.Conv2d):
        raise ValueError("R2 refine layout differs")
    voted = st["voted"]
    zero = module.refine(torch.zeros_like(voted)[None])[0]
    if not torch.equal(module.gain.sigmoid() * st["gate"] * st["bounded"], vote["delta"]):
        raise ValueError("The captured frozen write differs from the original R2 forward")
    choices = {"D2": zero, "D4": st["raw"] - zero}
    if "D3" in keys:
        first, act, last = module.refine
        choices["D3"] = no_bias(last, act(no_bias(first, voted[None])))[0]
    outputs = {}
    for k in keys:
        raw = choices[k]
        limited = bounded(raw, st["reference"])
        delta = module.gain.sigmoid() * st["gate"] * limited
        if not torch.isfinite(delta).all() or delta[:, st["gate"][0] == 0].any():
            raise ValueError("Frozen intervention modified a protected site or was nonfinite")
        outputs[k] = dict(raw=raw, limited=limited, delta=delta)
    return outputs


@torch.inference_mode()
def downstream(model, capture, ds, sample, ego, verify=False):
    heads = {}

    def observe(k):
        def hook(_, args, out):
            heads[k] = out

        return hook

    with ExitStack() as stack:
        for k, module in (("psm", model.cls_head), ("rm", model.reg_head)):
            stack.callback(module.register_forward_hook(observe(k)).remove)
        pred = cached_predict(model, capture, ds, sample, ego, verify=verify)
    changes = {}
    for k, v in heads.items():
        d = (v - capture.heads[k]).abs()
        changes[k] = dict(n=d.numel(), changed=int((d != 0).sum()), max=float(d.max()), sum=float(d.sum()))
    return pred, changes
