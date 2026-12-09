"""Measure executed convolution, linear and attention MACs on a common frame probe."""
from collections import Counter
from contextlib import ExitStack
import math
from time import perf_counter

import torch


class MacCounter(ExitStack):
    def __init__(self, model, feedback=False):
        super().__init__()
        self.model = model
        self.feedback = feedback
        self.counts = Counter()

    def __enter__(self):
        super().__enter__()
        for name, m in self.model.named_modules():
            fn = None
            if isinstance(m, torch.nn.Conv2d):
                fn = lambda layer,x,y: y.numel()*(layer.in_channels//layer.groups)*math.prod(layer.kernel_size)
            elif isinstance(m, torch.nn.ConvTranspose2d):
                fn = lambda layer,x,y: x[0].numel()*(layer.out_channels//layer.groups)*math.prod(layer.kernel_size)
            elif isinstance(m, torch.nn.Linear):
                fn = lambda layer,x,y: y.numel()*layer.in_features
            elif type(m).__name__ == "ScaledDotProductAttention":
                fn = lambda layer,x,y: x[0].shape[0]*x[0].shape[1]*x[1].shape[1]*(x[0].shape[2]+x[2].shape[2])
            if fn:
                self.callback(m.register_forward_hook(self.observer(name,fn)).remove)
        if self.feedback:
            self.callback(self.model.og_feedback.register_forward_hook(self.feedback_work).remove)
        return self

    def observer(self,name,fn):
        def count(layer,x,y):
            self.counts[name] += fn(layer,x,y)
        return count

    def feedback_work(self,_,args,outputs):
        src = args[0]
        self.counts["og_feedback.similarity_and_weighted_sum"] += src[0].numel()*(len(src)+len(src)-1)


@torch.inference_mode()
def probe(rt, ds, sample, make_adapter, bare=False, feedback=False):
    run = lambda: rt.infer(ds,sample,sample["slots"],
                          hooks=() if bare else (make_adapter(),),candidate_trace=False)
    run()
    run()
    torch.cuda.synchronize()
    times = []
    torch.cuda.reset_peak_memory_stats(rt.device)
    for _ in range(3):
        t = perf_counter()
        run()
        torch.cuda.synchronize()
        times.append(perf_counter()-t)
    peak = torch.cuda.max_memory_allocated(rt.device)
    # Count in a separate forward so hook overhead does not enter the timing.
    with MacCounter(rt.model,feedback) as counter:
        run()
    return dict(samples_seconds=times, macs=sum(counter.counts.values()), macs_by_operator=counter.counts,
                peak_bytes=peak, roster=len(sample["slots"]), includes_postprocess=True)


def parameters(model,feedback):
    n = {k:v.numel() for k,v in model.named_parameters()}
    geo = sum(v for k,v in n.items() if k.startswith("og_vote."))
    fb = sum(v for k,v in n.items() if k.startswith("og_feedback."))
    return dict(training=sum(n.values()),deployment=sum(n.values())-geo-(0 if feedback else fb),
                geometry=geo,feedback=fb,mac_definition="executed Conv2d, ConvTranspose2d, Linear, official attention matrix products and Feedback dot/weighted sum; excludes elementwise/reductions/voxelization/postprocess")
