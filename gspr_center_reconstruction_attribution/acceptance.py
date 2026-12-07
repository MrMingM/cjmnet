"""Initial equivalence on the first real, paired smoke batch."""
import torch

from gspr_center_reconstruction_r0r3.acceptance import compare
from gspr_observation_guided_center_reconstruction.adapter import Adapter, register as original
from gspr_observation_guided_center_reconstruction.losses import auxiliary as older
from gspr_observation_guided_center_reconstruction.acceptance import real_edges
from gspr_center_reconstruction_r0r3.adapter import register as r2_register

from .auxiliary_losses import auxiliary
from .adapter import register


@torch.no_grad()
def acceptance(model, template, inputs, physical, sides, teacher, cfg, variant):
    model.eval()
    template.eval()
    fields = ("psm", "rm")
    try:
        with Adapter(model, cfg, physical, ramp=1.0) as live:
            a = model(inputs)
        if variant in ("R4", "R5"):
            original(template, "M0", cfg)
            with Adapter(template, cfg, physical):
                b = template(inputs)
            with Adapter(model, cfg, physical, switches=("no_reconstruction",)):
                c = model(inputs)
            output = dict(
                M0={k: compare(a[k], b[k], cfg) for k in fields},
                skip_aux={k: compare(a[k], c[k], cfg) for k in fields},
            )
            if not all(x["out"].equal(x["source"][0]) for x in live.scenes):
                raise ValueError("Geometry-only initialization modified the detector input")
            if variant == "R5":
                register(template, "R4", cfg)
                template.to(next(model.parameters()).device).eval()
                with Adapter(template, cfg, physical):
                    r4 = template(inputs)
                output["R4"] = {k: compare(a[k], r4[k], cfg) for k in fields}
        else:
            output = {}
        # The preflight process holds one official Runtime. These are local copies of its tensors.
        template._raw = template._point_outputs = None
        r2_register(template, "R2", cfg)
        template.to(next(model.parameters()).device).eval()
        with Adapter(template, cfg, physical, ramp=1.0) as shared:
            r2 = template(inputs)
        output["geometry_initial"] = {
            k: max(
                compare(a["vote"][k], b["vote"][k], cfg)
                for a, b in zip(live.scenes, shared.scenes, strict=True)
            )
            for k in ("logits", "offsets")
        }
        if variant == "R6":
            output["R2"] = {k: compare(a[k], r2[k], cfg) for k in fields}
            old, _ = older(shared.scenes, sides, teacher, cfg)
            new, _ = auxiliary(live.scenes, sides, teacher, cfg, "R5")
            output["same_old_mask"] = {k: compare(old[k], new[k], cfg) for k in old}
            output["real_edges"] = real_edges(model, inputs, physical, sides, teacher, cfg)
        elif variant == "R5":
            with Adapter(template, cfg, physical, ramp=0.0) as off:
                template(inputs)
            old, _ = older(off.scenes, sides, teacher, cfg)
            new, _ = auxiliary(live.scenes, sides, teacher, cfg, "R5")
            output["R2_without_write_vs_R5"] = {k: compare(old[k], new[k], cfg) for k in old}
        if variant in ("R4", "R5"):
            output["real_edges"] = real_edges(model, inputs, physical, sides, None, cfg)
        return output
    finally:
        template._raw = template._point_outputs = None
        model.train()
