"""Capture one official forward, then run the native detection suffix for each intervention."""
import torch

from gspr_context_propagation_a7.evaluate import postprocess
from gspr_observation_guided_center_reconstruction.adapter import Adapter


class Capture(Adapter):
    def __enter__(self):
        super().__enter__()
        self.heads = {}
        for name, module in (("psm", self.model.cls_head), ("rm", self.model.reg_head)):
            self.callback(module.register_forward_hook(self.head_hook(name)).remove)
        self.callback(self.model.backbone.deblocks[0].register_forward_hook(self.cache_first).remove)
        return self

    def head_hook(self, name):
        def save(module, args, out):
            self.heads[name] = out

        return save

    def mix(self, module, args, fused):
        super().mix(module, args, fused)
        if len(self.scenes) != 1:
            raise ValueError("Frozen frame cache requires a single scene")
        self.fused = fused
        self.record = args[1]

    def cache_first(self, module, args, out):
        self.first = out


@torch.inference_mode()
def prefix(model, data, cfg, physical):
    """Teacher alignment on training data needs the original shallow feature only."""
    capture = Capture(model, cfg, physical)

    def pad_roster(module, args, output):
        original = output["spatial_features"]
        missing = int(data["record_len"].sum()) - len(original)
        if missing > 0:
            merged = torch.cat((original, original.new_zeros((missing, *original.shape[1:]))))
            output.update(spatial_features=merged, spatial_features_3d=merged.unsqueeze(2))

    with capture:
        capture.callback(model.scatter.register_forward_hook(pad_roster).remove)
        batch = dict(data["processed_lidar"], record_len=data["record_len"])
        if not len(batch["voxel_coords"]):
            return None
        spatial = model.scatter(model.pillar_vfe(batch))["spatial_features"]
        first = model.backbone.blocks[0](spatial)
        model.backbone.fuse_modules[0](first, data["record_len"])
    return capture.scenes[0]


@torch.inference_mode()
def cached_predict(model, capture, ds, sample, ego, verify=False):
    backbone = model.backbone
    if backbone.compress or len(backbone.blocks) != 3 or len(backbone.deblocks) != 3:
        raise ValueError("Unexpected official suffix layout")
    source = capture.scenes[0]["source"]
    index = capture.starts
    data = source.index_copy(0, index, ego[None])
    ups = [capture.first]
    for block, fuse, deblock in zip(
        backbone.blocks[1:], backbone.fuse_modules[1:], backbone.deblocks[1:], strict=True
    ):
        data = block(data)
        ups.append(deblock(fuse(data, capture.record)))
    head = torch.cat(ups, dim=1)
    outputs = dict(psm=model.cls_head(head), rm=model.reg_head(head))
    if any(not torch.isfinite(x).all() for x in outputs.values()):
        raise ValueError("Nonfinite cached detector output")
    post = {k: sample["ego"][k].to(head.device) for k in ("anchor_box", "transformation_matrix")}
    prediction = postprocess(
        ds.models["clean"].post_processor, post, outputs, sample["fixed"], sample["corners"], False
    )
    if verify:
        for name, actual in outputs.items():
            torch.testing.assert_close(
                actual,
                capture.heads[name],
                atol=capture.cfg["baseline_atol"],
                rtol=capture.cfg["baseline_rtol"],
            )
        prediction["head_max_difference"] = {
            k: float((v - capture.heads[k]).abs().max()) for k, v in outputs.items()
        }
    return prediction
