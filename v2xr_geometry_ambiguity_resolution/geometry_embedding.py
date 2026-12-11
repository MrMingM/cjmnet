"""Add only a supported first-scale output residual after the native upsampling."""
import torch


def inject(ups, module, descriptors, support, scale):
    residual = module(descriptors) * support[:, None].detach() * scale
    result = ups + residual.to(ups.dtype)
    return result, residual


@torch.no_grad()
def response(residual, reference, scenes, physical, target):
    if residual is None:
        return {}
    old = reference.float().square().sum(1)
    new = residual.float().square().sum(1)
    empty = torch.stack([~m.any(0) for m in physical.split(scenes)])
    peer_only = torch.stack([~m[0] & m[1:].any(0) for m in physical.split(scenes)])
    if new[empty].count_nonzero().item():
        raise ValueError("Nonzero geometry residual without physical support")
    result = dict(residual_l2=float(new.sum().sqrt()),
                  relative_l2=float((new.sum() / old.sum().clamp_min(1e-30)).sqrt()),
                  empty_cells=int(empty.sum()), peer_only_cells=int(peer_only.sum()),
                  peer_only_energy=float(new[peer_only].sum()))
    if target is not None:
        inside = torch.stack([torch.as_tensor(sc["footprint"], device=new.device) for sc in target])
        result.update(inside_target_energy=float(new[inside].sum()), inside_target_cells=int(inside.sum()),
                      outside_target_energy=float(new[~inside].sum()), outside_target_cells=int((~inside).sum()))
    return result
