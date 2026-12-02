"""Optional point loss and gradient comparison against the unchanged original loss."""
def point_loss(output, labels):
    from gspr_supervision.losses import evidential_point_loss

    mask = (labels >= 0) & output['point_valid_mask']
    if ((labels >= 0) & ~output['point_valid_mask']).any():
        raise ValueError('A labelled slot is inactive in the actual GSPR forward')
    if not mask.any():
        return output['point_reliability'].sum() * 0., dict(supervised_points=0)
    return evidential_point_loss(output, labels.to(output['point_reliability'].dtype))


def compare_gradients(original, point, regularizer, model, weight):
    import torch

    parameters = tuple(model.gspr.parameters())

    def grads(loss):
        return torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)

    baseline, added, penalty = (grads(loss) for loss in (original, weight * point, regularizer))

    def dot(first, second):
        return sum(float((a.detach().double()*b.detach().double()).sum()) for a, b in zip(first, second, strict=True)
                   if a is not None and b is not None)

    size = dot(baseline, baseline)**.5
    new = dot(added, added)**.5
    reg = dot(penalty, penalty)**.5
    return dict(original_gspr_gradient_l2=size, weighted_point_gspr_gradient_l2=new, original_regularizer_gradient_l2=reg,
                weighted_point_to_original_gradient_ratio=new/size if size else None,
                point_vs_original_regularizer_cosine=dot(added, penalty)/(new*reg) if new and reg else None,
                weighted_point_to_original_loss_ratio=float((weight*point.detach()/original.detach().abs().clamp_min(1e-12)).cpu()))
