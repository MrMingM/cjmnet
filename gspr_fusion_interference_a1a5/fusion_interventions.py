"""Edit only the ego attention output of one official fusion layer."""
import math


class Fusion:
    def __init__(self, x, output, sqrt_dim):
        import torch

        a, c, h, w = x.shape
        self.x, self.output, self.scale, self.shape = x, output, sqrt_dim, (h, w)
        self.z = x.view(a, c, -1).permute(2, 0, 1)
        logits = torch.bmm(self.z, self.z.transpose(1, 2)) / self.scale
        weights = logits.softmax(dim=-1)
        native = torch.bmm(weights, self.z).permute(1, 2, 0).view(a, c, h, w)[:1]
        if not torch.equal(native, output):
            raise ValueError('Explicit attention does not exactly reproduce official AttFusion')
        self.logits, self.weights = logits[:, :1].contiguous(), weights[:, :1].contiguous()

    def norms(self):
        return self.z.norm(dim=-1).cpu().numpy()

    def edit(self, operator, plan):
        import torch
        from torch.nn.functional import cosine_similarity

        mask = torch.as_tensor(plan.mask, device=self.z.device)
        donor = torch.as_tensor(plan.donor, device=self.z.device)
        support = torch.as_tensor(plan.support, device=self.z.device)
        if mask.shape != self.z.shape[:2] or support.shape != mask.shape or donor.shape != mask.shape[:1]:
            raise ValueError('Intervention mask does not align with the native fusion scale')
        any_edit = mask.any(dim=1)
        valid = (support & ~mask).any(dim=1)
        if operator == 'A3':
            valid &= (donor > 0) & (donor < self.z.shape[1]) & mask[:, 0]
            valid &= support.gather(1, donor.clamp(0, self.z.shape[1]-1).unsqueeze(1)).squeeze(1)
        ids = (any_edit & valid).nonzero(as_tuple=True)[0]
        stats = dict(sites=int(ids.numel()), requested_sites=int(any_edit.sum()),
                     no_valid_source_sites=int((any_edit & ~valid).sum()), grid_sites=len(mask), sources=0)
        if not len(ids) or self.z.shape[1] == 1:
            return self.output, stats
        z, drop, before = self.z[ids], mask[ids], self.weights[ids]
        q, weights, v = z[:, :1], before, z
        if operator in ('A1', 'A2'):
            v = z.masked_fill(drop.unsqueeze(2), 0)
            if operator == 'A2':
                weights = self.logits[ids].masked_fill(drop.unsqueeze(1), -torch.inf).softmax(dim=-1)
                if weights.masked_select(drop.unsqueeze(1)).count_nonzero():
                    raise ValueError('Masked Key received attention')
        elif operator == 'A3':
            q = z[torch.arange(len(ids), device=z.device), donor[ids]].unsqueeze(1)
            weights = (torch.bmm(q, z.transpose(1, 2)) / self.scale).softmax(dim=-1)
        else:
            raise ValueError(f'Unknown operator {operator}')
        if operator == 'A1' and not torch.equal(weights, before):
            raise ValueError('A1 changed original attention')
        if operator in ('A2', 'A3') and not torch.allclose(weights.sum(dim=-1), torch.ones_like(weights[..., 0]), atol=1e-6, rtol=0):
            raise ValueError('Edited attention is not normalized')
        if operator == 'A3' and v is not z:
            raise ValueError('A3 changed original Key or Value')
        value = torch.bmm(weights, v).squeeze(1)
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite edited fusion output')
        result = self.output.clone(memory_format=torch.contiguous_format)
        old = self.output[0].reshape(z.shape[-1], -1).T[ids]
        flat = result[0].view(z.shape[-1], -1)
        # Arithmetic-equivalent A1/A2/A3 edits (e.g. all-zero dropped Values)
        # can remain unchanged. Track applied sites and measured amplitude separately.
        flat[:, ids] = value.T
        untouched = torch.ones(len(mask), dtype=torch.bool, device=z.device)
        untouched[ids] = False
        if not torch.equal(flat[:, untouched], self.output[0].reshape(z.shape[-1], -1)[:, untouched]):
            raise ValueError('Unselected fusion positions changed')
        peer = support[ids].clone()
        peer[:, 0] = False
        peer &= ~drop
        b, w = before.squeeze(1), weights.squeeze(1)

        def mass(weight, flags):
            return (weight*flags).sum()

        def entropy(weight):
            return -(weight * weight.clamp_min(torch.finfo(weight.dtype).tiny).log()).sum()

        measures = dict(ego_weight_before=b[:, 0].sum(), ego_weight_after=w[:, 0].sum(),
            missing_weight_before=mass(b, drop), missing_weight_after=mass(w, drop),
            supported_peer_weight_before=mass(b, peer), supported_peer_weight_after=mass(w, peer),
            entropy_before=entropy(b), entropy_after=entropy(w),
            normalized_entropy_before=entropy(b)/math.log(b.shape[1]),
            normalized_entropy_after=entropy(w)/math.log(w.shape[1]),
            query_norm_before=z[:, 0].norm(dim=-1).sum(), query_norm_after=q[:, 0].norm(dim=-1).sum(),
            query_peer_cosine_before=(cosine_similarity(z[:, :1], z, dim=-1)*peer).sum(),
            query_peer_cosine_after=(cosine_similarity(q, z, dim=-1)*peer).sum(),
            value_norm_before=z.norm(dim=-1).sum(), value_norm_after=v.norm(dim=-1).sum(),
            fusion_squared_delta=(old-value).square().sum(),
            changed_sites=(old != value).any(dim=1).sum(), peer_pairs=peer.sum(),
            sources=drop.sum(), values=drop.new_tensor(z.shape[0]*z.shape[1], dtype=torch.int64),
            fusion_components=drop.new_tensor(value.numel(), dtype=torch.int64))
        stats.update({name: scalar.item() for name, scalar in zip(measures, torch.stack(list(measures.values())).cpu(), strict=True)})
        return result, stats
