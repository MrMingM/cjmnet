"""Historical bilinear scatter with the numerator exposed before division."""
import torch


def scatter(z, xy, weight, shape, method):
    """One scene only. Discard endpoints outside the physical grid, then discard invalid corners."""
    h, w = shape
    x, y = xy.unbind(1)
    keep = (x >= -0.5) & (x < w - 0.5) & (y >= -0.5) & (y < h - 0.5)
    z, weight, x, y = z[keep], weight[keep], x[keep], y[keep]
    ix, iy = x.floor().long(), y.floor().long()
    dx, dy = x - ix, y - iy
    idx, values = [], []
    packed = torch.cat((z, torch.ones_like(weight[:, None])), 1)
    for ox, oy, fraction in (
        (0, 0, (1 - dx) * (1 - dy)),
        (1, 0, dx * (1 - dy)),
        (0, 1, (1 - dx) * dy),
        (1, 1, dx * dy),
    ):
        px, py = ix + ox, iy + oy
        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        idx.append((py * w + px)[valid])
        values.append(packed[valid] * (fraction * weight)[valid, None])
    idx, values = torch.cat(idx), torch.cat(values)
    result = values.new_zeros((h * w, values.shape[1]))
    if method == "native":
        result = result.index_add(0, idx, values)
    elif method == "sorted":
        # Pairwise reductions within sorted segments. No floating-point prefix sum
        # or atomic collision is needed, including in the gather backward.
        order = torch.argsort(idx, stable=True)
        keys, sums = idx[order], values[order]
        while len(keys) > 1:
            _, counts = torch.unique_consecutive(keys, return_counts=True)
            if len(counts) == len(keys):
                break
            starts = (counts.cumsum(0) - counts).repeat_interleave(counts)
            take = ((torch.arange(len(keys), device=keys.device) - starts) % 2 == 0).nonzero().flatten()
            right = (take + 1).clamp_max(len(keys) - 1)
            paired = (right != take) & (keys[right] == keys[take])
            other = torch.zeros_like(sums[take]).index_copy(
                0, paired.nonzero().flatten(), sums[right[paired]]
            )
            keys, sums = keys[take], sums[take] + other
        result = result.index_copy(0, keys, sums)
    else:
        raise ValueError("Unknown voting implementation")
    packed = result.T.reshape(-1, h, w)
    mass = packed[-1:]
    return packed[:-1], mass
