"""Keep physical observation quality separate from measured feature utilization."""
import numpy as np

from .frozen_operators import feedback_trace
from .spatial import array, distribution, flat_norm, ratio


def baseline(module, row, native_fused, state, cfg):
    src, grid = row["source"], row["grid"]
    attention, contribution, before, clipped = feedback_trace(module, src, grid)
    import torch

    torch.testing.assert_close(contribution, row["contribution"], atol=0, rtol=0)
    torch.testing.assert_close(
        module.gain.sigmoid() * (1 - 0.5 * grid[:1, 1:2]) * clipped[None], row["feedback"], atol=0, rtol=0
    )
    ego, peer = (array(state[k]).ravel() for k in ("ego", "peer"))
    occupied = array(grid[:, 0]).reshape(len(src), -1) > 0
    strong = cfg["strong_quality"]
    sup = array(state["support"]).ravel() > 0
    norm = flat_norm(row["feedback"][0])
    denom_ego = flat_norm(src[0])
    denom_native = flat_norm(native_fused[0] - src[0])
    denom_peer = array(src[1:].norm(dim=1).amax(0)).ravel() if len(src) > 1 else np.zeros_like(norm)
    fallback = np.maximum.reduce(
        [denom_ego, denom_peer, denom_native, np.full_like(norm, cfg["feedback_relative_floor"])]
    )
    references = dict(ego=denom_ego, native_increment=denom_native, peer=denom_peer)
    masks = dict(
        ego_strong=ego >= strong,
        peer_strong_ego_empty=(~occupied[0]) & (peer >= strong),
        peer_strong_ego_weak=occupied[0] & (ego < strong) & (peer >= strong),
        peer_strong_ego_q_zero=(ego == 0) & (peer >= strong),
        peer_strong_ego_q_positive=(ego > 0) & (ego < strong) & (peer >= strong),
        all_weak=(ego < strong) & (peer < strong) & occupied.any(0),
        all_empty=~occupied.any(0),
    )
    groups = {}
    for k, f in masks.items():
        groups[k] = dict(
            cells=int(f.sum()),
            support=ratio((f & sup).sum(), f.sum()),
            near_zero=ratio(((norm / fallback < cfg["feedback_weak_fraction"]) & f).sum(), f.sum()),
            near_absolute_zero=ratio(((norm < cfg["feedback_relative_floor"]) & f).sum(), f.sum()),
            ego=distribution(denom_ego[f]),
            peer=distribution(denom_peer[f]),
            native_increment=distribution(denom_native[f]),
            attention=distribution(array(attention[1:]).reshape(len(src) - 1, len(f))[:, f]),
            contribution=distribution(array(contribution).reshape(len(src) - 1, len(f))[:, f]),
            raw=distribution(flat_norm(before)[f]),
            clipped=distribution(flat_norm(clipped)[f]),
            final=distribution(norm[f]),
            after=distribution(flat_norm(src[0] + row["feedback"][0])[f]),
            utilization={
                name: dict(
                    aggregate=ratio(norm[f].sum(), d[f].sum()),
                    relative=distribution(
                        norm[f] / np.where(d[f] >= cfg["feedback_relative_floor"], d[f], fallback[f])
                    ),
                    unstable=int(((d < cfg["feedback_relative_floor"]) & f).sum()),
                )
                for name, d in references.items()
            },
        )
    return groups, masks


def measure(state, original, masks, footprints):
    if any(not state[k].equal(original[k]) for k in ("weight", "mass", "union", "ego", "peer", "support")):
        raise ValueError("Protection override changed voting or observations")
    delta = flat_norm(state["delta"])
    supported = array(state["support"]).ravel() > 0
    return dict(
        groups={
            k: dict(
                cells=int(f.sum()),
                supported=int((f & supported).sum()),
                written=int((f & (delta > 0)).sum()),
                residual=distribution(delta[f]),
            )
            for k, f in masks.items()
        },
        targets=[
            dict(
                written=int((delta[f] > 0).sum()),
                conflict=int(((masks["peer_strong_ego_empty"] | masks["peer_strong_ego_weak"])[f]).sum()),
                residual=distribution(delta[f]),
            )
            for f in footprints
        ],
    )
