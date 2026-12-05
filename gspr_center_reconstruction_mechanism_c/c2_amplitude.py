"""Stagewise norms and clipped residuals, with target-specific vote provenance."""
import numpy as np

from .spatial import array, center_neighborhood, distribution, flat_norm, ratio, separate_targets, vote_parts


def measure(module, cache, state, meta, boxes, footprints, base, cfg):
    owner, _, cav, cells = meta
    weight = array(state["weight"])
    parts = separate_targets(vote_parts(cache["xy"], weight, cfg), owner)
    mass = array(state["mass"]).ravel()
    support = array(state["support"]).ravel() > 0
    local, reference = (array(state[k]).ravel() for k in ("local", "reference"))
    stages = {k: flat_norm(state[k]) for k in ("numerator", "voted", "raw", "bounded", "delta")}
    gain = float(module.gain.sigmoid())
    stages["gated"] = stages["delta"] / gain
    anchor, projected = (flat_norm(cache[k], 1) for k in ("anchor", "projected"))
    anchor_base = flat_norm(base)
    region = np.zeros(mass.shape, bool)
    targets = []
    affected = support & (array(state["gate"]).ravel() > 0)
    clipped = stages["raw"] > np.maximum(reference, 1e-8)
    for t, f in enumerate(footprints):
        region[f] = True
        center = center_neighborhood(boxes[t], cfg)
        own = owner == t
        active = own & (weight > 0)
        # Offsets may land outside the target footprint. Keep center, footprint and source mass distinct.
        own_sites, tmass = parts.get(t, (np.empty(0, int), 0.0))
        writes = f[stages["delta"][f] > 0]
        possible = f[affected[f]]
        targets.append(
            dict(
                anchors=int(own.sum()),
                active_foreground=int(active.sum()),
                source_count=int(np.unique(cav[active]).size),
                deduplicated_anchors=int(np.unique(cells[active]).size),
                self_landed_mass=tmass,
                self_voted_cells=len(own_sites),
                center_mass=float(mass[center].sum()),
                mass=distribution(mass[f]),
                anchor=distribution(anchor[own]),
                projected=distribution(projected[own]),
                stages={k: distribution(x[f]) for k, x in stages.items()},
                relative_write=ratio(stages["delta"][writes].sum(), anchor_base[writes].sum()),
                clip=ratio(clipped[possible].sum(), len(possible)),
                center_clip=ratio((clipped[center] & affected[center]).sum(), affected[center].sum()),
                local_zero=ratio((local[writes] == 0).sum(), len(writes)),
                tiny_bound=ratio((reference[possible] < 1e-6).sum(), len(possible)),
                clipped_removed=float(
                    np.maximum(stages["raw"][possible] - stages["bounded"][possible], 0).sum()
                ),
            )
        )
    return dict(
        nonzero=int((weight > 0).sum()),
        mass=distribution(mass, True),
        zero_mass=int((mass == 0).sum()),
        source_anchor_norm=distribution(anchor),
        projected_norm=distribution(projected),
        stages={
            k: dict(target=distribution(x[region]), background=distribution(x[~region]))
            for k, x in stages.items()
        },
        clipped=ratio((clipped & affected).sum(), affected.sum()),
        local_zero=ratio(((local == 0) & (stages["delta"] > 0)).sum(), (stages["delta"] > 0).sum()),
        tiny_bound=ratio(((reference < 1e-6) & affected).sum(), affected.sum()),
        clipped_removed=float(np.maximum(stages["raw"][affected] - stages["bounded"][affected], 0).sum()),
        targets=targets,
    )
