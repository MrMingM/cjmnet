"""Sparse, per-physical-source center moments of actual bilinear landed votes."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from gspr_center_reconstruction_mechanism_c.spatial import vote_parts
from .spatial import cell_centers, neighbor, offsets, world_cell

EPS = 1e-12


@dataclass
class Source:
    cav: str
    cells: np.ndarray
    quality: np.ndarray
    fg: np.ndarray
    count: np.ndarray
    displacement: np.ndarray
    points: np.ndarray
    sensor_xy: np.ndarray

    @property
    def weights(self):
        return self.quality * self.fg


def perturb(source, key, mode, seed):
    displacement = source.displacement.copy()
    if mode == "Z0":
        displacement.fill(0.0)
    elif mode == "Z1" and not key[-1]:
        # A deterministic rotation per cell preserves every individual length, weight and source.
        prefix = sha256(repr((seed, key[:-1], source.cav)).encode()).digest()
        turn = np.array(
            [
                1
                + (int.from_bytes(sha256(prefix + int(cell).to_bytes(4, "little")).digest()[:4], "little") % 3)
                for cell in source.cells
            ],
            dtype=int,
        )
        a, b = displacement.T.copy()
        displacement[:, 0] = np.choose(turn - 1, (-b, -a, b))
        displacement[:, 1] = np.choose(turn - 1, (a, -b, -a))
    return displacement


class Bank:
    """Store only four positive bilinear corner records per anchor and its source metadata."""

    def __init__(self, source, displacement, cfg, divisor):
        self.source = source
        self.cfg = cfg
        weight = (source.weights / divisor).astype(float)
        centers = cell_centers(source.cells, cfg) + displacement
        xy = (centers - cfg["origin_xy"]) / cfg["step_xy"] - 0.5
        anchor, dest, mass = vote_parts(torch.from_numpy(xy), weight, cfg)
        order = np.argsort(dest, kind="stable")
        self.anchor, self.dest, self.mass = anchor[order], dest[order], mass[order]
        self.centers = centers
        lengths = np.linalg.norm(displacement, axis=1)
        self.audit = dict(
            anchors=len(weight),
            weight=float(weight.sum()),
            landed=float(mass.sum()),
            lost=max(0.0, float(weight.sum() - mass.sum())),
            displacement_norm=float(lengths.sum()),
            distinct_sources=1,
        )
        for name, values, edges in (
            ("offset_m", lengths, [0, 0.25, 0.5, 1.0, 2.0, 3.0, np.inf]),
            ("vote_weight", weight, [0, 0.01, 0.05, 0.2, 0.5, 1.0001]),
            ("foreground", source.fg, [0, 0.2, 0.5, 0.65, 0.8, 1.0001]),
        ):
            count = np.histogram(values, edges)[0]
            self.audit.update(
                {f"{name}_{lo}_{hi}": int(x) for x, lo, hi in zip(count, edges[:-1], edges[1:], strict=True)}
            )
        if not np.isfinite(centers).all() or not np.isfinite(weight).all() or (weight < 0).any():
            raise ValueError("Nonfinite center or invalid vote weight")
        if mass.sum() > weight.sum() + 1e-7:
            raise ValueError("Bilinear vote mass exceeds source mass")

    def vicinity(self, cell, r):
        delta = offsets(r)
        yy = neighbor(
            np.asarray([cell]), np.asarray([d[0] for d in delta]), np.asarray([d[1] for d in delta]), self.cfg
        )
        return yy[yy >= 0] if cell >= 0 else yy[:0]

    def query(self, cell, r):
        window = self.vicinity(cell, r)
        lo = np.searchsorted(self.dest, window, "left")
        hi = np.searchsorted(self.dest, window, "right")
        ix = (
            np.concatenate([np.arange(a, b, dtype=int) for a, b in zip(lo, hi, strict=True)])
            if len(lo)
            else np.empty(0, int)
        )
        keys, rev = np.unique(self.anchor[ix], return_inverse=True)
        weight = np.bincount(rev, weights=self.mass[ix], minlength=len(keys))
        total = weight.sum()
        mass_grid = np.bincount(
            np.searchsorted(np.sort(window), self.dest[ix]), weights=self.mass[ix], minlength=len(window)
        )
        best = float(mass_grid.max()) if len(mass_grid) else 0.0
        positions = np.searchsorted(self.source.cells, window)
        valid_cells = positions < len(self.source.cells)
        present = positions[valid_cells]
        raw_near = present[self.source.cells[present] == window[valid_cells]]
        valid = total > EPS
        mean = dispersion = square_moment = None
        second_sq = float(np.square(weight).sum())
        if valid:
            coords = self.centers[keys]
            mean = np.average(coords, axis=0, weights=weight)
            sq = float(np.sum(weight * np.square(coords).sum(1)) / total)
            dispersion = float(max(0.0, sq - np.dot(mean, mean))) if len(keys) > 1 else 0.0
            square_moment = sq
        return dict(
            cav=self.source.cav,
            mass=float(total),
            valid=bool(valid),
            center=mean.tolist() if valid else None,
            B=(mean * total).tolist() if valid else [0.0, 0.0],
            C=square_moment * total if valid else 0.0,
            dispersion=dispersion,
            anchors=len(keys),
            weight_square_sum=second_sq,
            peak_mass=best,
            source_occ=len(raw_near),
            source_points=int(self.source.count[raw_near].sum()),
            source_fg=float(self.source.fg[raw_near].mean()) if len(raw_near) else None,
            source_q=float(self.source.quality[raw_near].mean()) if len(raw_near) else None,
        )


def banks(sources, cfg, key, mode, seed, dedup=False):
    used = np.bincount(np.concatenate([s.cells for s in sources]), minlength=cfg["width"] * cfg["height"])
    return [
        Bank(s, perturb(s, (*key, i == 0), mode, seed), cfg, used[s.cells] if dedup else np.ones(len(s.cells)))
        for i, s in enumerate(sources)
    ]


def features(per_source, floor):
    ego, *peers = per_source
    weights = np.array([c["mass"] for c in per_source])
    valid = (weights >= floor) & np.array([c["valid"] for c in per_source])
    active = int(valid.sum())
    anchors = sum(c["anchors"] for c in per_source)
    total = float(weights.sum())
    peer_mass = float(weights[1:].sum())
    square = sum(c["weight_square_sum"] for c in per_source)
    consensus = between = ego_peer = peer_within = None
    if valid[1:].any():
        peer_rows = [p for i, p in enumerate(peers, 1) if valid[i]]
        peer_within = float(np.mean([p["dispersion"] for p in peer_rows]))
        if valid[0]:
            center = np.mean([p["center"] for p in peer_rows], axis=0)
            ego_peer = float(np.linalg.norm(np.asarray(ego["center"]) - center))
    if active >= 2:
        # Equal-vehicle consensus protects against a dense car dominating the center.
        centers = np.array([s["center"] for s, v in zip(per_source, valid, strict=True) if v])
        consensus = centers.mean(0).tolist()
        between = float(np.square(centers - np.asarray(consensus)).sum(1).mean())
    fg = [p["source_fg"] for p in peers if p["source_fg"] is not None]
    qs = [p["source_q"] for p in peers if p["source_q"] is not None]
    return dict(
        ego_vote_mass=ego["mass"],
        peer_vote_mass=peer_mass,
        total_vote_mass=total,
        ego_source_confidence=ego["source_q"],
        peer_source_confidence=float(np.mean(qs)) if qs else None,
        valid_anchor_count=anchors,
        ego_anchors=ego["anchors"],
        peer_anchors=anchors - ego["anchors"],
        effective_anchor_count=float(total**2 / (square + EPS)),
        active_vehicle_count=active,
        effective_vehicle_support=float(total**2 / (np.square(weights).sum() + EPS)),
        max_single_vehicle_mass=float(weights.max()),
        ego_center_dispersion=ego["dispersion"] if valid[0] else None,
        peer_within_vehicle_dispersion=peer_within,
        between_vehicle_center_dispersion=between,
        ego_peer_center_distance=ego_peer,
        peer_added_support=bool(valid[1:].any() and not valid[0]),
        ego_foreground=ego["source_fg"],
        peer_foreground=float(np.mean(fg)) if fg else None,
        ego_source_points=ego["source_points"],
        peer_source_points=sum(p["source_points"] for p in peers),
        ego_valid=bool(valid[0]),
        peer_valid=bool(valid[1:].any()),
        cross_source_valid=active >= 2,
        consensus_minus_query=None,
        center_consensus=consensus,
        peak_mass=max(c["peak_mass"] for c in per_source),
        ego_peak_mass=ego["peak_mass"],
        ego_effective_anchors=ego["mass"] ** 2 / (ego["weight_square_sum"] + EPS),
        ego_center=ego["center"] if valid[0] else None,
    )


def at(bank_lookup, xy, cfg, experiment):
    cell = int(world_cell(xy, cfg))
    output = {}
    for mode, bs in bank_lookup.items():
        for r in experiment["h3_radii"] if mode == "real" else (1,):
            moments = [b.query(cell, r) for b in bs]
            if mode == "real" and r == 1:
                floors = experiment["h3_mass_minima"]
            else:
                floors = (experiment["h3_mass_main"],)
            levels = {}
            for minimum in floors:
                f = features(moments, minimum)
                for source in ("center_consensus", "ego_center"):
                    exact = f[source]
                    f[source + "_error"] = (
                        float(np.linalg.norm(np.asarray(exact) - xy)) if exact is not None else None
                    )
                f["consensus_minus_query"] = f["center_consensus_error"]
                levels[str(minimum)] = f
            output[f"{mode}/{r}"] = dict(features=levels, sources=moments)
    return output


def local_peaks(source_banks, query_xy, cfg, floor):
    """Actual local maxima in the truth-center 3×3, with surrounding cells as witnesses."""
    cell = int(world_cell(query_xy, cfg))
    if cell < 0:
        return []
    window = source_banks[0].vicinity(cell, 2)
    mass = {}
    for v in window:
        total = 0.0
        for bank in source_banks:
            a, b = np.searchsorted(bank.dest, [v, v + 1])
            total += bank.mass[a:b].sum()
        mass[int(v)] = float(total)
    peaks = []
    for v in source_banks[0].vicinity(cell, 1):
        weight = mass[int(v)]
        nearby = [int(n) for n in source_banks[0].vicinity(int(v), 1) if n != v]
        if weight >= floor and all((weight, -int(v)) > (mass[n], -n) for n in nearby):
            peaks.append(
                dict(
                    cell=int(v),
                    center=cell_centers(v, cfg).tolist(),
                    mass=weight,
                    distance_m=float(np.linalg.norm(cell_centers(v, cfg) - query_xy)),
                )
            )
    return peaks
