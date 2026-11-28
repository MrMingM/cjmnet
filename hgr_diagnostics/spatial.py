"""Physical common-grid occupancy and within-box diagnostic state."""
import numpy as np

from hgr_diagnostics.common import CFG

GRID_KEYS = ("car", "coords", "cell", "raw_cells", "grid", "steps", "bounds", "origins",
             "count", "quality", "observation_state", "pillar_source")


def grid_view(row):
    agents = len(row["car"])
    nx, ny, _ = row["grid"]
    size = int(nx*ny)
    raw = np.zeros((agents, size), dtype=np.int32)
    natural = np.zeros_like(raw)
    a, c, n, added = row["raw_cells"].T
    raw[a, c] = n
    natural[a, c] = n - added
    index = np.full((agents, size), -1, dtype=np.int32)
    a = row["coords"][:, 0]
    valid = row["observation_state"] != 3
    index[a[valid], row["cell"][valid]] = np.flatnonzero(valid)
    return raw, natural, index


def collaboration(raw, natural, count, quality, origins_verified, prior_threshold):
    """Observed quality is corroborated by source labels where available."""
    observed = raw > 0
    if origins_verified:
        purity = natural / np.maximum(raw, 1)
        reliable = observed & (count > 0) & (natural > 0) & (purity >= CFG["min_source_purity"])
        uncertain = observed & (count == 0) & (natural > 0)
    else:
        reliable = observed & (count > 0) & (quality >= prior_threshold)
        uncertain = observed & ~reliable
    return reliable, uncertain


def region_categories(clean_raw, raw, natural, count, prior, labels_verified, threshold):
    available, uncertain = collaboration(raw[1:], natural[1:], count[1:], prior[1:], labels_verified, threshold)
    support = available.any(0)
    unknown = uncertain.any(0)
    observed = raw.any(0) | clean_raw.any(0)
    clean_ego, weather_ego = clean_raw[0], raw[0]
    weather_usable = natural[0] if labels_verified else weather_ego
    damaged = (clean_ego > 0) & (weather_usable < CFG["retained_fraction"]*clean_ego)
    clean_neighbor = (clean_raw[1:] > 0).any(0)
    # A/B/C are mutually exclusive. D has a loss and no supported partner.
    # U includes unverified support, other observed patterns, and clean-ego absence.
    names = {
        "A": (clean_ego > 0) & ~damaged & support,
        "B": damaged & (weather_ego > 0) & support,
        "C": damaged & (weather_ego == 0) & support,
        "D": damaged & ~support & ~unknown & clean_neighbor,
        "E": ~observed,
        "unknown_neighbor": damaged & ~support & unknown,
        "no_usable_peer_reference": damaged & ~support & ~unknown & ~clean_neighbor,
        "clean_ego_unobserved": clean_ego == 0,
        "degraded": damaged,
        "observed_union": observed,
        "potential": damaged & support,
        "weather_all_empty": ~raw.any(0),
        "weather_ego_empty_clean_seen": (clean_ego > 0) & (weather_ego == 0),
        "weather_ego_only_added": (weather_ego > 0) & (natural[0] == 0) if labels_verified else np.zeros_like(observed),
    }
    names["other"] = ~np.logical_or.reduce([names[k] for k in (
        "A", "B", "C", "D", "E", "unknown_neighbor", "no_usable_peer_reference")])
    return names


def grid_quality(row, index, source_verified=False):
    shown = index >= 0
    count = np.zeros(index.shape, dtype=np.int32)
    prior = np.zeros(index.shape, dtype=np.float32)
    count[shown] = (row["pillar_source"][:, 0] if source_verified else row["count"])[index[shown]]
    prior[shown] = row["quality"][index[shown], 2]
    return count, prior


def bin_name(number, edges):
    cursor = int(np.searchsorted(edges, number, side="right"))
    lower = edges[cursor-1] if cursor else 0
    return f"{lower}–{edges[cursor]}" if cursor < len(edges) else f"{lower}+"
