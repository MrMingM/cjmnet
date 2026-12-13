"""Prespecified exploratory source ranking and reweighting of recorded marginals."""
from collections import defaultdict
from itertools import combinations
import math

import numpy as np
from scipy.stats import rankdata

from .geometry_quality import quality

CANDIDATES = ("shared", "entropy_0.5", "entropy_1.0", "variance_0.5", "variance_1.0",
              "physical_top", "oracle_best")
ATTRIBUTES = ("offset_x", "offset_y", "log_length", "log_width", "axis")


def normalized(weights):
    return weights / weights.sum()


def log_pool(p, weights):
    active = weights > 0
    if active.sum() == 1:
        return p[active][0]
    logp = weights[active] @ np.log(p[active] + 1e-8)
    posterior = np.exp(logp - logp.max())
    return normalized(posterior)


def uncertainty(p, grid, circular):
    if circular:
        resultant = np.clip(np.abs(p @ np.exp(2j * grid)), 1e-12, 1)
        return np.sqrt(-2 * np.log(resultant)) / 2, 1 - resultant
    var = (p * (grid - (p @ grid)[:, None]) ** 2).sum(-1)
    max_var = (grid[-1] - grid[0]) ** 2 / 4
    return np.sqrt(var), np.clip(var / max_var, 0, 1)


def scores(p, gamma, errors, entropies, variances):
    candidates = {"shared": normalized(gamma)}
    for name, u in (("entropy", entropies), ("variance", variances)):
        for strength in (.5, 1.):
            candidates[f"{name}_{strength}"] = normalized(gamma * (1 + strength * (1 - np.clip(u, 0, 1))))
    for name, i in (("physical_top", gamma.argmax()), ("oracle_best", errors.argmin())):
        weights = np.zeros(len(p))
        weights[i] = 1
        candidates[name] = weights
    return candidates


def corr(x, y, rank=False):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    if rank:
        x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def identity_axis(counts):
    lidar, radar = counts.sum(axis=0)
    if lidar and not radar:
        return "homogeneous_lidar"
    if radar and not lidar:
        return "homogeneous_radar"
    if radar and lidar and any(i != j for i in np.flatnonzero(counts[:, 0])
                                   for j in np.flatnonzero(counts[:, 1])):
        return "heterogeneous"
    return "mixed_within_vehicle" if radar and lidar else "no_target_points"


def compare_rank(errors, values):
    pairs = [(errors[i] - errors[j], values[i] - values[j])
             for i, j in combinations(range(len(errors)), 2)]
    comparable = [(e, u) for e, u in pairs if abs(e) > 1e-10 and abs(u) > 1e-10]
    return sum(e * u > 0 for e, u in comparable), len(comparable), len(pairs) - len(comparable)


class Audit:
    def __init__(self, grids):
        self.grids = grids
        self.correlation = defaultdict(list)
        self.merge = defaultdict(lambda: defaultdict(lambda: [0., 0]))
        self.diversity = defaultdict(lambda: defaultdict(lambda: [0., 0]))
        self.weights = defaultdict(lambda: defaultdict(lambda: [0., 0]))

    @staticmethod
    def add(table, key, **values):
        for name, value in values.items():
            if value is not None:
                datum = table[key][name]
                datum[0] += value
                datum[1] += 1

    def consume(self, job, weather, scene, row):
        local = np.asarray(row["local"])
        truth_seen = local.sum(1) > 0
        gamma = np.asarray(row.get("gamma", row["alpha"]))
        if gamma.shape != truth_seen.shape:
            raise ValueError("Expected all participating vehicles in Full/GeometryDiagnostics")
        source_ids = row.get("source_ids", [str(i) for i in range(len(gamma))])
        if len(source_ids) != len(gamma) or not np.isfinite(gamma).all() or (gamma < 0).any():
            raise ValueError("Invalid source roster or support weights")
        actual = gamma > 0
        strict = actual & truth_seen
        subsets = {"all_actual": actual}
        if strict.sum() >= 2:
            subsets["strict_true_multi"] = strict
        source_best = {key: [] for key in subsets}
        for d, (grid, attr, truth) in enumerate(zip(self.grids, ATTRIBUTES, row["truth"], strict=True)):
            circular = d == 4
            p = np.asarray(row["raw"][d], dtype=float)
            if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(-1), 1, atol=2e-5):
                raise ValueError("Invalid uncompressed probabilities in target record")
            metrics = [quality(v, truth, grid, circular) for v in p]
            std, var = uncertainty(p, grid, circular)
            for c, metric in enumerate(metrics):
                lidar, radar = local[c]
                point_count = int(lidar + radar)
                factors = {
                    "overall": "observed" if point_count else "unobserved",
                    "modality": "both" if lidar and radar else "lidar" if lidar else "radar" if radar else "none",
                    "points": str(np.searchsorted([1, 5, 21], point_count, side="right")),
                    "distance_m": str(np.searchsorted([20, 40, 60], row["distance"], side="right")),
                    "vehicle": "ego" if c == 0 else "peer",
                }
                for name, value in factors.items():
                    key = (job, weather, attr, bool(point_count), name, value)
                    self.correlation[key].append((metric["entropy"], std[c], metric["error"]))
            for subset, eligible in subsets.items():
                indices = np.flatnonzero(eligible)
                if not len(indices):
                    continue
                # 'inputs' equals raw for G3/H2/H3 Full. It also allows the archived H1 compressed
                # records to be inspected without treating reweighting as decompression.
                inputs = np.asarray(row["inputs"][d])[indices]
                input_quality = [quality(v, truth, grid, circular) for v in inputs]
                errors = np.array([v["error"] for v in input_quality])
                entropies = np.array([v["entropy"] for v in input_quality])
                _, variances = uncertainty(inputs, grid, circular)
                source_best[subset].append(set(indices[np.isclose(errors, errors.min(), rtol=0, atol=1e-10)]))
                w = gamma[indices]
                base_weights = normalized(w)
                pools = dict(scores(inputs, w, errors, entropies, variances))
                base = quality(log_pool(inputs, base_weights), truth, grid, circular)
                if subset == "all_actual" and not np.allclose(
                        log_pool(inputs, base_weights), row["coop"][d], atol=2e-5, rtol=1e-5):
                    raise ValueError("Offline shared weights do not replay the logged aggregate")
                category = identity_axis(local[indices])
                local_true = truth_seen[indices]
                # For the all-actual diagnostic also show whether nearby clutter biases ranking.
                for factor, value in (("all", "all"), ("scene", scene), ("modality", category),
                                      ("scene_modality", f"{scene}/{category}")):
                    key = (job, weather, subset, factor, value, attr)
                    for label, u in (("entropy", entropies), ("variance", variances)):
                        wins, n, ties = compare_rank(errors, u)
                        self.add(self.diversity, key + (label,), wins=wins, comparable_pairs=n,
                                 tied_pairs=ties, physical_regret=errors[w.argmax()] - errors.min(),
                                 source_count=len(indices), true_source_count=int(local_true.sum()))
                    for label, weights in pools.items():
                        outcome = quality(log_pool(inputs, weights), truth, grid, circular)
                        delta = outcome["error"] - base["error"]
                        changes = {f"{k}_delta": None if outcome[k] is None else outcome[k] - base[k]
                                   for k in ("entropy", "truth_probability", "covered_50", "covered_80", "covered_90")}
                        self.add(self.merge, key + (label,), mae=outcome["error"], error_delta=delta,
                                 excess_vs_oracle=outcome["error"] - errors.min(), improved=delta < -1e-9,
                                 worsened=delta > 1e-9, ties=abs(delta) <= 1e-9,
                                 overconfident=outcome["overconfident"],
                                 newly_overconfident=outcome["overconfident"] and not base["overconfident"],
                                 overconfident_delta=int(outcome["overconfident"]) - int(base["overconfident"]),
                                 **changes)
                        if factor in ("all", "modality"):
                            for i, car in enumerate(indices):
                                self.add(self.weights, key + (label, "ego" if car == 0 else "peer", int(car), str(source_ids[car])),
                                         weight=weights[i], baseline_weight=base_weights[i],
                                         weight_change=weights[i] - base_weights[i],
                                         true_observation=bool(local_true[i]))
        for subset, choices in source_best.items():
            if len(choices) == 5 and subsets[subset].sum() >= 2:
                for factor, value in (("all", "all"), ("scene", scene),
                                      ("modality", identity_axis(local[subsets[subset]]))):
                    key = (job, weather, subset, factor, value, "all_attributes", "oracle_source_diversity")
                    self.add(self.diversity, key, no_common_best=not set.intersection(*choices),
                             differing_attribute_pairs=sum(not (a & b) for a,b in combinations(choices, 2)))

    @staticmethod
    def rows(table, names):
        for keys, raw in sorted(table.items()):
            row = dict(zip(names, keys, strict=True))
            for metric, (total, count) in raw.items():
                row[metric] = total / count
                row[f"{metric}_n"] = count
                if metric in ("wins", "comparable_pairs", "tied_pairs"):
                    row[f"{metric}_total"] = int(total)
            if "wins_total" in row:
                n = row["comparable_pairs_total"]
                row["less_uncertain_more_accurate"] = row["wins_total"] / n if n else None
            yield row

    def tables(self):
        correlations, quantiles, risk = [], [], []
        for key, samples in sorted(self.correlation.items()):
            job, weather, attr, observed, factor, value = key
            base = dict(job=job, weather=weather, attribute=attr, observed=observed, stratum=factor, value=value)
            entropy, std, error = np.asarray(samples).T
            for label, u in (("entropy", entropy), ("std", std)):
                keys = base | dict(uncertainty=label)
                correlations.append(dict(keys, n=len(u), pearson=corr(u, error), spearman=corr(u, error, rank=True)))
                boundaries = np.unique(np.quantile(u, [0, .2, .4, .6, .8, 1]))
                # Keep tied uncertainties together at quantile and coverage boundaries.
                membership = np.searchsorted(boundaries[1:-1], u, side="right")
                for group in np.unique(membership):
                    use = membership == group
                    quantiles.append(dict(keys, bin=int(group), count=int(use.sum()), mae=float(error[use].mean()),
                                          low=float(u[use].min()), high=float(u[use].max())))
                ordered = np.sort(u)
                for requested in np.linspace(.1, 1., 10):
                    use = u <= ordered[max(0, math.ceil(requested * len(u)) - 1)]
                    risk.append(dict(keys, requested=float(requested), coverage=float(use.mean()),
                                     count=int(use.sum()), mae=float(error[use].mean())))
        common = ("job", "weather", "subset", "stratum", "value", "attribute")
        return {
            "ATTRIBUTE_UNCERTAINTY_CORRELATION.csv": correlations,
            "ATTRIBUTE_UNCERTAINTY_QUANTILES.csv": quantiles,
            "ATTRIBUTE_RISK_COVERAGE.csv": risk,
            "ATTRIBUTE_WEIGHTING_OFFLINE.csv": list(self.rows(self.merge, common + ("candidate",))),
            "ATTRIBUTE_SOURCE_DIVERSITY.csv": list(self.rows(self.diversity, common + ("metric",))),
            "ATTRIBUTE_SOURCE_WEIGHT_CHANGE.csv": list(self.rows(self.weights, common + ("candidate", "role", "vehicle", "source_id"))),
        }
