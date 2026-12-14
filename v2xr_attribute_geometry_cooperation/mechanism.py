"""Aggregate raw attribute and focus records with explicit counts and cohorts."""
from collections import Counter, defaultdict

import numpy as np

from .geometry_quality import quality

NAMES = ("offset_x", "offset_y", "log_length", "log_width", "axis")


def mean_table(collection):
    return [dict(key, **{k: float(v / counts[k]) for k,v in sums.items()},
                 **{f"{k}_n": n for k,n in counts.items()})
            for key,(sums,counts) in collection.items()]


def pooled(probs, weights):
    if len(probs) == 1:
        return probs[0]
    logits = weights @ np.log(probs + 1e-8)
    p = np.exp(logits - logits.max())
    return p / p.sum()


def modalities(points):
    lidar, radar = points.sum(0)
    if not lidar and radar:
        return "homogeneous_radar"
    if lidar and not radar:
        return "homogeneous_lidar"
    if any(i != j for i in np.flatnonzero(points[:,0]) for j in np.flatnonzero(points[:,1])):
        return "heterogeneous"
    return "mixed_within_vehicle" if lidar and radar else "no_target_points"


class Mechanism:
    def __init__(self, protocol):
        self.protocol = protocol
        self.tables = defaultdict(lambda: defaultdict(lambda: (Counter(), Counter())))
        self.gates = defaultdict(Counter)
        self.energy = []
        self.seen = Counter()
        self.gate_seen = Counter()
        self.energy_seen = Counter()

    def add(self, table, key, **metrics):
        sums, counts = self.tables[table][tuple(key.items())]
        for name, val in metrics.items():
            if val is not None:
                sums[name] += val
                counts[name] += 1

    def attributes(self, key, row, grids, scene):
        gamma = np.asarray(row["gamma_base"], float)
        base = np.asarray(row["alpha_base"], float)
        alpha = np.asarray(row["alpha_attribute"], float)
        delta = np.asarray(row["delta_attribute"], float)
        points = np.asarray(row["local"])
        cars = len(gamma)
        if (base.shape != (cars,) or alpha.shape != (5,cars) or delta.shape != alpha.shape
                or points.shape != (cars,2) or len(row["source_ids"]) != cars
                or not all(np.isfinite(t).all() for t in (gamma,base,alpha,delta)) or (gamma < 0).any()
                or (alpha < 0).any() or (np.abs(delta) > 1+1e-6).any()):
            raise ValueError("Malformed attribute weight audit")
        active = gamma > 0
        if (np.any(alpha[:,~active]) or np.any(delta[:,~active])
                or not np.allclose(alpha.sum(1), int(active.any()), atol=2e-6)):
            raise ValueError("Attribute weights changed physical sources or failed to normalize")
        if not active.any():
            return
        normalized = gamma / gamma.sum()
        expected = gamma[None] * np.exp(delta)
        expected /= expected.sum(1, keepdims=True)
        if not np.allclose(base, normalized, atol=2e-6) or not np.allclose(alpha, expected, atol=2e-6):
            raise ValueError("Weight correction does not reproduce the sealed aggregation")
        self.seen[key["job"], key["arm"], key["weather"]] += 1
        true = active & (points.sum(1) > 0)
        subsets = {"all_actual": active}
        if true.sum() >= 2:
            subsets["strict_true_multi"] = true
        for d, (name, grid, truth) in enumerate(zip(NAMES, grids, row["truth"], strict=True)):
            probabilities = np.asarray(row["raw"][d], float)
            posterior = np.asarray(row["coop"][d], float)
            circular = d == 4
            if (probabilities.shape != (cars,len(grid)) or posterior.shape != (len(grid),)
                    or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or not np.allclose(probabilities.sum(-1), 1, atol=2e-5)
                    or not np.allclose(pooled(probabilities[active], alpha[d,active]), posterior, atol=2e-5)):
                raise ValueError("Sealed marginals fail probability replay")
            for subset, use in subsets.items():
                p = probabilities[use]
                b = base[use] / base[use].sum()
                a = alpha[d,use] / alpha[d,use].sum()
                evidence = key | dict(subset=subset, attribute=name)
                actual = quality(pooled(p,a), truth, grid, circular)
                shared = quality(pooled(p,b), truth, grid, circular)
                singles = [quality(v, truth, grid, circular) for v in p]
                errors = np.array([v["error"] for v in singles])
                values = dict(mae=actual["error"], shared_mae=shared["error"],
                              mae_delta=actual["error"]-shared["error"], overconfident=actual["overconfident"],
                              entropy=actual["entropy"], truth_probability=actual["truth_probability"],
                              oracle_mae=float(errors.min()))
                changed = np.abs(a-b).sum()
                if use.sum() >= 2:
                    w = alpha[:,use] / alpha[:,use].sum(1,keepdims=True)
                    others = np.abs(w - a).sum(1)
                    diversity = float(others.sum()/4)
                else:
                    diversity = 0.
                for stratum, group in (("all","all"), ("modality",modalities(points[use])),
                                       ("sources", str(int(use.sum()))), ("scene", scene)):
                    k = evidence | dict(stratum=stratum, value=group)
                    self.add("ATTRIBUTE_POOLING_ACCURACY", k, **values)
                    self.add("ATTRIBUTE_WEIGHT_DIVERSITY", k, shared_l1=changed, cross_attribute_l1=diversity,
                             distinct=float(diversity > self.protocol["distinct_weight_l1"]),
                             max_weight=float(a.max()),
                             dominated=float(a.max() > self.protocol["dominance_weight"]))
                    if use.sum() >= 2:
                        ii,jj = np.triu_indices(len(a), 1)
                        dw = a[ii]-a[jj]
                        de = errors[ii]-errors[jj]
                        eligible = (np.abs(dw) > 1e-10) & (np.abs(de) > 1e-10)
                        self.add("ATTRIBUTE_SOURCE_RANKING", k, learned_regret=errors[a.argmax()]-errors.min(),
                                 physical_regret=errors[b.argmax()]-errors.min(), random_regret=errors.mean()-errors.min(),
                                 learned_is_best=float(np.isclose(errors[a.argmax()], errors.min(), rtol=0,atol=1e-10)),
                                 physical_is_best=float(np.isclose(errors[b.argmax()], errors.min(), rtol=0,atol=1e-10)),
                                 ordered_pairs=int(eligible.sum()),
                                 correct_pairs=int(((dw*de < 0) & eligible).sum()))
                        for c, v in zip(np.flatnonzero(use), delta[d,use], strict=True):
                            self.add("ATTRIBUTE_WEIGHT_SATURATION", k, delta=float(v), absolute_delta=float(abs(v)),
                                     below_0_10=float(abs(v) < .1), from_0_10_to_0_50=float(.1 <= abs(v) < .5),
                                     from_0_50_to_0_90=float(.5 <= abs(v) < .9), at_least_0_90=float(abs(v) >= .9),
                                     saturated=float(abs(v) >= self.protocol["saturation_absolute_delta"]))
                for c, b0, a0, stats in zip(np.flatnonzero(use), b, a, singles, strict=True):
                    self.add("ATTRIBUTE_WEIGHT_RESPONSE", evidence | dict(
                        vehicle="ego" if c == 0 else "peer", modality=modalities(points[c:c+1]),
                        source_id=row["source_ids"][c]),
                        gamma=float(gamma[c]), alpha_base=float(b0), alpha_attribute=float(a0),
                        delta=float(delta[d,c]), single_mae=stats["error"], single_entropy=stats["entropy"],
                        single_truth_probability=stats["truth_probability"],
                        single_overconfident=stats["overconfident"], locally_observed=float(true[c]))
        # Use one uniform draw per attribute from the actual eligible car roster. Ties count as optimal.
        for subset, use in subsets.items():
            if use.sum() < 2:
                continue
            best = []
            for d, grid in enumerate(grids):
                e = [quality(p,row["truth"][d],grid,d==4)["error"] for p in np.asarray(row["raw"][d])[use]]
                best.append(np.isclose(e,min(e),rtol=0,atol=1e-10))
            draw = float(np.prod(np.stack(best).mean(1)))
            self.add("ATTRIBUTE_SOURCE_DIVERSITY", key | dict(subset=subset,sources=int(use.sum())),
                     no_common_best=float(not np.stack(best).all(0).any()),
                     random_all_attributes_best=draw,
                     random_no_common_best_unique=1 - int(use.sum())**-4)

    def gate(self, key, index, rows, full=None):
        if len(rows) != 1:
            raise ValueError("Expected one validated gate record per frame")
        regions = rows[0]["regions"]
        fields = {"supported","zero_source","positive","background","ignored","inside","outside",
                  "one_source","multiple_sources","peer_only"}
        if not fields <= regions.keys() or regions["zero_source"]["applied_energy"] != 0:
            raise ValueError("Missing gate regions or nonzero unsupported residual")
        positive_count = sum(v["count"] for n,v in regions.items() if n.startswith("positive/offset_m/"))
        if positive_count != regions["positive"]["count"]:
            raise ValueError("Gate audit does not cover all associated positive cells")
        self.gate_seen[key["job"], key["arm"], key["weather"]] += 1
        for region, stats in regions.items():
            if not all(np.isfinite(x) for x in stats.values()):
                raise ValueError("Nonfinite gate audit")
            self.gates[tuple((key | {"region":region}).items())].update(stats)
        if key["arm"] == "UniformEnergyMatched":
            if full is None or len(full) != 1:
                raise ValueError("Equal-energy intervention lacks a Full reference")
            u, f = regions["supported"], full[0]["regions"]["supported"]
            if not np.isclose(u["applied_energy"], f["applied_energy"], rtol=6e-5, atol=1e-7):
                raise ValueError("Equal-energy response differs from Full on the same frame")
            self.energy_seen[key["job"],key["weather"]] += 1
            self.energy.append(dict(key, index=index, scale=rows[0]["uniform_scale"],
                                    raw_energy=u["raw_energy"], uniform_energy=u["applied_energy"],
                                    focused_energy=f["applied_energy"],
                                    absolute_error=abs(u["applied_energy"]-f["applied_energy"])))

    def results(self):
        output = {name+".csv": mean_table(data) for name,data in self.tables.items()}
        for name in ("ATTRIBUTE_POOLING_ACCURACY", "ATTRIBUTE_SOURCE_RANKING",
                     "ATTRIBUTE_WEIGHT_DIVERSITY", "ATTRIBUTE_WEIGHT_RESPONSE",
                     "ATTRIBUTE_WEIGHT_SATURATION", "ATTRIBUTE_SOURCE_DIVERSITY"):
            output.setdefault(name+".csv", [])
        for row in output["ATTRIBUTE_SOURCE_RANKING.csv"]:
            if row["ordered_pairs"]:
                row["correct_pair_fraction"] = row["correct_pairs"] / row["ordered_pairs"]
        gates = []
        for key, totals in self.gates.items():
            count = totals["count"]
            gates.append(dict(key, **totals, **{f"{k}_per_cell": v/count if count else None
                                               for k,v in totals.items() if k != "count"}))
        output["GEOMETRY_GATE_RESPONSE.csv"] = gates
        output["GEOMETRY_GATE_POSITIVE_BACKGROUND.csv"] = [r for r in gates if
            r["region"].startswith("positive") or r["region"] in ("background","ignored","inside","outside")]
        output["ENERGY_MATCHED_INTERVENTION_REPORT.csv"] = self.energy
        return output
