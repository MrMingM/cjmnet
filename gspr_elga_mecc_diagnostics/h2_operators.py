"""Sparse H2 donor lookup and the original frozen M1 projection and write budget."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from gspr_context_propagation_a7.common import array_sha
from gspr_observation_guided_center_reconstruction.operators import bounded
from .spatial import neighbor, offsets

NATURAL = ("H2-0", "H2-1", "A-2a", "A-2b", "B-2a", "B-2b", "B-3", "B-4", "B-5")
MATCH_DECL = (("near", "B-4", "B-3"), ("identity", "B-4", "B-2b"), ("wrong", "B-4", "B-5"))
ARMS = NATURAL + tuple(f"match-{name}-{i}" for name, _, _ in MATCH_DECL for i in ("left", "right"))


@dataclass
class Choice:
    donors: torch.Tensor
    q: torch.Tensor
    radial: torch.Tensor
    candidates: torch.Tensor

    def masked(self, mask):
        return Choice(
            self.donors.masked_fill(~mask, -1),
            self.q.masked_fill(~mask, 0),
            self.radial.masked_fill(~mask, -1),
            self.candidates,
        )

    def counts(self):
        active = self.donors >= 0
        q_per_query = active.sum(1)
        return dict(
            queries=len(active),
            selected=int(active.sum()),
            queries_with_donors=int(q_per_query.count_nonzero()),
            max_messages=int(q_per_query.max()) if len(active) else 0,
            candidates=int(self.candidates.sum()),
            average_q=float(self.q.sum() / active.sum()) if active.any() else None,
            choice_sha=array_sha(self.donors.cpu().numpy(), self.q.cpu().numpy()),
            selected_distances={str(i): int((active & (self.radial == i)).sum()) for i in (0, 1, 2)},
        )


def choose(
    src,
    q,
    available,
    cells,
    cfg,
    radius,
    threshold,
    chunk,
    *,
    owners=None,
    target=None,
    kind="any",
    wrong_ref=None,
    quality_bin=0.1,
):
    """One donor per actual source, ranking by similarity, quality, then fixed distance/coordinate."""
    n = len(cells)
    peers = len(src) - 1
    dev = src.device
    all_donors = torch.full((n, peers), -1, device=dev, dtype=torch.long)
    all_quality = q.new_zeros((n, peers))
    all_d2 = torch.full_like(all_donors, -1)
    all_candidates = torch.zeros_like(all_donors)
    if kind not in ("any", "same", "wrong"):
        raise ValueError(f"Unknown H2 identity selector {kind}")
    if kind != "any" and (owners is None or target is None):
        raise ValueError("Identity controls require target identities")
    if kind == "wrong" and wrong_ref is None:
        raise ValueError("Wrong association requires a real matched same-target candidate")
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        batch = cells[sl]
        ego = src[0, batch]
        for c in range(peers):
            d, quality, radial = all_donors[sl, c], all_quality[sl, c], all_d2[sl, c]
            scores = torch.full_like(quality, -torch.inf)
            n_allowed = all_candidates[sl, c]
            for dx, dy in offsets(radius):
                shifted = neighbor(batch, dx, dy, cfg)
                safe = shifted.clamp(min=0)
                new_q = q[c + 1, safe]
                eligible = (shifted >= 0) & available[c + 1, safe] & (new_q >= threshold)
                d2 = dx * dx + dy * dy
                if kind != "any":
                    oid = owners[c + 1, safe]
                    eligible &= (oid == target[sl]) if kind == "same" else (oid >= 0) & (oid != target[sl])
                if kind == "wrong":
                    eligible &= (wrong_ref.donors[sl, c] >= 0) & (wrong_ref.radial[sl, c] == d2)
                    eligible &= (new_q / quality_bin).floor() == (wrong_ref.q[sl, c] / quality_bin).floor()
                score = (src[c + 1, safe] * ego).sum(1) / math.sqrt(src.shape[-1])
                take = eligible & ((score > scores) | ((score == scores) & (new_q > quality)))
                d.copy_(torch.where(take, shifted, d))
                scores.copy_(torch.where(take, score, scores))
                quality.copy_(torch.where(take, new_q, quality))
                radial.copy_(torch.where(take, d2, radial))
                n_allowed.add_(eligible)
    return Choice(all_donors, all_quality, all_d2, all_candidates)


def delta(module, source, quality, cells, choice):
    """The softmax includes the self logit. Quality multiplies neighbor weights after softmax."""
    ego = source[0, cells]
    if len(cells) == 0 or source.shape[0] == 1:
        return torch.zeros_like(ego)
    peers = torch.arange(1, len(source), device=source.device)
    donor = source[peers[None, :], choice.donors.clamp(min=0)]
    active = choice.donors >= 0
    own = ego.square().sum(1, keepdim=True) / math.sqrt(ego.shape[-1])
    scores = (donor * ego[:, None]).sum(-1) / math.sqrt(ego.shape[-1])
    weights = torch.cat((own, scores.masked_fill(~active, -torch.inf)), 1).softmax(1)[:, 1:] * choice.q
    message = (weights[..., None] * (donor - ego[:, None])).sum(1)
    projected = torch.nn.functional.linear(message, module.project.weight[:, :, 0, 0], module.project.bias)
    vec = projected.T[None, :, :, None]
    out = bounded(vec, message.norm(dim=1)[None, None, :, None])[0, :, :, 0].T
    out = module.gain.sigmoid() * (1 - 0.5 * quality[0, cells, None]) * out
    if not torch.isfinite(out).all() or out[~active.any(1)].any():
        raise ValueError("Invalid or unsupported H2 residual")
    return out


@torch.inference_mode()
def budget(module, src, q, cells, left, right, bins, *, exact_distance=False):
    valid = (left.donors >= 0) & (right.donors >= 0)
    qual = (left.q / bins).floor() == (right.q / bins).floor()
    shared = valid & qual
    if exact_distance:
        shared &= left.radial == right.radial
    before = shared.any(1)
    a = delta(module, src, q, cells, left.masked(shared))
    b = delta(module, src, q, cells, right.masked(shared))
    an, bn = a.norm(dim=1), b.norm(dim=1)
    keep = before & (an > 1e-8) & (bn > 1e-8)
    amp = torch.where(keep, torch.minimum(an, bn), 0)
    a = a * (amp / an.clamp_min(1e-8))[:, None]
    b = b * (amp / bn.clamp_min(1e-8))[:, None]
    torch.testing.assert_close(a.norm(dim=1), b.norm(dim=1), atol=2e-7, rtol=3e-6)
    audit = dict(
        total=len(cells),
        both_eligible=int((left.donors.ge(0).any(1) & right.donors.ge(0).any(1)).sum()),
        no_shared_source=int((~valid.any(1)).sum()),
        discard_quality=int((valid.any(1) & ~(valid & qual).any(1)).sum()),
        discard_distance=int(((valid & qual).any(1) & ~before).sum()),
        empty_residual=int((before & ~keep).sum()),
        matched=int(keep.sum()),
        messages=int(shared[keep].sum()),
        common_norm=float(amp.sum()),
        max_norm_error=float((a.norm(dim=1) - b.norm(dim=1)).abs().max()) if len(a) else 0.0,
        matched_sha=array_sha(cells[keep].cpu().numpy(), shared[keep].cpu().numpy(), amp[keep].cpu().numpy()),
    )
    return a, b, keep, audit


def replace(original, source, cells, residual, active):
    table = original.flatten(1).T.clone()
    table[cells[active]] = source[cells[active]] + residual[active]
    return table.T.reshape_as(original)


@torch.inference_mode()
def conduct(module, captured, physical, queries, cfg, experiment, smoke=False):
    src = captured["source"].flatten(2).transpose(1, 2)
    q = captured["grid"][:, 1].flatten(1)
    occ = torch.as_tensor(np.stack([x["count"] > 0 for x in physical]), device=src.device)
    owners = torch.as_tensor(np.stack([x["owner"] for x in physical]), device=src.device)
    orig = captured["out"]
    base = src[0].T.reshape_as(orig)
    local_delta, m1_weights = module(captured["source"], captured["grid"][:, 1:2], set())
    torch.testing.assert_close(base + local_delta[0], orig, atol=0, rtol=0)
    union = occ[1:].any(0).nonzero().flatten()
    whole = torch.unique(torch.cat([neighbor(union, dx, dy, cfg) for dx, dy in offsets(1)]))
    whole = whole[whole >= 0]
    oracle = torch.tensor([x["cell"] for x in queries if x["usable"]], device=src.device, dtype=torch.long)
    target = torch.tensor([x["target"] for x in queries if x["usable"]], device=src.device, dtype=torch.long)
    if len(oracle) != len(torch.unique(oracle)):
        raise ValueError("Oracle query identities are not unique by cell")
    picks = {}

    def pick(name, cells, r, **kw):
        picks[name] = choose(
            src, q, occ, cells, cfg, r, experiment["main_quality"], experiment["h2_chunk"], **kw
        )

    for scope, cells in (("A", whole), ("B", oracle)):
        pick(scope + "-2a", cells, 0)
        pick(scope + "-2b", cells, 1)
    pick("B-3", oracle, 0, owners=owners, target=target, kind="same")
    pick("B-4", oracle, 1, owners=owners, target=target, kind="same")
    pick(
        "B-5",
        oracle,
        1,
        owners=owners,
        target=target,
        kind="wrong",
        wrong_ref=picks["B-4"],
        quality_bin=experiment["quality_bin"],
    )
    variants = {"H2-0": base, "H2-1": orig}
    audit = {"H2-0": dict(native=True), "H2-1": dict(native=True, weight_sum=float(m1_weights.sum()))}
    for arm, choice in picks.items():
        cells = whole if arm.startswith("A") else oracle
        row = delta(module, src, q, cells, choice)
        active = choice.donors.ge(0).any(1)
        ego = replace(orig, src[0], cells, row, active)
        info = choice.counts()
        info.update(
            proposed_norm=float(row.norm(dim=1).sum()),
            applied_queries=int(active.sum()),
            query_sha=array_sha(cells.cpu().numpy()),
            oracle=arm.startswith("B"),
        )
        if arm.startswith("B"):
            used = choice.donors.cpu().numpy()
            legs = [
                [[car["cav"], int(y)] for car, y in zip(physical[1:], line, strict=True) if y >= 0]
                for line in used
            ]
            info["donors"] = [
                dict(cell=int(x), target=int(t), sources=leg)
                for x, t, leg in zip(oracle.tolist(), target.tolist(), legs, strict=True)
                if leg
            ]
            relation = owners[torch.arange(1, len(src), device=src.device)[None, :], choice.donors.clamp(min=0)]
            covered = choice.donors >= 0
            steps = torch.arange(1, len(src), device=src.device)[None, :]
            background = torch.as_tensor(np.stack([p["background"] for p in physical]), device=src.device)
            added = torch.as_tensor(np.stack([p["added"] for p in physical]), device=src.device)
            cand_bg = background[steps, choice.donors.clamp(min=0)] > 0
            cand_noise = added[steps, choice.donors.clamp(min=0)] > 0
            info.update(
                strict_same=int(((relation == target[:, None]) & covered).sum()),
                other=int(((relation >= 0) & (relation != target[:, None]) & covered).sum()),
                background=int(((relation == -1) & cand_bg & covered).sum()),
                noise=int(((relation == -1) & ~cand_bg & cand_noise & covered).sum()),
                unclear=int(((relation == -2) & covered).sum()),
            )
        variants[arm], audit[arm] = ego, info
    for name, a, b in MATCH_DECL:
        left, right, active, stats = budget(
            module,
            src,
            q,
            oracle,
            picks[a],
            picks[b],
            experiment["quality_bin"],
            exact_distance=name == "wrong",
        )
        for suffix, res in (("left", left), ("right", right)):
            k = f"match-{name}-{suffix}"
            variants[k] = replace(orig, src[0], oracle, res, active)
            audit[k] = dict(
                **stats, source_arm=a if suffix == "left" else b, oracle=True, applied_queries=int(active.sum())
            )
    if tuple(variants) != ARMS:
        raise ValueError("Incomplete H2 factorial design")
    if smoke:
        isolated = choose(
            src[:1], q[:1], occ[:1], whole, cfg, 1, experiment["main_quality"], experiment["h2_chunk"]
        )
        if isolated.donors.numel() or delta(module, src[:1], q[:1], whole, isolated).any():
            raise ValueError("An actual ego isolated from its peers received a neighbor message")
        audit["H2-0"]["isolated_ego_no_message"] = True
    return variants, audit
