"""Use the archived R4 loss implementation for all scopes and retain source/target audits."""
import numpy as np
import torch
from torch.nn import functional as F

from gspr_center_reconstruction_attribution.auxiliary_losses import geometry as historical
from gspr_elga_mecc_diagnostics.spatial import cell_centers
from gspr_observation_guided_center_reconstruction.targets import desired_offsets


def check_sources(scenes, sides, scope):
    for row, side in zip(scenes, sides, strict=True):
        roster = side["rosters"]
        n = len(roster)
        expected = n if scope == "all" else 1
        if (len(set(roster)) != n or len(row["source"]) != n or len(side["student"]) != n
                or len(side["conditions"]) != n or len(row["vote"]["logits"]) != expected
                or len(row["vote"]["offsets"]) != expected or len(set(side["ids"])) != len(side["boxes"])):
            raise ValueError("Geometry sources and native label roster are not aligned")
        for source in side["student"]:
            owner = source["owner"]
            if (owner < -2).any() or (owner >= len(side["ids"])).any():
                raise ValueError("Anchor target identity outside the native frame")
            if source["fallback"] and (owner != -2).any():
                raise ValueError("Fallback must not provide foreground or offset labels")


def supervision(scenes, sides, cfg, scope):
    check_sources(scenes, sides, scope)
    return historical(scenes, sides, cfg)


def partition(scenes, sides, cfg, part):
    subset, labels = [], []
    for row, side in zip(scenes, sides, strict=True):
        interval = slice(0, 1) if part == "ego" else slice(1, None)
        subset.append(row | {"vote": {k: v[interval] for k, v in row["vote"].items() if k in ("logits", "offsets")}})
        labels.append(side | {"student": side["student"][interval]})
    return historical(subset, labels, cfg)[0]


@torch.no_grad()
def distribution(row, side, cfg):
    vote = row["vote"]
    sources, targets = [], {}
    for i, data in enumerate(side["student"][:len(vote["logits"])]):
        ids = data["owner"]
        valid = ids != -2
        y, x = np.divmod(data["cell"], cfg["width"])
        logits = vote["logits"][i, 0, y, x]
        pos = i == 0
        label = logits.new_tensor(ids[valid] >= 0)
        ce = F.binary_cross_entropy_with_logits(logits[valid], label, reduction="none")
        loss = (0.25 * label + 0.75 * (1 - label)) * (1 - (-ce).exp()).square() * ce
        mask = ids >= 0
        truth = desired_offsets(data["cell"][mask], ids[mask], side["boxes"], cfg)
        reach = np.linalg.norm(truth, axis=1) <= cfg["offset_m"]
        pred = vote["offsets"][i, :, y[mask][reach], x[mask][reach]].T
        per = F.smooth_l1_loss(pred / cfg["offset_m"], pred.new_tensor(truth[reach]) / cfg["offset_m"],
                               reduction="none").mean(1).cpu().numpy()
        for j in np.unique(ids[mask]):
            take = ids[mask][reach] == j
            entries = targets.setdefault(int(j), [])
            entries.append(dict(cav=side["rosters"][i], ego=pos, weather=side["conditions"][i],
                                anchors=int((ids == j).sum()), reachable=int(take.sum()),
                                offset_loss_sum=float(per[take].sum()), points=int(data["points"][j])))
        xy = cell_centers(data["cell"][valid], cfg)
        position = side["files"][i]["transform"]
        delta = xy - np.asarray(position)[:2, 3]
        distance = np.linalg.norm(delta, axis=1)
        histogram = np.bincount(np.digitize(distance, [30, 60, 100])*2+(ids[valid]>=0), minlength=8)
        counts = {f"{i//2}:{'positive' if i%2 else 'negative'}":int(n) for i,n in enumerate(histogram)}
        sources.append(dict(cav=side["rosters"][i], ego=pos, weather=side["conditions"][i],
                            valid=int(valid.sum()), positive=int(mask.sum()), negative=int((ids == -1).sum()),
                            added_negative=int((data["added_only"] & (ids == -1)).sum()),
                            ignored=int((~valid).sum()), focal_sum=float(loss.sum()), distance_counts=dict(counts)))
    output = []
    for j, records in sorted(targets.items()):
        n = sum(x["reachable"] for x in records)
        points = sum(int(d["points"][j]) for d in side["student"])
        output.append(dict(id=side["ids"][j], sources=records, points=points,
                           ego_visible=bool(side["student"][0]["points"][j]), reachable=n,
                           offset_loss=sum(x["offset_loss_sum"] for x in records) / n if n else None))
    return dict(frame=side["frame"], sources=sources, targets=output)
