"""Inspect all vehicle geometries without allocating vote maps."""
from collections import defaultdict
import numpy as np
import torch

from gspr_elga_mecc_diagnostics.h3_center_statistics import Source
from gspr_elga_mecc_diagnostics.h3_geometry import geometry
from gspr_elga_mecc_diagnostics.h3_discrimination import samples_geometry

from .common import csv_report


@torch.inference_mode()
def observe(model, capture, traced, boxes, ids, cfg):
    row = capture.scenes[0]
    source, grid = row["source"], row["grid"]
    untouched, vote = model.og_vote(source,grid,source[0],cfg["step_xy"],cfg,1.0,())
    if not torch.equal(untouched,source[0]):
        raise ValueError("Geometry diagnosis changed a detection tensor")
    flat = lambda x: x.flatten(2).transpose(1,2).cpu().numpy()
    logits, offsets, q = flat(vote["logits"].sigmoid()), flat(vote["offsets"]), flat(grid[:,1:2])
    data = [Source(t["cav"],cells,q[i,cells,0],logits[i,cells,0],t["count"][cells],
                   offsets[i,cells].astype(float),t["cloud"],t["sensor_xy"])
            for i,t in enumerate(traced) for cells in (np.flatnonzero(t["count"]),)]
    groups, pairs = geometry(data,traced,boxes,ids,cfg,dict(h3_match_distance_m=10.0,h3_match_point_ratio=2.0))
    for i,(source,t) in enumerate(zip(data,traced,strict=True)):
        owner = t["owner"][source.cells]
        valid = owner!=-2
        counts = [int(t["points"][j]) if j>=0 else 0 for j in owner[valid]]
        records = groups["ego"][0] if i==0 else groups["peer"][i-1]
        for row,n in zip(records["anchors"],counts,strict=True):
            row.append(n)
    return groups,pairs


def publish(folder, rows):
    anchors, pairs = defaultdict(list), []
    for row in rows:
        key = row["payload"]["frame"]
        for w, entry in row["payload"]["weather"].items():
            for group, records in entry.get("geometry",{}).items():
                for record in records:
                    if record["anchors"]:
                        anchors[w,group].append(np.asarray(record["anchors"], dtype=np.float32))
            for p in entry.get("matched_geometry",[]):
                pairs.append(dict(scene=key[0], timestamp=key[1], weather=w, object_id=p["object_id"],
                                  matched=p["matched"], distance_gap=p["distance_gap"], points_ratio=p["points_ratio"],
                                  **{f"{part}_{k}":v for part in ("ego","peer") for k,v in p[part].items()}))
    output = []
    for (w, group), data in anchors.items():
        x = np.concatenate(data)
        for label, keep in (("all",None),("target_1–2",(x[:,8]>0)&(x[:,8]<=2)),("target_3–5",(x[:,8]>2)&(x[:,8]<=5)),
                            ("target_6–20",(x[:,8]>5)&(x[:,8]<=20)),("reachable_positive",(x[:,1]>0)&(x[:,7]>0))):
            output.append(dict(stratum=label,**samples_geometry(x[:,:8],group,w,keep)))
    names = ("EGO_PEER_GEOMETRY_REPORT.csv","MATCHED_TARGET_GEOMETRY_REPORT.csv",
             "FOREGROUND_REPORT.csv","CENTER_OFFSET_REPORT.csv")
    csv_report(folder/names[0],output)
    csv_report(folder/names[1],pairs)
    csv_report(folder/names[2],({k:v for k,v in row.items() if not k.endswith("_m")} for row in output))
    csv_report(folder/names[3],({k:v for k,v in row.items()
                                if k in ("weather","group","stratum","positive","out_of_range") or k.endswith("_m")}
                               for row in output))
    return list(names)
