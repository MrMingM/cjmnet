import numpy as np


def strata(v,edges):
    return int(np.searchsorted(edges,v,side="right"))


def equal_target(t,z,pair):
    a,b=pair
    one,two=z["single"],z["double"]
    if one["points"][a]==0 or min(two["points"][a],two["points"][b])==0 or t["angle"] is None:
        return None
    n1,n2=one["points"][a],two["points"][a]+two["points"][b]
    c1,c2=one["coverage"][a],two["union"]
    d1,d2=t["distance"][a],min(t["distance"][a],t["distance"][b])
    matched=(strata(n1,(2,6,21))==strata(n2,(2,6,21)) and
             strata(c1,(2,4,8))==strata(c2,(2,4,8)) and
             strata(d1,(30,60))==strata(d2,(30,60)))
    return dict(matched=matched,
        A=[n1,n2,two["points"][b],d1,d2,t["distance"][b],sum(t["lidar"]),len(t["points"])],
        B=[c1,c2,two["new"]], C=[t["angle"]])
