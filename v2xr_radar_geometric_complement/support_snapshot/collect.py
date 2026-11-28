import numpy as np
import shapely


def as_boxes(boxes):
    return np.asarray(boxes,dtype=np.float32).reshape(-1,8,3)


def iou_matrix(pred,gt):
    # Same four projected corners and area ratio as OpenCOOD, vectorized.
    pred,gt=as_boxes(pred),as_boxes(gt)
    if not len(pred) or not len(gt):
        return np.zeros((len(pred),len(gt)))
    a,b=(shapely.polygons(x[:,:4,:2]) for x in (pred,gt))
    result=np.zeros((len(a),len(b)))
    good=shapely.is_valid(a)&(shapely.area(a)>0)
    a=a[good]
    lo,hi=pred[good,:,:2].min(1),pred[good,:,:2].max(1)
    for j,g in enumerate(b):
        x0,y0,x1,y1=g.bounds
        k=(lo[:,0]<=x1)&(hi[:,0]>=x0)&(lo[:,1]<=y1)&(hi[:,1]>=y0)
        if k.any():
            z=shapely.intersection(a[k],g)
            result[np.flatnonzero(good)[k],j]=shapely.area(z)/(shapely.area(a[k])+g.area-shapely.area(z))
    return result
