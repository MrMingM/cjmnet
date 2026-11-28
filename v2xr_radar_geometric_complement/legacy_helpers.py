"""Exact reused functions with an isolated module namespace."""
import hashlib
import random
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import support
from .io import require



def seed(value=20261017):
    import numpy as np
    import torch
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)



def tensor_digest(value):
    """Hash actual post-augmentation voxel/label tensors without consuming RNG."""
    import numpy as np
    import torch
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, dict):
            for key in sorted(x):
                h.update(str(key).encode())
                visit(x[key])
        elif isinstance(x, (list, tuple)):
            for item in x:
                visit(item)
        elif isinstance(x, (np.ndarray, torch.Tensor)):
            a = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
            h.update(str((a.shape, a.dtype)).encode())
            h.update(a.tobytes())
        elif x is not None:
            h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()



@contextmanager
def valid_nms_candidates(counters):
    """Reject degenerate decoded rectangles before calling the official NMS."""
    import numpy as np
    import torch
    from opencood.utils import box_utils, common_utils

    original = box_utils.nms_rotated

    def nms(boxes, scores, threshold):
        finite = (torch.isfinite(boxes).all(dim=(1, 2)) & torch.isfinite(scores)).cpu().numpy()
        indices = np.flatnonzero(finite)
        corners = boxes[indices].detach().cpu().numpy()
        polygons = common_utils.convert_format(corners)
        valid = np.asarray([p.is_valid and np.isfinite(p.area) and p.area > 0 for p in polygons], dtype=bool)
        indices = indices[valid]
        rejected = len(boxes) - len(indices)
        counters['invalid_nms_candidates'] += rejected
        if not rejected:
            return original(boxes, scores, threshold)
        counters['frames_with_invalid_nms_candidates'] += 1
        return indices[original(boxes[indices], scores[indices], threshold)]

    with support.patched(box_utils, 'nms_rotated', nms):
        yield



def audit_tags(dataset):
    """Record real native vehicle IDs without mutating the data fed through the loader."""
    native = dataset.native
    native_read, native_project = native.retrieve_base_data, native.get_item_single_car
    identity, selected = {}, []

    def read_agents(*args, **kwargs):
        result = native_read(*args, **kwargs)
        base, scenario, timestamp = result
        identity.clear()
        selected.clear()
        for car, packet in base.items():
            require(packet["time_delay"] == 0, f"Unexpected nonzero delay {scenario}/{timestamp}/{car}")
            path = native.scenario_database[scenario][car][timestamp]["radar"]
            identity[id(packet)] = (str(car), str(Path(path).resolve()))
        return result

    def project(packet, *args, **kwargs):
        selected.append(identity[id(packet)])
        return native_project(packet, *args, **kwargs)

    def collate(batch):
        result = native.collate_batch_test(batch)
        result["audit_agents"] = tuple(selected)
        return result

    native.retrieve_base_data = read_agents
    native.get_item_single_car = project
    return collate



def new_fps(a,b):
    from collect import iou_matrix
    ai,bi=a["metrics"]["fp"],b["metrics"]["fp"]
    ab=np.asarray(a["pred"]["boxes"],np.float32).reshape(-1,8,3)[ai]
    bb=np.asarray(b["pred"]["boxes"],np.float32).reshape(-1,8,3)[bi]
    overlap=iou_matrix(ab,bb)
    ma,mb=set(),set()
    for i,j in sorted(zip(*np.where(overlap>=.5)),key=lambda ij:(-overlap[ij],*ij)):
        if i not in ma and j not in mb:
            ma.add(i)
            mb.add(j)
    return [x for i,x in enumerate(ai) if i not in ma],[x for i,x in enumerate(bi) if i not in mb]


class GuardedDataset:
    def __init__(self,native,keys):
        self.native,self.keys=native,keys
    def __len__(self):
        return len(self.native)
    def __getitem__(self,index):
        return self.native[index]
