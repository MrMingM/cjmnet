import hashlib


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
