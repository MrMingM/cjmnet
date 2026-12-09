"""A same-weight off switch and exact native branch checks."""
import torch

from gspr_center_reconstruction_attribution.frozen_diagnostic import downstream


@torch.inference_mode()
def check(rt, ds, sample, on, off):
    a, b = on.scenes[0], off.scenes[0]
    torch.testing.assert_close(a["source"], b["source"], atol=0, rtol=0)
    torch.testing.assert_close(on.first, off.first, atol=0, rtol=0)
    torch.testing.assert_close(off.block1_input, b["source"], atol=0, rtol=0)
    torch.testing.assert_close(on.block1_input[0], a["out"], atol=0, rtol=0)
    torch.testing.assert_close(on.block1_input[1:], b["source"][1:], atol=0, rtol=0)
    off.cfg = off.cfg | {"baseline_atol": 0, "baseline_rtol": 0}
    downstream(rt.model, off, ds, sample, b["source"][0], verify=True)
    detail = {}
    for k in on.heads:
        diff = (on.heads[k]-off.heads[k]).abs()
        detail[k] = dict(changed=int(diff.count_nonzero()), max=float(diff.max()), n=diff.numel())
    return dict(ego_cells=int((a["out"]!=b["out"]).any(0).sum()),
                ego_residual_norm=float(a["feedback"].norm(dim=1).sum()), native_branch_exact=True,
                peer_input_exact=True, off_suffix_verified=True, heads=detail)
