"""No-GT, within-scene permutation of the attention overlap term only."""
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import os

import numpy as np
import torch

from gspr_context_propagation_a7.common import patched
from v2xr_geometry_ambiguity_resolution.distributions import entropy
from v2xr_geometry_ambiguity_resolution import model as implementation
from .contract import derive_seed, digest, write


def write_array(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


class OverlapProbe:
    def __init__(self, anchor, source=None):
        self.anchor = anchor
        self.source = source
        self.physical = None
        self.result = None

    def _build(self, base, *args):
        output = base(*args)
        self.physical = output[0]
        return output

    def _bias(self, original, ps, mask, fg, scalars):
        if self.result is not None or self.physical is None:
            raise ValueError("BC observation expects one validation frame")
        information = 1 - torch.stack([entropy(p) for p in ps]).mean(0)
        overlap = torch.stack([(p[0:1] * p).clamp_min(1e-30).sqrt().sum(-1) for p in ps]).mean(0)
        valid = mask[0:1] & mask
        valid[0] = False
        where = valid.nonzero()
        cav, y, x = where.unbind(1)
        indices = ((cav * mask.shape[1] + y) * mask.shape[2] + x).cpu().numpy()
        original_overlap = overlap[cav, y, x]
        weight = 2 * scalars[0].tanh() * information[0, y, x] * information[cav, y, x]
        original_bias = original(ps, mask, fg, scalars)
        if self.source is None:
            dist = torch.linalg.vector_norm(self.anchor[y, x, 0, :2], dim=-1)
            distance_bin = torch.bucketize(dist, dist.new_tensor([35., 60.]))
            modality = (self.physical[:, 0] > 0).long() + 2 * (self.physical[:, 5] > 0).long()
            modality_bin = 4 * modality[0, y, x] + modality[cav, y, x]
            avg_info = (information[0, y, x] + information[cav, y, x]) / 2
            avg_fg = (fg[0, y, x] + fg[cav, y, x]) / 2
            info_bin = torch.bucketize(avg_info, avg_info.new_tensor([1/3, 2/3]))
            fg_bin = torch.bucketize(avg_fg, avg_fg.new_tensor([1/3, 2/3]))
            stratum = ((distance_bin * 16 + modality_bin) * 3 + info_bin) * 3 + fg_bin
            mirrored = [((p[0, y, x].flip([-1]) * p[cav, y, x].flip([-1]))
                         .clamp_min(1e-30).sqrt().sum(-1)) for p in ps]
            mirror = torch.stack(mirrored).mean(0)
            torch.testing.assert_close(mirror, original_overlap, rtol=0, atol=3e-7)
            self.result = dict(index=indices, stratum=stratum.cpu().numpy(), overlap=original_overlap.cpu().numpy(),
                               bias_weight=weight.cpu().numpy())
            return original_bias
        if not np.array_equal(indices, self.source["index"]) or not np.array_equal(
                original_overlap.cpu().numpy(), self.source["original"]):
            raise ValueError("BC replay changed the source anchor/overlap roster")
        donated = torch.as_tensor(self.source["donated"], device=overlap.device, dtype=overlap.dtype)
        delta = weight * (donated - original_overlap)
        changed = original_bias.clone()
        changed[cav, y, x] += delta
        self.result = dict(n=len(indices), mean_abs_bias_change=float(delta.abs().mean()) if len(indices) else 0.)
        return changed

    def run(self, forward):
        build, bias = implementation.evidence.build, implementation.bias
        with ExitStack() as stack:
            stack.enter_context(patched(implementation.evidence, "build", lambda *a: self._build(build, *a)))
            stack.enter_context(patched(implementation, "bias", lambda *a: self._bias(bias, *a)))
            prediction = forward()
        if self.result is None:
            raise ValueError("BC probe did not observe the native geometry attention bias")
        return prediction


def donors(folder, indices, scenes, weather, run_key):
    by_scene = defaultdict(list)
    for i in indices:
        by_scene[scenes[i][0]].append(i)
    report = {}
    for scene, frames in by_scene.items():
        arrays = []
        for i in frames:
            source = folder / "sources" / f"{i:04d}.npz"
            if (folder / "sources" / f"{i:04d}.sha").read_text() != digest(source):
                raise ValueError(f"BC source receipt changed: {source}")
            with np.load(source) as packet:
                if packet["key"].item() != run_key:
                    raise ValueError("BC source frame belongs to a different sealed evaluation")
                arrays.append({k: packet[k] for k in ("index", "stratum", "overlap", "bias_weight")})
        lengths = np.cumsum([0, *[len(x["index"]) for x in arrays]])
        strata = np.concatenate([x["stratum"] for x in arrays])
        values = np.concatenate([x["overlap"] for x in arrays])
        weights = np.concatenate([x["bias_weight"] for x in arrays])
        grouped = {int(s): np.flatnonzero(strata == s) for s in np.unique(strata)}
        scene_seed = int.from_bytes(sha256(f"{weather}|{scene}".encode()).digest()[:4], "big")
        report[scene] = {}
        for seed in (101, 102, 103):
            rng = np.random.default_rng(derive_seed("bc", seed, 20, scene_seed))
            new = values.copy()
            rows = []
            for label, positions in grouped.items():
                mapped = rng.permutation(positions)
                new[positions] = values[mapped]
                change = (new[positions] - values[positions]) * weights[positions]
                rows.append(dict(stratum=label, n=len(positions), moved=int((mapped != positions).sum()),
                                 changed=int((new[positions] != values[positions]).sum()),
                                 mean_abs_bias_change=float(np.abs(change).mean())))
            report[scene][str(seed)] = rows
            for position, i in enumerate(frames):
                array = arrays[position]
                write_array(folder / f"donors-{seed}" / f"{i:04d}.npz",
                            index=array["index"], original=array["overlap"],
                            donated=new[lengths[position]:lengths[position+1]])
    write(folder / "STRATA.json", dict(scenes=report, seeds=[101, 102, 103],
          strata=dict(distance_m=[35, 60], modality="4*ego_bits+peer_bits, LiDAR=1 radar=2",
                      information=[1/3, 2/3], foreground=[1/3, 2/3])))
    return report
