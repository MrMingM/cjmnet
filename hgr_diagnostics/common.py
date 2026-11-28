"""Cache identity, atomic files and diagnostics-only locking."""
import csv
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEATHERS = ("clean", "fog", "snow")
ADVERSE = WEATHERS[1:]
LAYERS = ("base", "pooled", "residual", "enhanced", "scatter")
GEOMETRIES = ("g1", "g2", "g3", "g4")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


CFG = read_json(HERE / "configs/protocol.json")


def digest(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def write_text(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(value, encoding="utf-8", newline="\n")
    tmp.replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, columns=None):
    path = Path(path)
    rows = list(rows)
    if columns is None:
        columns = sorted(set().union(*(r.keys() for r in rows)))
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


@contextmanager
def lock(path):
    import fcntl
    with Path(path).open("a", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Already running: {path}") from exc
        yield


def sealed(path, names, cache_id, **fields):
    write_json(path, dict(status="complete", cache_id=cache_id,
                          files={n: digest(path.parent / n) for n in names}, **fields))


def checked(path, cache_id=None):
    row = read_json(path)
    if row["status"] != "complete" or (cache_id is not None and row["cache_id"] != cache_id):
        raise ValueError(f"Completion identity mismatch: {path}")
    for file, expected in row["files"].items():
        if digest(path.parent / file) != expected:
            raise ValueError(f"Changed completed artifact: {path.parent / file}")
    return row


def current_sources():
    return {p.relative_to(HERE).as_posix(): digest(p) for p in sorted(HERE.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".sh", ".json", ".md")}


def cache_manifest(root):
    root = Path(root) / "cache"
    done = checked(root / "COMPLETE.json")
    manifest = read_json(root / "manifest.json")
    contract = read_json(root / "contract.json")
    if done["cache_id"] != identity(manifest) or manifest["contract_id"] != identity(contract):
        raise ValueError("Cache identity mismatch")
    if contract["sources"]["hgr"] != current_sources():
        raise ValueError("Current diagnostics source differs from the accepted cache contract")
    if (manifest["frames"] != len(manifest["entries"]) or
            manifest["frames"] != CFG["frames"] or manifest["fixed_targets"] != CFG["fixed_targets"]):
        raise ValueError("Incomplete three-weather cache")
    return root, done["cache_id"], manifest


def iter_pairs(root, manifest, weathers=WEATHERS, keys=None):
    import numpy as np
    for index, frame in enumerate(manifest["entries"]):
        if frame["index"] != index or set(frame["files"]) != set(WEATHERS):
            raise ValueError(f"Missing or out-of-order paired frame {index}")
        payload = {}
        for weather in weathers:
            path = root / weather / f"{index:06d}.npz"
            if digest(path) != frame["files"][weather]:
                raise ValueError(f"Bad cache shard: {path}")
            with np.load(path, allow_pickle=False) as data:
                if (str(data["contract_id"]) != manifest["contract_id"] or
                        list(data["key"]) != frame["key"] or str(data["weather"]) != weather):
                    raise ValueError(f"Cache shard identity mismatch: {path}")
                payload[weather] = {k: data[k] for k in (data.files if keys is None else keys)}
        yield frame, payload


def stage_main(stage, analysis):
    import argparse
    import traceback
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    dest = run / stage
    dest.mkdir(exist_ok=True)
    with lock(dest / ".lock"):
        try:
            root, cache_id, manifest = cache_manifest(run)
            done = dest / "COMPLETE.json"
            if done.exists():
                checked(done, cache_id)
                print(f"Reusing {stage} with cache {cache_id}", flush=True)
                return
            outputs = analysis(root, manifest, dest)
            sealed(done, outputs, cache_id)
            (dest / "FAILURE.json").unlink(missing_ok=True)
        except Exception:
            write_json(dest / "FAILURE.json", dict(status="failed", stage=stage, traceback=traceback.format_exc()))
            raise
