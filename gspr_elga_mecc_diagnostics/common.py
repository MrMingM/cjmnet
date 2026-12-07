"""Run locations, atomic report helpers and non-overlapping historical evidence."""
import csv
import gzip
import io
import json
import os
from pathlib import Path

from scorw_diagnostics.core import text
from gspr_stage2_supervision_validation.common import (
    bound,
    checked,
    digest,
    identity,
    identity_file,
    lock,
    protect,
    read,
    require,
    seal,
    write,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TASKS = ("H1", "H2-A", "H2-B", "H3")
WEATHER = ("clean", "fog", "snow")

__all__ = ["bound", "checked", "digest", "identity", "lock", "protect", "read", "require", "seal", "write"]


def paths():
    base = Path.home() / "cjm_logs"
    names = {
        "H_OUT": HERE.name,
        "H_M03_ROOT": "gspr_observation_guided_center_reconstruction",
        "H_ATTR_ROOT": "gspr_center_reconstruction_attribution",
    }
    root, m03, attr = (Path(os.environ.get(k, base / d)).expanduser().resolve() for k, d in names.items())
    protect(root, (REPO, m03, attr))
    return root, m03, attr


def source_id():
    pins = read(HERE / "SOURCE_SHA256.json")
    present = {
        p.relative_to(REPO).as_posix()
        for p in HERE.rglob("*")
        if p.is_file() and p.suffix in (".py", ".md", ".sh", ".json") and p.name != "SOURCE_SHA256.json"
    }
    if present != set(pins):
        raise ValueError("H1–H3 source inventory differs")
    for n, h in pins.items():
        if identity_file(REPO / n) != h:
            raise ValueError(f"H1–H3 source differs: {n}")
    return identity(pins)


def setup_at(root):
    folder = root / "preflight"
    if not checked(folder):
        raise ValueError("H1–H3 requires sealed preflight")
    s = read(folder / "RUN_CONTRACT.json")
    if s["source"] != source_id():
        raise ValueError("Current source differs; use an independent output root for a new source")
    return s


def shards(frames):
    per_scene = {}
    result = {"H2-A": [], "H2-B": []}
    for i, (scene, _) in enumerate(frames):
        per_scene.setdefault(scene, []).append(i)
    for indexes in per_scene.values():
        a, b = sorted(result, key=lambda k: (len(result[k]), k))
        result[a].extend(indexes[::2])
        result[b].extend(indexes[1::2])
    for indexes in result.values():
        indexes.sort()
    a, b = map(set, result.values())
    if a & b or a | b != set(range(len(frames))) or len(set(map(tuple, frames))) != len(frames):
        raise ValueError("Non-disjoint or incomplete shard manifest")
    return result


def csv_report(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    data = io.StringIO()
    if fields:
        writer = csv.DictWriter(data, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text(path, data.getvalue())


def json_lines(path, rows):
    """Atomically publish compressible raw rows without retaining them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as stream:
        for row in rows:
            stream.write(
                (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
            )
    partial.replace(path)


def rate(num, den):
    return float(num / den) if den else None


def hits(prediction, threshold="0.7"):
    return {str(r["object_id"]) for r in prediction["matches"][threshold]["pairs"]}


def point_bin(n):
    return (
        "0"
        if n == 0
        else "1–2"
        if n <= 2
        else "3–5"
        if n <= 5
        else "6–20"
        if n <= 20
        else "21–50"
        if n <= 50
        else "51+"
    )


def distance_bin(m):
    return "0–30m" if m < 30 else "30–60m" if m < 60 else "60m+"
