import hashlib
import json
import os
from pathlib import Path
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEATHERS = ("clean", "fog", "rain", "snow")
ARMS = ("A0", "A1", "A1_off")
THRESHOLDS = (0.3, 0.5, 0.7)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


CFG = read(HERE / "protocol.json")


def hash_file(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
        return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
        allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save(path, value):
    atomic(path, lambda out: out.write((json.dumps(value, ensure_ascii=False, allow_nan=False,
                                                indent=2) + "\n").encode()))


def save_lines(path, rows):
    def write(out):
        for row in rows:
            out.write((json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode())
    atomic(path, write)


def load_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(row) for row in stream]


def bind(path, proposed):
    if path.exists():
        if read(path) != proposed:
            raise ValueError(f"Run identity changed at {path}. Check the previous input settings.")
    else:
        save(path, proposed)


def verify_package():
    manifest = read(ROOT / "OPV2VW_A1_SHA256.json")
    if fingerprint(manifest["files"]) != manifest["identity"]:
        raise ValueError("Invalid package identity")
    for name, sha in manifest["files"].items():
        if hash_file(ROOT / name) != sha:
            raise ValueError(f"Package source changed: {name}")
    return manifest["identity"]


def checkpoint_rows(folder, contract, arm):
    rows = []
    for epoch in range(1, CFG["epochs"] + 1):
        path = folder / f"epoch-{epoch:02d}.json"
        if not path.exists():
            if any((folder / f"epoch-{i:02d}.json").exists() for i in range(epoch + 1, CFG["epochs"] + 1)):
                raise ValueError(f"Committed epoch gap in {folder}")
            break
        data = read(path)
        weight = folder / f"epoch-{epoch:02d}.pt"
        if (data["epoch"] != epoch or data["contract"] != contract or data["arm"] != arm
                or data["sha256"] != hash_file(weight)):
            raise ValueError(f"Broken checkpoint: {path}")
        rows.append(data)
    return rows


def receipt(folder, identity, required):
    path = folder / "COMPLETE.json"
    if not path.exists():
        return False
    seal = read(path)
    if (seal["identity"] != identity or set(seal["files"]) != set(required)
            or any(hash_file(folder / p) != value for p, value in seal["files"].items())):
        raise ValueError(f"Invalid stage receipt: {path}")
    return True


def complete(folder, identity, names):
    save(folder / "COMPLETE.json", dict(identity=identity, files={p: hash_file(folder / p) for p in names}))
