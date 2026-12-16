"""Filesystem, source and dataset contracts shared by the launcher and workers."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
BATCH1 = ("D0_a", "G0_a", "H0_a", "G3_a")
BATCH2 = ("D0_b", "H0_b", "G3_b")
WEATHER = ("clean", "fog", "snow")


def read(path):
    return json.loads(Path(path).read_bytes())


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def digest(path):
    answer = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            answer.update(chunk)
    return answer.hexdigest()


def text_digest(path):
    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def lock(root):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".formal20.lock").open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def derive_seed(purpose, seed, epoch=0, extra=0):
    raw = f"formal20/v1|{purpose}|{seed}|{epoch}|{extra}".encode()
    return int.from_bytes(sha256(raw).digest()[:8], "big") & 0x7FFFFFFFFFFFFFFF


def source_id():
    manifest = read(HERE / "SOURCE_SHA256.json")
    files = {p.relative_to(REPO).as_posix() for p in HERE.rglob("*")
             if p.suffix in {".py", ".sh", ".md", ".json"} and p.name != "SOURCE_SHA256.json"}
    if files != set(manifest["files"]):
        raise ValueError(f"Formal20 source inventory differs: {sorted(files ^ set(manifest['files']))}")
    for name, expected in (manifest["files"] | manifest["dependencies"]).items():
        if text_digest(REPO / name) != expected:
            raise ValueError(f"Source SHA-256 differs: {name}")
    return identity(manifest)


def root_path():
    root = Path(os.environ.get("FORMAL20_OUT", Path.home() / "cjm_logs" / HERE.name)).expanduser().resolve()
    configured = [Path.home() / "cjm_logs", Path("/data/new_disk/cjm_logs")]
    protected = [REPO]
    for base in configured:
        protected.extend(p.resolve() for p in base.glob("*") if p.resolve() != root
                         and p.name != HERE.name)
    # A custom output outside the default is accepted only when empty or already identifiable.
    if any(root == p or p in root.parents or root in p.parents for p in protected):
        raise ValueError(f"Formal20 output overlaps a protected project or historical run: {root}")
    if (root.exists() and any(p.name != "run_formal20.log" for p in root.iterdir())
            and not (root / ".formal20.lock").is_file()):
        raise ValueError(f"Formal20 output is not an empty or identified directory: {root}")
    return root


def load_data(root, create=False):
    from v2xr_conditional_task_utility import common as original

    paths = original.locations()
    original.output_guard(paths | {"output": root})
    original.boot(paths["runtime"])
    if create:
        from v2xr_conditional_task_utility.preflight import run
        run(paths | {"output": root / "data_contract"}, resume=True)
    info = original.setup(root / "data_contract")
    if info["paths"] != {k: str(v) for k, v in paths.items() if k != "output"}:
        raise ValueError("Live dataset locations differ from verified locations")
    from v2xr_geometry_ambiguity_resolution.preflight import RUNTIME
    pins = read(REPO / "v2xr_official_repro/UPSTREAM.json")["files"]
    runtime = {f"opencood/{key}": pins[f"opencood/{key}"] for key in RUNTIME}
    for key, expected in runtime.items():
        if digest(paths["runtime"] / key) != expected:
            raise ValueError(f"Official runtime SHA-256 differs: {key}")
    return info, runtime
