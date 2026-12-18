"""Build an offline Phase 2 bundle from the exact returned Phase 1 version."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import tarfile

from .contract import HERE, PROTOCOL, REPO, digest, identity, require, sources, write

PREFIX = "formal20_evidential_source/"
FOLDER = "formal20_evidential_phase2_source/"
EXTRAS = ("gspr_ggca/modules.py", "gspr_ggca/settings.json", "v2xr_lr1/lr1_model.py")


def normalized(data):
    return data.replace(b"\r\n", b"\n")


def seal(existing):
    base = {}
    with tarfile.open(existing, "r:gz") as pack:
        for item in pack:
            require(item.isfile() and item.name.startswith(PREFIX) and ".." not in PurePosixPath(item.name).parts,
                    f"Unexpected Phase 1 archive entry: {item.name}")
            name = item.name.removeprefix(PREFIX)
            require(name not in base and bool(name), f"Duplicate archive entry: {name}")
            base[name] = pack.extractfile(item).read()
    index = "v2xr_formal20_evidential_pipeline/SOURCE_SHA256.json"
    one = json.loads(base[index])
    require(identity(one) == PROTOCOL["phase1_source"], "Archive source is not the Phase 1 run")
    actual = {k: sha256(normalized(v)).hexdigest() for k, v in base.items() if k != index}
    require(actual == one["files"] | one["dependencies"], "Phase 1 frozen checksums differ")
    for name in EXTRAS:
        require(name not in base, f"Overlapping A1 source: {name}")
        base[name] = normalized((REPO / name).read_bytes())
    package = {name: normalized(path.read_bytes()) for name, path in sources().items()}
    require(not package.keys() & base.keys(), "Phase 2 overlaps frozen dependencies")
    manifest = dict(schema=1, phase1_source=identity(one), phase1_archive_sha256=digest(existing),
                    batch1_source=PROTOCOL["batch1_source"],
                    dependencies={k: sha256(normalized(v)).hexdigest() for k, v in base.items()},
                    files={k: sha256(v).hexdigest() for k, v in package.items()})
    path = HERE / "SOURCE_SHA256.json"
    write(path, manifest)
    package[path.relative_to(REPO).as_posix()] = normalized(path.read_bytes())
    output = HERE / "formal20_evidential_phase2_source.tar.gz"
    partial = output.with_name(output.name + ".partial")
    expected = base | package
    with tarfile.open(partial, "w:gz", compresslevel=6) as pack:
        for name, data in sorted(expected.items()):
            member = tarfile.TarInfo(FOLDER + name)
            member.size = len(data)
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            pack.addfile(member, BytesIO(data))
    with tarfile.open(partial, "r:gz") as pack:
        restored = {m.name.removeprefix(FOLDER): pack.extractfile(m).read() for m in pack}
    require(restored == expected, "Phase 2 archive roundtrip differs")
    partial.replace(output)
    output.with_name(output.name + ".sha256").write_text(f"{digest(output)}  {output.name}\n",
                                                        encoding="ascii", newline="\n")
    print(f"Phase 2 source {identity(manifest)}\n{output}\nSHA-256 {digest(output)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-archive", type=Path, required=True)
    seal(parser.parse_args().phase1_archive)
