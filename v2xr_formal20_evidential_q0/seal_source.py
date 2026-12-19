"""Seal Q0 with the exact previously deployed Phase 2 sources."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import tarfile

from .contract import HERE, P2, PROTOCOL, digest, identity, require, sources, write

PREFIX = "formal20_evidential_phase2_source/"
OUTPUT = "formal20_q0_source/"


def normalized(value):
    return value.replace(b"\r\n", b"\n")


def seal(path):
    require(digest(path) == PROTOCOL["phase2_archive_sha256"], "Phase 2 source archive differs")
    frozen = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name.removeprefix(PREFIX)
            require(member.isfile() and member.name.startswith(PREFIX) and name and name not in frozen
                    and not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts,
                    f"Invalid frozen member: {member.name}")
            frozen[name] = archive.extractfile(member).read()
    p2 = f"{P2}/SOURCE_SHA256.json"
    manifest = json.loads(frozen[p2])
    require(identity(manifest) == PROTOCOL["phase2_source"], "Unexpected Phase 2 source")
    dependencies = {k: sha256(normalized(v)).hexdigest() for k, v in frozen.items()}
    require({k:v for k,v in dependencies.items() if k != p2} == manifest["files"] | manifest["dependencies"],
            "Frozen dependency hashes differ")
    added = {name: normalized(file.read_bytes()) for name, file in sources().items()}
    require(not (frozen.keys() & added.keys()), "Q0 overlaps frozen source")
    index = dict(schema=1, phase2_source=PROTOCOL["phase2_source"], phase2_archive_sha256=digest(path),
                 dependencies=dependencies, files={k:sha256(v).hexdigest() for k,v in added.items()})
    target = HERE / "SOURCE_SHA256.json"
    write(target, index)
    added[f"{HERE.name}/{target.name}"] = normalized(target.read_bytes())
    output = HERE / "formal20_q0_source.tar.gz"
    temporary = output.with_name(output.name + ".partial")
    members = frozen | added
    with tarfile.open(temporary, "w:gz", compresslevel=6) as archive:
        for name, data in sorted(members.items()):
            member = tarfile.TarInfo(OUTPUT + name)
            member.size = len(data)
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            archive.addfile(member, BytesIO(data))
    with tarfile.open(temporary, "r:gz") as archive:
        copied = {member.name.removeprefix(OUTPUT): archive.extractfile(member).read() for member in archive}
        require(copied == members, "Q0 tar roundtrip differs")
    temporary.replace(output)
    output.with_name(output.name + ".sha256").write_text(
        f"{digest(output)}  {output.name}\n", encoding="ascii", newline="\n")
    print(f"Source={identity(index)}\nSHA-256={digest(output)}\n{output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-archive", type=Path, required=True)
    seal(parser.parse_args().phase2_archive)
