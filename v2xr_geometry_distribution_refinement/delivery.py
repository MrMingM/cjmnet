"""Assemble H alongside the exact frozen G/D/E source archive."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
G_ARCHIVE = ROOT / "HG/v2xr_geometry_ambiguity_resolution.zip"
G_SHA = "df51bbfadc534fa20da88d9656336058cb3b56fbe43eaa29135c2c889dd838b7"
RESULTS = ROOT / "results/v2xr-geometry-distribution-refinement"


def sha(data):
    return sha256(data).hexdigest()


def run(target=None):
    if sha(G_ARCHIVE.read_bytes()) != G_SHA:
        raise ValueError("The exact archived G source is required")
    with ZipFile(G_ARCHIVE) as z:
        frozen = {name:z.read(name) for name in z.namelist() if not name.endswith("/")}
    manifest = HERE / "SOURCE_SHA256.json"
    new = {p.relative_to(ROOT).as_posix(): p.read_bytes().replace(b"\r\n", b"\n")
           for p in HERE.rglob("*") if p.is_file() and p != manifest and p.suffix in (".sh",".py",".md",".json")}
    if new.keys() & frozen.keys():
        raise ValueError("H source would overwrite a frozen dependency")
    data = frozen | new
    if any(name.startswith("/") or ".." in Path(name).parts for name in data):
        raise ValueError("Unexpected dependency path")
    record = dict(frozen_archive=G_ARCHIVE.name, frozen_archive_sha256=G_SHA,
                  files={name:sha(value) for name,value in sorted(data.items())})
    body = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()
    manifest.write_bytes(body)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "SOURCE_SHA256.json").write_bytes(body)
    data[manifest.relative_to(ROOT).as_posix()] = body
    target = Path(target) if target is not None else ROOT / f"{HERE.name}.tar.gz"
    partial = target.with_suffix(".partial")
    with tarfile.open(partial, "w:gz", compresslevel=6) as tar:
        for name, value in sorted(data.items()):
            member = tarfile.TarInfo(f"{HERE.name}_source/{name}")
            member.size = len(value)
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            tar.addfile(member, BytesIO(value))
    with tarfile.open(partial, "r:gz") as tar:
        actual = {m.name.split("/",1)[1]:sha(tar.extractfile(m).read()) for m in tar}
    if actual != {name:sha(value) for name,value in data.items()}:
        raise ValueError("Source bundle content verification failed")
    partial.replace(target)
    fingerprint = sha(target.read_bytes())
    target.with_suffix(".gz.sha256").write_bytes(f"{fingerprint}  {target.name}\n".encode())
    print(f"{target}: {len(new)} new files, {len(data)} total, SHA-256 {fingerprint}")


if __name__ == "__main__":
    run()
