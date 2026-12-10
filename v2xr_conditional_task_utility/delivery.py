"""Build a standalone source ZIP from the previously verified dependency archive."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
HG = REPO / "HG"
ARCHIVE = HG / "gspr_final_geometry_selection_dispatch_fix.zip"
ARCHIVE_SHA = "b0ae2068a8d89e8ab8c8ed6e66d8e444ee3b4f99d5ad6b05cde839784b039731"
DEST = HG / f"{HERE.name}.zip"
MANIFEST = f"{HERE.name}/SOURCE_SHA256.json"
SUFFIXES = {".json", ".md", ".py", ".sh"}


def hash_bytes(data):
    return sha256(data).hexdigest()


def gather(folder):
    return {f.relative_to(REPO).as_posix():f.read_bytes().replace(b"\r\n", b"\n")
            for f in folder.rglob("*") if f.is_file() and f.suffix in SUFFIXES}


def run():
    if hash_bytes(ARCHIVE.read_bytes()) != ARCHIVE_SHA:
        raise ValueError(f"Frozen dependency ZIP failed SHA-256: {ARCHIVE}")
    with ZipFile(ARCHIVE) as source:
        dependencies = {n:source.read(n) for n in source.namelist() if not n.endswith("/")}
    dependencies.update(gather(REPO / "v2xr_radar_ra_rb"))
    ours = gather(HERE)
    ours.pop(MANIFEST, None)
    if set(ours) & set(dependencies) or MANIFEST in dependencies:
        raise ValueError("Unexpected source overlap")
    pins = dict(files={k:hash_bytes(v) for k,v in ours.items()},
                dependencies={k:hash_bytes(v.replace(b"\r\n",b"\n")) for k,v in dependencies.items()})
    payload = (json.dumps(pins, indent=2, sort_keys=True)+"\n").encode()
    (REPO/MANIFEST).write_bytes(payload)
    contents = dependencies | ours | {MANIFEST:payload}
    with ZipFile(DEST, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for name,value in sorted(contents.items()):
            entry = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            archive.writestr(entry,value,compress_type=ZIP_DEFLATED)
    with ZipFile(DEST) as archive:
        if archive.testzip() or any(archive.read(k)!=v for k,v in contents.items()):
            raise ValueError("Compiled delivery differs from pinned source")
    dest_sha=hash_bytes(DEST.read_bytes())
    DEST.with_suffix(".zip.sha256").write_bytes(f"{dest_sha}  {DEST.name}\n".encode())
    DEST.with_suffix(".files.txt").write_bytes("".join(f"{hash_bytes(v)}  {k}\n" for k,v in sorted(contents.items())).encode())
    print(f"{DEST} {len(contents)} files {dest_sha}")


if __name__ == "__main__":
    run()
