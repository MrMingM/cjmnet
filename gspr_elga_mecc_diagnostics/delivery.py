"""Build a deterministic standalone source archive for the new stage."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def build():
    payload = {
        p.relative_to(REPO).as_posix(): p.read_bytes().replace(b"\r\n", b"\n")
        for p in sorted(HERE.rglob("*"))
        if p.is_file() and p.suffix in (".py", ".json", ".sh", ".md") and p.name != "SOURCE_SHA256.json"
    }
    manifest = HERE / "SOURCE_SHA256.json"
    pins = {k: sha256(v).hexdigest() for k, v in payload.items()}
    raw = (json.dumps(pins, indent=2, sort_keys=True) + "\n").encode()
    manifest.write_bytes(raw)
    payload[manifest.relative_to(REPO).as_posix()] = raw
    archive = REPO / (HERE.name + ".zip")
    with ZipFile(archive, "w") as z:
        for n, b in sorted(payload.items()):
            member = ZipInfo(n, date_time=(2026, 12, 7, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = (0o100755 if n.endswith(".sh") else 0o100644) << 16
            z.writestr(member, b)
    with ZipFile(archive) as z:
        if set(z.namelist()) != set(payload) or any(z.read(n) != b for n, b in payload.items()):
            raise ValueError("ZIP files differ")
    code = sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_bytes(f"{code}  {archive.name}\n".encode("ascii"))
    archive.with_suffix(".files.txt").write_bytes(
        "".join(f"{sha256(b).hexdigest()}  {n}\n" for n, b in sorted(payload.items())).encode("ascii")
    )
    print(archive.name, len(payload), code)


if __name__ == "__main__":
    build()
