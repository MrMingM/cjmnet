"""Build a deterministic delivery containing the new diagnostic source only."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def main():
    sources = sorted(
        p
        for p in HERE.rglob("*")
        if p.is_file() and p.suffix in (".py", ".json", ".sh", ".md") and p.name != "SOURCE_SHA256.json"
    )
    contents = {p.relative_to(REPO).as_posix(): p.read_bytes().replace(b"\r\n", b"\n") for p in sources}
    name = HERE.name + "/SOURCE_SHA256.json"
    manifest = dict(files={n: sha256(b).hexdigest() for n, b in contents.items()})
    contents[name] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (REPO / name).write_bytes(contents[name])
    zip_path = REPO / (HERE.name + ".zip")
    with ZipFile(zip_path, "w") as z:
        for n, b in sorted(contents.items()):
            info = ZipInfo(n, date_time=(2026, 12, 5, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = (0o100755 if n.endswith(".sh") else 0o100644) << 16
            z.writestr(info, b)
    with ZipFile(zip_path) as z:
        if set(z.namelist()) != set(contents) or any(z.read(n) != b for n, b in contents.items()):
            raise ValueError("Delivery differs from local source")
    check = sha256(zip_path.read_bytes()).hexdigest()
    zip_path.with_suffix(".zip.sha256").write_bytes(f"{check}  {zip_path.name}\n".encode())
    zip_path.with_suffix(".files.txt").write_bytes(
        "".join(f"{sha256(b).hexdigest()}  {n}\n" for n, b in sorted(contents.items())).encode()
    )
    print(zip_path.name, len(contents), check)


if __name__ == "__main__":
    main()
