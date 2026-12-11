"""Bundle G with the exact already archived D/E runtime source, without assets."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HG = ROOT / "HG"
ARCHIVE = "v2xr_ctu_failure_diagnostics.zip"
ARCHIVE_SHA = "b8fe2dc9e2da2fb9b8bcb0b6604bd42ddf2362db21312e1b6ec882064537a63f"


def digest(x):
    return sha256(x).hexdigest()


def run():
    archived = HG / ARCHIVE
    if digest(archived.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("The exact archived E/D source archive is required")
    with ZipFile(archived) as z:
        old = {n:z.read(n) for n in z.namelist() if not n.endswith("/")}
    dependencies = {p:digest(v.replace(b"\r\n",b"\n")) for p,v in old.items()
                    if p.startswith("v2xr_ctu_failure_diagnostics/") and p.endswith(".py")}
    manifest = HERE / "SOURCE_SHA256.json"
    files = {p.relative_to(ROOT).as_posix():p.read_bytes().replace(b"\r\n",b"\n")
             for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py",".sh",".md",".json") and p != manifest}
    if files.keys() & old.keys():
        raise ValueError("G archive would overwrite archived D/E source")
    pins = dict(base_archive=ARCHIVE, base_archive_sha256=ARCHIVE_SHA,
                files={k:digest(v) for k,v in files.items()}, extra_dependencies=dependencies)
    raw = (json.dumps(pins, indent=2, sort_keys=True) + "\n").encode()
    manifest.write_bytes(raw)
    files[manifest.relative_to(ROOT).as_posix()] = raw
    content = old | files
    target = HG / f"{HERE.name}.zip"
    with ZipFile(target,"w") as zip_file:
        for k,v in sorted(content.items()):
            p = ZipInfo(k,date_time=(2026,1,1,0,0,0))
            p.create_system = 3
            p.external_attr = (0o100755 if k.endswith(".sh") else 0o100644) << 16
            zip_file.writestr(p,v,compress_type=ZIP_DEFLATED)
    with ZipFile(target) as zip_file:
        if zip_file.testzip() or any(zip_file.read(k) != v for k,v in content.items()):
            raise ValueError("Unexpected source ZIP bytes or inventory")
    sha = digest(target.read_bytes())
    target.with_suffix(".zip.sha256").write_bytes(f"{sha}  {target.name}\n".encode())
    target.with_suffix(".files.txt").write_bytes("".join(f"{digest(v)}  {k}\n" for k,v in sorted(files.items())).encode())
    print(f"{target} {len(files)} new files, {len(content)} total, SHA-256 {sha}")


if __name__ == "__main__":
    run()
