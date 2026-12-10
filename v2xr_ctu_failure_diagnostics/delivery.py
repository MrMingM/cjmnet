"""Build an E-only handoff containing the exact previously deployed D dependencies."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
HG=REPO/"HG"
OLD_SHA="e96dc3bea91010c084ae1ed31e312aff3227cb16efa222814ccb8227a36a2bdd"


def digest(x):
    return sha256(x).hexdigest()


def build():
    base=HG/"v2xr_conditional_task_utility.zip"
    if digest(base.read_bytes())!=OLD_SHA:
        raise ValueError("Expected the exact D0-D3 delivery ZIP")
    with ZipFile(base) as z:
        content={name:z.read(name) for name in z.namelist() if not name.endswith("/")}
    manifest=HERE/"SOURCE_SHA256.json"
    additions={f.relative_to(REPO).as_posix():f.read_bytes().replace(b"\r\n",b"\n")
           for f in HERE.rglob("*") if f.is_file() and f.suffix in (".py",".json",".sh",".md") and f!=manifest}
    record=dict(original_D_zip_sha256=OLD_SHA,files={k:digest(v) for k,v in additions.items()})
    raw=(json.dumps(record,sort_keys=True,indent=2)+"\n").encode()
    manifest.write_bytes(raw)
    additions[manifest.relative_to(REPO).as_posix()]=raw
    if set(additions)&set(content):
        raise ValueError("E source overlaps a historical D package")
    content.update(additions)
    target=HG/f"{HERE.name}.zip"
    with ZipFile(target,"w") as z:
        for k,v in sorted(content.items()):
            p=ZipInfo(k,date_time=(2026,1,1,0,0,0))
            p.create_system=3
            p.external_attr=(0o100755 if k.endswith(".sh") else 0o100644)<<16
            z.writestr(p,v,compress_type=ZIP_DEFLATED)
    with ZipFile(target) as z:
        if z.testzip() is not None or any(z.read(k)!=v for k,v in content.items()):
            raise ValueError("Delivery ZIP content differs")
    target.with_suffix(".zip.sha256").write_bytes(f"{digest(target.read_bytes())}  {target.name}\n".encode())
    target.with_suffix(".files.txt").write_bytes("".join(f"{digest(content[n])}  {n}\n" for n in sorted(additions)).encode())
    print(f"{target} {len(additions)} E files, {len(content)} total, SHA-256 {digest(target.read_bytes())}")


if __name__=="__main__":
    build()
