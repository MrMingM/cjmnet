"""Pack the report-only overlay for the original released D0–D3 source."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
BASE = "v2xr_conditional_task_utility"
NAME = "v2xr_ctu_report_recovery"
ORIGINAL_ZIP_SHA = "e96dc3bea91010c084ae1ed31e312aff3227cb16efa222814ccb8227a36a2bdd"


def digest(raw):
    return sha256(raw).hexdigest()


def build():
    frozen = ROOT/"HG"/f"{BASE}.zip"
    if digest(frozen.read_bytes()) != ORIGINAL_ZIP_SHA:
        raise ValueError(f"Expected original unmodified release ZIP: {frozen}")
    with ZipFile(frozen) as zip_file:
        manifest = json.loads(zip_file.read(f"{BASE}/SOURCE_SHA256.json"))
        original_report = zip_file.read(f"{BASE}/analyze.py")
    source_id = digest(json.dumps(manifest, sort_keys=True, separators=(",",":"), ensure_ascii=True).encode())
    payload = {f"{NAME}/{name}":(ROOT/NAME/name).read_bytes().replace(b"\r\n",b"\n")
               for name in ("run.sh","recover.py")}
    report = (ROOT/BASE/"analyze.py").read_bytes().replace(b"\r\n",b"\n")
    compiled = dict(original_source=source_id, original_analyze_sha256=digest(original_report),
                    report_sha256=digest(report))
    payload[f"{NAME}/analyze_fixed.py"] = report
    payload[f"{NAME}/pins.json"] = (json.dumps(compiled,indent=2,sort_keys=True)+"\n").encode()
    target = ROOT/"HG"/f"{NAME}.zip"
    with ZipFile(target,"w") as archive:
        for name,data in sorted(payload.items()):
            item = ZipInfo(name,date_time=(2026,1,1,0,0,0))
            item.create_system = 3
            item.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            archive.writestr(item,data,compress_type=ZIP_DEFLATED)
    with ZipFile(target) as archive:
        if archive.testzip() or any(archive.read(name) != data for name,data in payload.items()):
            raise ValueError("Invalid recovery ZIP")
    value = digest(target.read_bytes())
    target.with_suffix(".zip.sha256").write_bytes(f"{value}  {target.name}\n".encode())
    print(f"{target} {value} original source {source_id}")


if __name__ == "__main__":
    build()
