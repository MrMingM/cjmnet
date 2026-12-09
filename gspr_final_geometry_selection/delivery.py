"""Build the portable experiment and its tracked in-repository source dependencies."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .common import HERE, REPO

SUFFIXES = {".py",".json",".sh",".md",".yaml",".yml",".txt",".toml",".cfg",".ini",
            ".patch",".cu",".cpp",".h",".hpp",".cuh"}
# These packages are resolved by path at runtime rather than through a qualified import.
RUNTIME_ROOTS = {"attfuse_code","attfuse_gspr","gspr_e01","gspr_repe","reference_weather",
                 "scorw_dataset","scorw_repair","v2xr_official_repro","v2xr_protocol_audit",
                 "v2xr_fusion_pot","v2xr_train_attfuse","v2xr_weather_l012","v2xr_gspr_clean"}
EXTERNAL = {"opencood","torch","numpy","scipy","shapely","spconv"}


def normalized(p):
    return p.read_bytes().replace(b"\r\n",b"\n")


def includes(path):
    return not ({"__pycache__",".git","logs","results",".pytest_cache","local_validation"} & set(path.parts) or
                path.suffix not in SUFFIXES)


def dependency_files(ours):
    raw=subprocess.check_output(["git","ls-files","-z"],cwd=REPO)
    registered=[Path(n) for n in raw.decode("utf8").split("\0") if n]
    groups={}
    for p in registered:
        if len(p.parts)>1 and includes(p) and (REPO/p).is_file():
            groups.setdefault(p.parts[0],[]).append(p)
    found=set()
    pending=sorted(RUNTIME_ROOTS)

    def paths_from(text,name):
        try:
            tree=ast.parse(text,filename=str(name))
        except SyntaxError:
            return set()
        roots=set()
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            if isinstance(node,ast.ImportFrom) and not node.level and node.module:
                roots.add(node.module.split(".")[0])
        return roots & (set(groups)-EXTERNAL)

    for p in ours:
        if p.suffix==".py":
            pending.extend(paths_from(normalized(REPO/p),p))
    paths=set()
    while pending:
        key=pending.pop()
        if key in found:
            continue
        found.add(key)
        for p in groups[key]:
            paths.add(p)
            if p.suffix==".py" and "upstream" not in p.parts:
                pending.extend(paths_from(normalized(REPO/p),p)-found)
            if p.name=="SOURCE_SHA256.json":
                records=json.loads((REPO/p).read_bytes())
                pins=records.get("dependencies",{})
                if isinstance(pins,dict):
                    for n in pins:
                        f=Path(n)
                        if (REPO/f).is_file() and includes(f):
                            paths.add(f)
                            if f.parts[0] in groups and f.suffix==".py":
                                pending.extend(paths_from(normalized(REPO/f),f)-found)
    return sorted(paths)


def main():
    own=[p.relative_to(REPO) for p in HERE.rglob("*")
         if p.is_file() and p.suffix in (".py",".md",".json",".sh") and p.name!="SOURCE_SHA256.json"]
    dep=dependency_files(own)
    files={p.as_posix():normalized(REPO/p) for p in own}
    deps={p.as_posix():normalized(REPO/p) for p in dep}
    snapshot=Path("v2xr_official_repro")
    native="opencood/data_utils/datasets/opv2v/basedataset.py"
    fixture=snapshot/"upstream"/native
    actual=normalized(REPO/fixture)
    pinned=json.loads((REPO/snapshot/"UPSTREAM.json").read_bytes())["files"][native]
    if sha256(actual).hexdigest()!=pinned:
        raise ValueError("Native source fixture for T2 replay differs from the official pin")
    deps[fixture.as_posix()]=actual
    manifest=dict(files={k:sha256(v).hexdigest() for k,v in files.items()},
                  dependencies={k:sha256(v).hexdigest() for k,v in deps.items()})
    name=(HERE/"SOURCE_SHA256.json").relative_to(REPO).as_posix()
    raw=(json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode("utf8")
    (REPO/name).write_bytes(raw)
    payload=files | deps | {name:raw}
    output=REPO/"HG"/(HERE.name+"_dispatch_fix.zip")
    output.parent.mkdir(exist_ok=True)
    temporary=output.with_suffix(".zip.partial")
    with ZipFile(temporary,"w") as z:
        for p,b in sorted(payload.items()):
            stamp=ZipInfo(p,date_time=(2026,12,7,0,0,0))
            stamp.compress_type=ZIP_DEFLATED
            stamp.external_attr=(0o100755 if p.endswith(".sh") else 0o100644)<<16
            z.writestr(stamp,b)
    with ZipFile(temporary) as z:
        if set(z.namelist())!=set(payload) or any(z.read(p)!=b for p,b in payload.items()):
            raise ValueError("Archive verification failed")
    temporary.replace(output)
    sha=sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_bytes(f"{sha}  {output.name}\n".encode("ascii"))
    output.with_suffix(".files.txt").write_bytes(
        ("\n".join(f"{sha256(payload[n]).hexdigest()}  {n}" for n in sorted(payload))+"\n").encode("utf8"))
    print(f"{output} {len(files)+1} new and {len(deps)} pinned files SHA-256 {sha}")


if __name__=="__main__":
    main()
